// SPDX-License-Identifier: GPL-3.0-or-later
// Native Apple Silicon (M4) Metal fragment shader for PushFPS:
// - Zero-copy VideoToolbox NV12 (BT.709 limited range) AND BGRA rendering
// - Hardware bilinear RG16Float bidirectional optical-flow interpolation
// - GPU Live HUD Lock + GTA VI HUD protection boxes
// - Optional Contrast-Adaptive Sharpening (CAS) for 2K/4K clarity
#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float2 texCoord;
};

struct FrameUniforms {
    float4 viewRect;        // NDC rect: (xMin, yMin, xMax, yMax)
    float4 srcRect;         // UV crop: (uMin, vMin, uMax, vMax)
    float phase;            // 0 = frame A, 1 = frame B
    float mode;             // 0 = real frame A, 1 = Metal GPU optical flow, 2 = PushFlow IA (RIFE Neural Engine)
    float hudMaskOn;        // Live HUD Lock texture active
    float hudBoxCount;      // Number of game-preset HUD protection boxes (0..4)
    float2 frameSize;       // Picture width, height in pixels
    float2 fieldGrid;       // Motion field blocks (x, y)
    float blockSize;        // Pixels per block (16 or 32)
    float errLow;           // Occlusion blend low threshold (24/255)
    float errHigh;          // Occlusion blend high threshold (48/255)
    float hudFeatherPx;     // Feather edge width in pixels (6 for GTA VI)
    float brightness;       // -0.5..0.5 (neutral 0)
    float contrast;         // 0.5..1.5 (neutral 1)
    float saturation;       // 0..2 (neutral 1)
    float gamma;            // 0.5..2 (neutral 1)
    float showHudOutline;   // 1 = draw subtle PushFPS neon outline around HUD boxes
    float isNv12;           // 0=BGRA, 1=NV12 BT.709 Limited, 2=NV12 BT.709 Full, 3=NV12 BT.601 Limited, 4=NV12 BT.601 Full
    float sharpness;        // 0..0.5 Contrast-Adaptive Sharpening strength
    float deband;           // PushFPS v4.9.0 band smoothing: 0 = off, 1 = light, 2 = medium
    float4 hudBoxes[4];     // Each box: (left, top, right, bottom) normalized 0..1
};

// PushFPS v4.9.0 deterministic pixel hash (PushDeband.hlsli) — removes MJPEG/8-bit sky & shadow banding on 4K TVs
static inline float pushDebandHash(float2 p) {
    uint2 q = uint2(int2(p));
    uint h = q.x * 0x8da6b343u ^ q.y * 0xd8163841u;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    return float(h & 0xFFFFFFu) / 16777216.0;
}

vertex VertexOut pushfps_vertex(uint vid [[vertex_id]],
                                constant FrameUniforms& u [[buffer(0)]]) {
    const float2 corners[4] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(0.0, 1.0),
        float2(1.0, 1.0)
    };
    const float2 c = corners[vid];
    const float x = mix(u.viewRect.x, u.viewRect.z, c.x);
    const float y = mix(u.viewRect.w, u.viewRect.y, c.y);
    VertexOut out;
    out.position = float4(x, y, 0.0, 1.0);
    out.texCoord = float2(mix(u.srcRect.x, u.srcRect.z, c.x),
                          mix(u.srcRect.y, u.srcRect.w, c.y));
    return out;
}

static inline float3 nv12ToRgb(float yRaw, float2 cbcrRaw, int colorMode) {
    const bool isFull = (colorMode == 2 || colorMode == 4);
    const bool is601  = (colorMode == 3 || colorMode == 4);
    const float y  = isFull ? yRaw : (yRaw - (16.0 / 255.0)) * (255.0 / 219.0);
    const float cb = isFull ? (cbcrRaw.x - 0.5) : (cbcrRaw.x - (128.0 / 255.0)) * (255.0 / 224.0);
    const float cr = isFull ? (cbcrRaw.y - 0.5) : (cbcrRaw.y - (128.0 / 255.0)) * (255.0 / 224.0);
    float r, g, b;
    if (is601) {
        r = y + 1.402    * cr;
        g = y - 0.344136 * cb - 0.714136 * cr;
        b = y + 1.772    * cb;
    } else {
        r = y + 1.5748   * cr;
        g = y - 0.187324 * cb - 0.468124 * cr;
        b = y + 1.8556   * cb;
    }
    return clamp(float3(r, g, b), 0.0, 1.0);
}

static inline float3 sampleFrame(texture2d<float> texY,
                                 texture2d<float> texCbCr,
                                 sampler s,
                                 float2 uv,
                                 int colorMode) {
    if (colorMode > 0) {
        return nv12ToRgb(texY.sample(s, uv).r, texCbCr.sample(s, uv).rg, colorMode);
    }
    return texY.sample(s, uv).rgb;
}

// Lightweight 5-tap Contrast-Adaptive Sharpening (CAS) for crisp 2K/4K streaming
static inline float3 sampleFrameCAS(texture2d<float> texY,
                                    texture2d<float> texCbCr,
                                    sampler s,
                                    float2 uv,
                                    float2 invSize,
                                    int colorMode,
                                    float sharpness) {
    const float3 c = sampleFrame(texY, texCbCr, s, uv, colorMode);
    if (sharpness <= 0.001) return c;
    const float3 n = sampleFrame(texY, texCbCr, s, uv + float2(0.0, -invSize.y), colorMode);
    const float3 e = sampleFrame(texY, texCbCr, s, uv + float2( invSize.x, 0.0), colorMode);
    const float3 w = sampleFrame(texY, texCbCr, s, uv + float2(-invSize.x, 0.0), colorMode);
    const float3 so = sampleFrame(texY, texCbCr, s, uv + float2(0.0,  invSize.y), colorMode);

    const float3 mn = min(min(min(n, so), min(e, w)), c);
    const float3 mx = max(max(max(n, so), max(e, w)), c);
    const float3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, float3(1e-4)), 0.0, 1.0));
    const float3 wt = -amp * (sharpness * 0.25);
    const float3 sharpened = (c + (n + so + e + w) * wt) / (1.0 + 4.0 * wt);
    return clamp(sharpened, 0.0, 1.0);
}

fragment float4 pushfps_fragment(VertexOut in [[stage_in]],
                                 constant FrameUniforms& u [[buffer(0)]],
                                 texture2d<float> texA_Y    [[texture(0)]],
                                 texture2d<float> texA_CbCr [[texture(1)]],
                                 texture2d<float> texB_Y    [[texture(2)]],
                                 texture2d<float> texB_CbCr [[texture(3)]],
                                 texture2d<float> fieldF    [[texture(4)]],
                                 texture2d<float> fieldK    [[texture(5)]],
                                 texture2d<float> hudMask   [[texture(6)]]) {
    constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 uv = in.texCoord;
    const float2 p = uv * u.frameSize;
    const float2 invSize = 1.0 / max(u.frameSize, float2(1.0));
    const int colorMode = int(u.isNv12 + 0.5);
    const bool isNv12 = (colorMode > 0);
    float3 color;

    // Evaluate game-preset HUD protection boxes (rectangles and ellipses matching v4.8.0 NrProtection).
    float boxWeight = 0.0;
    bool onOutline = false;
    const int nBoxes = int(u.hudBoxCount + 0.5);
    const float feather = max(u.hudFeatherPx, 1.0);
    for (int i = 0; i < 4; ++i) {
        if (i >= nBoxes) break;
        float4 r = u.hudBoxes[i] * float4(u.frameSize, u.frameSize);
        const bool isEllipse = (r.z < r.x);
        if (isEllipse) r = float4(r.z, r.y, r.x, r.w);
        if (r.z <= r.x || r.w <= r.y) continue;
        float minD;
        if (isEllipse) {
            const float2 centre = (r.xy + r.zw) * 0.5;
            const float2 axis = max((r.zw - r.xy) * 0.5, float2(1e-3));
            minD = (1.0 - length((p - centre) / axis)) * min(axis.x, axis.y);
        } else {
            minD = min(min(p.x - r.x, r.z - p.x), min(p.y - r.y, r.w - p.y));
        }
        const float w = smoothstep(0.0, feather, minD);
        boxWeight = max(boxWeight, w);
        if (u.showHudOutline > 0.5 && minD >= 0.0 && minD <= 2.2) {
            onOutline = true;
        }
    }

    if (u.mode < 0.5) {
        color = sampleFrameCAS(texA_Y, texA_CbCr, linearClamp, uv, invSize, colorMode, u.sharpness);
    } else if (u.mode > 1.5) {
        // PushFlow IA (RIFE v4.25-lite on Apple M4 Neural Engine) full-resolution motion reconstruction!
        // fieldF holds RGBA16Float [grid0.x, grid0.y, grid1.x, grid1.y] (-1..1, align_corners=1) at model size u.fieldGrid;
        // fieldK holds R16Float neural occlusion/blend mask (share of frame A at t=0.5).
        // Every output pixel samples the FULL-RESOLUTION 2K/1080p NV12 frames -> zero neural blur!
        const float t = u.phase;
        const float2 modelSz = max(u.fieldGrid, float2(2.0));
        const float4 grids = fieldF.sample(linearClamp, uv);
        const float mMid = clamp(fieldK.sample(linearClamp, uv).r, 0.0, 1.0);

        const float2 xm0 = (grids.xy + 1.0) * 0.5 * (modelSz - 1.0);
        const float2 xm1 = (grids.zw + 1.0) * 0.5 * (modelSz - 1.0);
        const float2 uv0Mid = (xm0 + 0.5) / modelSz;
        const float2 uv1Mid = (xm1 + 0.5) / modelSz;

        // Exact RIFE grids at t=0.5, smoothly scaled for continuous VSync phase t in (0, 1) (2x/4x)
        const float2 uvMin = invSize * 0.5;
        const float2 uvMax = float2(1.0) - invSize * 0.5;
        const float2 uvA = clamp(uv + (uv0Mid - uv) * (2.0 * t), uvMin, uvMax);
        const float2 uvB = clamp(uv + (uv1Mid - uv) * (2.0 * (1.0 - t)), uvMin, uvMax);

        const float3 sampleA = sampleFrameCAS(texA_Y, texA_CbCr, linearClamp, uvA, invSize, colorMode, u.sharpness);
        const float3 sampleB = sampleFrameCAS(texB_Y, texB_CbCr, linearClamp, uvB, invSize, colorMode, u.sharpness);

        // At t=0.5: midEnvelope=1 -> shareA = mMid (exact RIFE output: sampleA * mMid + sampleB * (1 - mMid)).
        // Near t->0 or t->1: smoothly converges to Frame A or Frame B.
        const float midEnvelope = 1.0 - abs(2.0 * t - 1.0);
        const float shareB = clamp(t + (0.5 - mMid) * midEnvelope, 0.0, 1.0);
        float3 c = mix(sampleA, sampleB, shareB);

        float hudProtect = boxWeight;
        if (u.hudMaskOn > 0.5) {
            hudProtect = max(hudProtect, hudMask.sample(linearClamp, uv).r);
        }
        if (hudProtect > 0.001) {
            const float3 held = (t < 0.5)
                ? sampleFrameCAS(texA_Y, texA_CbCr, linearClamp, uv, invSize, colorMode, u.sharpness)
                : sampleFrameCAS(texB_Y, texB_CbCr, linearClamp, uv, invSize, colorMode, u.sharpness);
            c = mix(c, held, hudProtect);
        }
        color = c;
    } else {
        const float t = u.phase;
        // Hardware bilinear sample directly from RG16Float GPU optical flow fields!
        const float2 vf = fieldF.sample(linearClamp, uv).xy;
        const float2 vk = -fieldK.sample(linearClamp, uv).xy;

        // Clamp warped UVs strictly inside texel centers (v4.8.0 border white-edge fix during fast pans)
        const float2 uvMin = invSize * 0.5;
        const float2 uvMax = float2(1.0) - invSize * 0.5;
        const float2 uvA1 = clamp((p - t * vf) * invSize, uvMin, uvMax);
        const float2 uvB1 = clamp((p + (1.0 - t) * vf) * invSize, uvMin, uvMax);
        const float2 uvA2 = clamp((p - t * vk) * invSize, uvMin, uvMax);
        const float2 uvB2 = clamp((p + (1.0 - t) * vk) * invSize, uvMin, uvMax);

        const float3 a1 = sampleFrameCAS(texA_Y, texA_CbCr, linearClamp, uvA1, invSize, colorMode, u.sharpness);
        const float3 b1 = sampleFrameCAS(texB_Y, texB_CbCr, linearClamp, uvB1, invSize, colorMode, u.sharpness);
        const float3 a2 = sampleFrameCAS(texA_Y, texA_CbCr, linearClamp, uvA2, invSize, colorMode, u.sharpness);
        const float3 b2 = sampleFrameCAS(texB_Y, texB_CbCr, linearClamp, uvB2, invSize, colorMode, u.sharpness);

        const float e1 = dot(abs(a1 - b1), float3(1.0 / 3.0));
        const float e2 = dot(abs(a2 - b2), float3(1.0 / 3.0));
        const float eps = 4.0 / 255.0;
        const float w1 = 1.0 / ((e1 + eps) * (e1 + eps));
        const float w2 = 1.0 / ((e2 + eps) * (e2 + eps));
        float3 c = (mix(a1, b1, t) * w1 + mix(a2, b2, t) * w2) / (w1 + w2);

        // Combine photometric occlusion with Forward-Backward flow consistency (|vf - vk|).
        // When a foreground character/object covers or uncovers background, vf and vk diverge ->
        // falling back cleanly to the better-matched nearest frame eliminates double-outline ghosting!
        const float colorOcc = smoothstep(u.errLow, u.errHigh, min(e1, e2));
        const float fbDivergence = length(vf - vk);
        const float fbOcc = smoothstep(4.5, 18.0, fbDivergence);
        const float occlusion = max(colorOcc, fbOcc * 0.88);
        const bool firstBetter = e1 <= e2;
        const float3 nearSample = t < 0.5 ? (firstBetter ? a1 : a2) : (firstBetter ? b1 : b2);
        c = mix(c, nearSample, occlusion);

        float hudProtect = boxWeight;
        if (u.hudMaskOn > 0.5) {
            hudProtect = max(hudProtect, hudMask.sample(linearClamp, uv).r);
        }
        if (hudProtect > 0.001) {
            const float3 held = (t < 0.5)
                ? sampleFrameCAS(texA_Y, texA_CbCr, linearClamp, uv, invSize, colorMode, u.sharpness)
                : sampleFrameCAS(texB_Y, texB_CbCr, linearClamp, uv, invSize, colorMode, u.sharpness);
            c = mix(c, held, hudProtect);
        }
        color = c;
    }

    // PushFPS v4.9.0 Band Smoothing (8-direction flat-ramp check + 8-bit anti-banding dither)
    if (u.deband > 0.5 && u.mode < 0.5 && !isNv12) {
        const float bandStep = (u.deband > 1.5) ? (2.5 / 255.0) : (1.5 / 255.0);
        const float radius = (u.deband > 1.5) ? 12.0 : 8.0;
        const float3 limit = float3(bandStep);
        const float2 px = in.position.xy;
        const float angle = pushDebandHash(px) * 6.2831853;
        const float reach = radius * (0.5 + 0.5 * pushDebandHash(px + float2(17.0, 29.0)));
        float3 sum = float3(0.0);
        bool isFlat = true;
        for (int i = 0; i < 4; ++i) {
            const float a = angle + 0.7853982 * float(i);
            const float2 toward = reach * float2(cos(a), sin(a)) * invSize;
            const float3 s1 = texA_Y.sample(linearClamp, uv + toward).rgb;
            const float3 s2 = texA_Y.sample(linearClamp, uv - toward).rgb;
            isFlat = isFlat && all(abs(s1 - color) <= limit) && all(abs(s2 - color) <= limit);
            sum += s1 + s2;
        }
        if (isFlat) {
            color = sum * 0.125;
        }
        color = clamp(color + (pushDebandHash(px + float2(41.0, 7.0)) - 0.5) / 255.0, 0.0, 1.0);
    } else if (u.deband > 0.5) {
        const float2 px = in.position.xy;
        color = clamp(color + (pushDebandHash(px + float2(41.0, 7.0)) - 0.5) / 255.0, 0.0, 1.0);
    }

    color = (color - 0.5) * u.contrast + 0.5 + u.brightness;
    const float luma = dot(color, float3(0.2126, 0.7152, 0.0722));
    color = mix(float3(luma), color, u.saturation);
    color = pow(clamp(color, 0.0, 1.0), float3(1.0 / max(u.gamma, 0.1)));

    if (onOutline) {
        // PushFPS neon accent (#89F52A) border for visual HUD box verification
        color = mix(color, float3(0.537, 0.961, 0.165), 0.85);
    }
    return float4(color, 1.0);
}
