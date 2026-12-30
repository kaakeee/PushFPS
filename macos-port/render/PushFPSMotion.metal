// SPDX-License-Identifier: GPL-3.0-or-later
// Native Apple Silicon (M4) Metal Compute kernels for zero-copy PushFPS frame generation:
// - Direct NV12 / BGRA -> L1..L3 luma pyramid (zero CPU pixel copies)
// - GPU duplicate-frame detector (60 Hz -> 30 FPS)
// - Hierarchical bidirectional optical flow (L3 coarse -> L2/L1 parabolic sub-pixel refine -> 3x3 median smooth)
// - GPU Live HUD Lock mask
#include <metal_stdlib>
using namespace metal;

struct FlowParams {
    uint2 gridSize;
    uint2 lumaSize;
    float blockStep;     // pixels per block at current pyramid level
    float scaleToFull;   // multiply level-px vector by this to get full-res px vector
    int   searchRadiusX;
    int   searchRadiusY;
};

struct HudParams {
    uint2 lumaSize;
    uint  resetFlag;
    uint  pad;
};

struct LumaParams {
    uint isFullRange;
    uint pad0;
    uint pad1;
    uint pad2;
};

// 1. Build L1 (half-res) full-range luma directly from zero-copy VideoToolbox/UVC NV12 Y plane.
kernel void pushfps_luma_half_from_nv12(
    texture2d<float, access::read>  srcY  [[texture(0)]],
    texture2d<float, access::write> dstL1 [[texture(1)]],
    constant LumaParams&            lp    [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint dstW = dstL1.get_width();
    const uint dstH = dstL1.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    const uint srcW = srcY.get_width();
    const uint srcH = srcY.get_height();
    const uint2 p0 = uint2(min(gid.x * 2,     srcW - 1), min(gid.y * 2,     srcH - 1));
    const uint2 p1 = uint2(min(gid.x * 2 + 1, srcW - 1), min(gid.y * 2,     srcH - 1));
    const uint2 p2 = uint2(min(gid.x * 2,     srcW - 1), min(gid.y * 2 + 1, srcH - 1));
    const uint2 p3 = uint2(min(gid.x * 2 + 1, srcW - 1), min(gid.y * 2 + 1, srcH - 1));

    const float avg = 0.25 * (srcY.read(p0).r + srcY.read(p1).r + srcY.read(p2).r + srcY.read(p3).r);
    const float fullY = (lp.isFullRange != 0u)
        ? clamp(avg, 0.0, 1.0)
        : clamp((avg - (16.0 / 255.0)) * (255.0 / 219.0), 0.0, 1.0);
    dstL1.write(float4(fullY, 0.0, 0.0, 1.0), gid);
}

// 2. Build L1 (half-res) luma from BGRA texture (Test Pattern / HDMI Capture).
kernel void pushfps_luma_half_from_bgra(
    texture2d<float, access::read>  srcBgra [[texture(0)]],
    texture2d<float, access::write> dstL1   [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint dstW = dstL1.get_width();
    const uint dstH = dstL1.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    const uint srcW = srcBgra.get_width();
    const uint srcH = srcBgra.get_height();
    const uint2 p0 = uint2(min(gid.x * 2,     srcW - 1), min(gid.y * 2,     srcH - 1));
    const uint2 p1 = uint2(min(gid.x * 2 + 1, srcW - 1), min(gid.y * 2,     srcH - 1));
    const uint2 p2 = uint2(min(gid.x * 2,     srcW - 1), min(gid.y * 2 + 1, srcH - 1));
    const uint2 p3 = uint2(min(gid.x * 2 + 1, srcW - 1), min(gid.y * 2 + 1, srcH - 1));

    const float3 rgb = 0.25 * (srcBgra.read(p0).rgb + srcBgra.read(p1).rgb +
                               srcBgra.read(p2).rgb + srcBgra.read(p3).rgb);
    const float y = clamp(dot(rgb, float3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    dstL1.write(float4(y, 0.0, 0.0, 1.0), gid);
}

// 3. Generic 2x box downsample (L1 -> L2, L2 -> L3).
kernel void pushfps_downsample_2x(
    texture2d<float, access::read>  src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint dstW = dst.get_width();
    const uint dstH = dst.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    const uint srcW = src.get_width();
    const uint srcH = src.get_height();
    const uint2 p0 = uint2(min(gid.x * 2,     srcW - 1), min(gid.y * 2,     srcH - 1));
    const uint2 p1 = uint2(min(gid.x * 2 + 1, srcW - 1), min(gid.y * 2,     srcH - 1));
    const uint2 p2 = uint2(min(gid.x * 2,     srcW - 1), min(gid.y * 2 + 1, srcH - 1));
    const uint2 p3 = uint2(min(gid.x * 2 + 1, srcW - 1), min(gid.y * 2 + 1, srcH - 1));

    const float avg = 0.25 * (src.read(p0).r + src.read(p1).r + src.read(p2).r + src.read(p3).r);
    dst.write(float4(avg, 0.0, 0.0, 1.0), gid);
}

// 4. Fast GPU duplicate-frame SAD detector on L2 (1/4 res).
// stats[0] = sum of |a - b| * 255, stats[1] = count of pixels where |a - b| >= 10/255, stats[2] = pixel count.
kernel void pushfps_dedup_sad(
    texture2d<float, access::read> prevL2 [[texture(0)]],
    texture2d<float, access::read> currL2 [[texture(1)]],
    device atomic_uint*            stats  [[buffer(0)]],
    uint2 gid  [[thread_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup uint tgSum[256];
    threadgroup uint tgChg[256];
    threadgroup uint tgCnt[256];

    const uint w = currL2.get_width();
    const uint h = currL2.get_height();
    uint diff255 = 0;
    uint chg = 0;
    uint cnt = 0;
    if (gid.x < w && gid.y < h) {
        const float d = abs(currL2.read(gid).r - prevL2.read(gid).r) * 255.0;
        diff255 = uint(d + 0.5);
        chg = (d >= 10.0) ? 1u : 0u;
        cnt = 1u;
    }
    tgSum[tid] = diff255;
    tgChg[tid] = chg;
    tgCnt[tid] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            tgSum[tid] += tgSum[tid + s];
            tgChg[tid] += tgChg[tid + s];
            tgCnt[tid] += tgCnt[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0 && tgCnt[0] > 0) {
        atomic_fetch_add_explicit(&stats[0], tgSum[0], memory_order_relaxed);
        atomic_fetch_add_explicit(&stats[1], tgChg[0], memory_order_relaxed);
        atomic_fetch_add_explicit(&stats[2], tgCnt[0], memory_order_relaxed);
    }
}

// 5. Coarse optical flow at L3 (1/8 res). Outputs full-res pixel displacement in RG16Float.
kernel void pushfps_flow_coarse(
    texture2d<float, access::sample> srcA    [[texture(0)]],
    texture2d<float, access::sample> srcB    [[texture(1)]],
    texture2d<float, access::write>  dstFlow [[texture(2)]],
    constant FlowParams&             p       [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridSize.x || gid.y >= p.gridSize.y) return;

    constexpr sampler linPx(coord::pixel, address::clamp_to_edge, filter::linear);
    const float2 center = (float2(gid) + 0.5) * p.blockStep;

    // Cache 8-tap checkerboard of 4x4 reference patch from srcA in registers (2x faster, same structure)
    constexpr float2 kOffsets[8] = {
        float2(-1.5, -1.5), float2( 0.5, -1.5),
        float2(-0.5, -0.5), float2( 1.5, -0.5),
        float2(-1.5,  0.5), float2( 0.5,  0.5),
        float2(-0.5,  1.5), float2( 1.5,  1.5)
    };
    float ref[8];
    for (int i = 0; i < 8; ++i) {
        ref[i] = srcA.sample(linPx, center + kOffsets[i]).r;
    }

    float bestCost = 1e9;
    float2 bestD = float2(0.0);

    // Stage 1: stride-2 search over [-8..+8] x [-6..+6] (63 candidates)
    for (int dy = -p.searchRadiusY; dy <= p.searchRadiusY; dy += 2) {
        for (int dx = -p.searchRadiusX; dx <= p.searchRadiusX; dx += 2) {
            const float2 base = center + float2(float(dx), float(dy));
            float sad = 0.0;
            for (int i = 0; i < 8; ++i) {
                sad += abs(ref[i] - srcB.sample(linPx, base + kOffsets[i]).r);
            }
            const float cost = sad + 0.0015 * (abs(float(dx)) + abs(float(dy)));
            if (cost < bestCost) {
                bestCost = cost;
                bestD = float2(float(dx), float(dy));
            }
        }
    }

    // Stage 2: local +-1 refinement around stride-2 winner (8 candidates)
    const float2 win = bestD;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const float2 cand = win + float2(float(dx), float(dy));
            const float2 base = center + cand;
            float sad = 0.0;
            for (int i = 0; i < 8; ++i) {
                sad += abs(ref[i] - srcB.sample(linPx, base + kOffsets[i]).r);
            }
            const float cost = sad + 0.0015 * (abs(cand.x) + abs(cand.y));
            if (cost < bestCost) {
                bestCost = cost;
                bestD = cand;
            }
        }
    }

    dstFlow.write(float4(bestD * p.scaleToFull, 0.0, 0.0), gid);
}

static inline float evalPatch8(
    texture2d<float, access::sample> srcB,
    sampler linPx,
    thread const float (&ref)[8],
    float2 base,
    float stepPx)
{
    constexpr float2 kOffsets[8] = {
        float2(-1.5, -1.5), float2( 0.5, -1.5),
        float2(-0.5, -0.5), float2( 1.5, -0.5),
        float2(-1.5,  0.5), float2( 0.5,  0.5),
        float2(-0.5,  1.5), float2( 1.5,  1.5)
    };
    float sad = 0.0;
    for (int i = 0; i < 8; ++i) {
        sad += abs(ref[i] - srcB.sample(linPx, base + kOffsets[i] * stepPx).r);
    }
    return sad;
}

// 6. Fine optical flow refinement at L2 (1/4 res) or L1 (1/2 res) with 5-neighbor propagation + parabolic sub-pixel fit.
kernel void pushfps_flow_refine(
    texture2d<float, access::sample> srcA     [[texture(0)]],
    texture2d<float, access::sample> srcB     [[texture(1)]],
    texture2d<float, access::read>   prevFlow [[texture(2)]],
    texture2d<float, access::write>  dstFlow  [[texture(3)]],
    constant FlowParams&             p        [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridSize.x || gid.y >= p.gridSize.y) return;

    constexpr sampler linPx(coord::pixel, address::clamp_to_edge, filter::linear);
    const float2 center = (float2(gid) + 0.5) * p.blockStep;
    const float patchStep = max(1.0, p.blockStep * 0.25);

    constexpr float2 kOffsets[8] = {
        float2(-1.5, -1.5), float2( 0.5, -1.5),
        float2(-0.5, -0.5), float2( 1.5, -0.5),
        float2(-1.5,  0.5), float2( 0.5,  0.5),
        float2(-0.5,  1.5), float2( 1.5,  1.5)
    };
    float ref[8];
    for (int i = 0; i < 8; ++i) {
        ref[i] = srcA.sample(linPx, center + kOffsets[i] * patchStep).r;
    }

    const int gx = int(gid.x);
    const int gy = int(gid.y);
    const int maxX = int(p.gridSize.x) - 1;
    const int maxY = int(p.gridSize.y) - 1;
    const float invScale = 1.0 / p.scaleToFull;

    // 6 candidates: center, 4 spatial neighbors, and zero motion
    float2 cands[6];
    cands[0] = prevFlow.read(uint2(gx, gy)).xy * invScale;
    cands[1] = prevFlow.read(uint2(max(gx - 1, 0), gy)).xy * invScale;
    cands[2] = prevFlow.read(uint2(min(gx + 1, maxX), gy)).xy * invScale;
    cands[3] = prevFlow.read(uint2(gx, max(gy - 1, 0))).xy * invScale;
    cands[4] = prevFlow.read(uint2(gx, min(gy + 1, maxY))).xy * invScale;
    cands[5] = float2(0.0);

    float2 seed = cands[0];
    float bestCandCost = 1e9;
    for (int i = 0; i < 6; ++i) {
        const float c = evalPatch8(srcB, linPx, ref, center + cands[i], patchStep) +
                        0.0010 * (abs(cands[i].x) + abs(cands[i].y));
        if (c < bestCandCost) {
            bestCandCost = c;
            seed = cands[i];
        }
    }

    // Refine in [-r..+r] around best candidate
    const int r = max(1, p.searchRadiusX);
    float2 bestD = seed;
    float bestCost = bestCandCost;
    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const float2 cand = seed + float2(float(dx), float(dy));
            const float c = evalPatch8(srcB, linPx, ref, center + cand, patchStep) +
                            0.0008 * (abs(cand.x) + abs(cand.y));
            if (c < bestCost) {
                bestCost = c;
                bestD = cand;
            }
        }
    }

    // Parabolic sub-pixel fit in X and Y
    const float cC = evalPatch8(srcB, linPx, ref, center + bestD, patchStep);
    const float cL = evalPatch8(srcB, linPx, ref, center + bestD + float2(-1.0, 0.0), patchStep);
    const float cR = evalPatch8(srcB, linPx, ref, center + bestD + float2( 1.0, 0.0), patchStep);
    const float cU = evalPatch8(srcB, linPx, ref, center + bestD + float2(0.0, -1.0), patchStep);
    const float cD = evalPatch8(srcB, linPx, ref, center + bestD + float2(0.0,  1.0), patchStep);

    const float denomX = cL + cR - 2.0 * cC;
    const float denomY = cU + cD - 2.0 * cC;
    float subX = (denomX > 1e-4) ? clamp(0.5 * (cL - cR) / denomX, -0.5, 0.5) : 0.0;
    float subY = (denomY > 1e-4) ? clamp(0.5 * (cU - cD) / denomY, -0.5, 0.5) : 0.0;

    const float2 finalFull = (bestD + float2(subX, subY)) * p.scaleToFull;
    dstFlow.write(float4(finalFull, 0.0, 0.0), gid);
}

static inline float median9(thread float v[9]) {
    // Minimal sorting network to find median (element 4) of 9 floats in registers
    #define SWAP(a, b) { float lo = min(v[a], v[b]); float hi = max(v[a], v[b]); v[a] = lo; v[b] = hi; }
    SWAP(1, 2); SWAP(4, 5); SWAP(7, 8);
    SWAP(0, 1); SWAP(3, 4); SWAP(6, 7);
    SWAP(1, 2); SWAP(4, 5); SWAP(7, 8);
    SWAP(0, 3); SWAP(5, 8); SWAP(4, 7);
    SWAP(3, 6); SWAP(1, 4); SWAP(2, 5);
    SWAP(4, 7); SWAP(4, 2); SWAP(6, 4);
    SWAP(4, 2);
    #undef SWAP
    return v[4];
}

// 7. 3x3 edge-preserving median spatial smoothing + scene-cut match error accumulation.
kernel void pushfps_flow_smooth(
    texture2d<float, access::read>   rawFlow [[texture(0)]],
    texture2d<float, access::write>  outFlow [[texture(1)]],
    texture2d<float, access::sample> lumaA   [[texture(2)]],
    texture2d<float, access::sample> lumaB   [[texture(3)]],
    device atomic_uint*              errStat [[buffer(0)]],
    constant FlowParams&             p       [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.gridSize.x || gid.y >= p.gridSize.y) return;

    const int gx = int(gid.x);
    const int gy = int(gid.y);
    const int maxX = int(p.gridSize.x) - 1;
    const int maxY = int(p.gridSize.y) - 1;

    float xs[9], ys[9];
    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        const uint ry = uint(clamp(gy + dy, 0, maxY));
        for (int dx = -1; dx <= 1; ++dx) {
            const uint rx = uint(clamp(gx + dx, 0, maxX));
            const float2 f = rawFlow.read(uint2(rx, ry)).xy;
            xs[k] = f.x;
            ys[k] = f.y;
            ++k;
        }
    }
    const float2 centerV = float2(xs[4], ys[4]);
    const float2 medV = float2(median9(xs), median9(ys));
    const float dist = length(centerV - medV);
    const float2 smoothV = (dist > 6.0) ? medV : mix(medV, centerV, 0.25);

    outFlow.write(float4(smoothV, 0.0, 0.0), gid);

    // Accumulate warped L2 error to detect scene cuts (only when errStat is passed for forward flow)
    if (p.searchRadiusX > 0) {
        constexpr sampler linPx(coord::pixel, address::clamp_to_edge, filter::linear);
        const float2 c = (float2(gid) + 0.5) * p.blockStep;
        const float2 vL2 = smoothV / p.scaleToFull;
        const float a = lumaA.sample(linPx, c).r;
        const float b = lumaB.sample(linPx, c + vL2).r;
        const uint e255 = uint(abs(a - b) * 255.0 + 0.5);
        atomic_fetch_add_explicit(&errStat[0], e255, memory_order_relaxed);
        atomic_fetch_add_explicit(&errStat[1], 1u,   memory_order_relaxed);
    }
}

// 8. GPU Live HUD Lock at L2 (1/4 res): locks pixels that stay stationary while camera moves around them.
kernel void pushfps_hud_lock(
    texture2d<float, access::read>   lumaA     [[texture(0)]],
    texture2d<float, access::read>   lumaB     [[texture(1)]],
    texture2d<float, access::sample> flowF     [[texture(2)]],
    texture2d<float, access::read>   prevStill [[texture(3)]],
    texture2d<float, access::write>  nextStill [[texture(4)]],
    texture2d<float, access::write>  hudMask   [[texture(5)]],
    constant HudParams&              hp        [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= hp.lumaSize.x || gid.y >= hp.lumaSize.y) return;

    constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 uv = (float2(gid) + 0.5) / float2(hp.lumaSize);
    const float d = abs(lumaB.read(gid).r - lumaA.read(gid).r);
    const float flowMag = length(flowF.sample(linearClamp, uv).xy);

    float s = (hp.resetFlag != 0) ? 0.0 : prevStill.read(gid).r;
    if (d < 0.025 && flowMag > 2.5) {
        s = min(1.0, s + 0.34);
    } else if (d < 0.025) {
        s = s * 0.96;
    } else {
        s = max(0.0, s - 0.55);
    }

    nextStill.write(float4(s, 0.0, 0.0, 0.0), gid);
    const float mask = smoothstep(0.45, 0.85, s);
    hudMask.write(float4(mask, 0.0, 0.0, 1.0), gid);
}

struct RifePackParams {
    uint padW;
    uint padH;
    uint colorMode; // 0=BGRA, 1=BT.709 Limited, 2=BT.709 Full, 3=BT.601 Limited, 4=BT.601 Full
    uint pad0;
};

static inline float3 packSampleRgb(
    texture2d<float, access::sample> texY,
    texture2d<float, access::sample> texCbCr,
    sampler s,
    float2 uv,
    uint colorMode)
{
    if (colorMode == 0u) {
        return clamp(texY.sample(s, uv).rgb, 0.0, 1.0);
    }
    const float yRaw = texY.sample(s, uv).r;
    const float2 cbcrRaw = texCbCr.sample(s, uv).rg;
    const bool isFull = (colorMode == 2u || colorMode == 4u);
    const bool is601  = (colorMode == 3u || colorMode == 4u);
    const float y  = isFull ? yRaw : (yRaw - (16.0 / 255.0)) * (255.0 / 219.0);
    const float cb = isFull ? (cbcrRaw.x - 0.5) : (cbcrRaw.x - (128.0 / 255.0)) * (255.0 / 224.0);
    const float cr = isFull ? (cbcrRaw.y - 0.5) : (cbcrRaw.y - (128.0 / 255.0)) * (255.0 / 224.0);
    float3 rgb;
    if (is601) {
        rgb = float3(y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb);
    } else {
        rgb = float3(y + 1.5748 * cr, y - 0.187324 * cb - 0.468124 * cr, y + 1.8556 * cb);
    }
    return clamp(rgb, 0.0, 1.0);
}

// 9. Pack full-res NV12/BGRA frame pair directly into [1, 6, padH, padW] planar FP32 buffer for Apple M4 Neural Engine RIFE!
kernel void pushfps_pack_rife_pair(
    texture2d<float, access::sample> texA_Y    [[texture(0)]],
    texture2d<float, access::sample> texA_CbCr [[texture(1)]],
    texture2d<float, access::sample> texB_Y    [[texture(2)]],
    texture2d<float, access::sample> texB_CbCr [[texture(3)]],
    device float*                    dstTensor [[buffer(0)]],
    constant RifePackParams&         rp        [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= rp.padW || gid.y >= rp.padH) return;
    constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 uv = (float2(gid) + 0.5) / float2(float(rp.padW), float(rp.padH));
    const float3 a = packSampleRgb(texA_Y, texA_CbCr, linearClamp, uv, rp.colorMode);
    const float3 b = packSampleRgb(texB_Y, texB_CbCr, linearClamp, uv, rp.colorMode);

    const uint plane = rp.padW * rp.padH;
    const uint i = gid.y * rp.padW + gid.x;
    dstTensor[0 * plane + i] = a.r;
    dstTensor[1 * plane + i] = a.g;
    dstTensor[2 * plane + i] = a.b;
    dstTensor[3 * plane + i] = b.r;
    dstTensor[4 * plane + i] = b.g;
    dstTensor[5 * plane + i] = b.b;
}
