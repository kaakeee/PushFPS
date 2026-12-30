// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#import <Cocoa/Cocoa.h>
#import <MetalKit/MetalKit.h>

#include <simd/simd.h>

#ifdef __cplusplus
#include "MetalEngineMac.h"
#include <functional>
#include <memory>
#endif

NS_ASSUME_NONNULL_BEGIN

@interface PushFPSMetalView : MTKView <MTKViewDelegate>

@property (nonatomic, assign) int fillMode;              // 0 = bars, 1 = crop fill, 2 = stretch
@property (nonatomic, assign) int upscaleMode;           // 0 = 1080p, 1 = 2K (1440p), 2 = 4K (2160p) Metal output
@property (nonatomic, assign) float brightness;
@property (nonatomic, assign) float contrast;
@property (nonatomic, assign) float saturation;
@property (nonatomic, assign) float gammaValue;
@property (nonatomic, assign) float hudFeatherPx;
@property (nonatomic, assign) float sharpness;           // 0..0.5 CAS sharpening
@property (nonatomic, assign) BOOL showHudOutline;
@property (nonatomic, assign) BOOL directPresent;        // YES = VSync Off + maximumDrawableCount=2 (~10-15 ms lower WindowServer latency)
@property (nonatomic, readonly) BOOL metalFXActive;      // YES when Apple MetalFX Spatial Super-Resolution is upscaling (e.g. -> 4K TV)
@property (nonatomic, copy, nullable) void (^onDoubleClick)(void);
@property (nonatomic, copy, nullable) void (^onToggleStats)(void);
@property (nonatomic, copy, nullable) void (^onEscape)(void);
@property (nonatomic, copy, nullable) void (^onMouseActivity)(void);
@property (nonatomic, copy, nullable) void (^onFocusChanged)(BOOL focused);

- (void)setHudBoxCount:(int)count
                  box0:(simd_float4)b0
                  box1:(simd_float4)b1
                  box2:(simd_float4)b2
                  box3:(simd_float4)b3;

#ifdef __cplusplus
- (void)setEngine:(std::shared_ptr<pushfps_mac::MetalEngineMac>)engine;
- (void)setOnRealFramePresented:(std::function<void()>)callback;
#endif

@end

NS_ASSUME_NONNULL_END
