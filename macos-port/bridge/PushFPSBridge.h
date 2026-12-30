// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#import <Foundation/Foundation.h>
#import "../render/MetalFrameView.h"

NS_ASSUME_NONNULL_BEGIN

@interface PushFPSXboxConsole : NSObject
@property (nonatomic, copy) NSString* serverId;
@property (nonatomic, copy) NSString* name;
@property (nonatomic, copy) NSString* powerState;
@property (nonatomic, copy) NSString* consoleType;
@property (nonatomic, assign) BOOL outOfHomeWarning;
@end

@interface PushFPSCaptureDevice : NSObject
@property (nonatomic, copy) NSString* uniqueId;
@property (nonatomic, copy) NSString* name;
@property (nonatomic, assign) BOOL isExternalCapture;
@end

@interface PushFPSSnapshot : NSObject
@property (nonatomic, assign) BOOL running;
@property (nonatomic, copy) NSString* sourceKind;       // "", "xbox", "test", "camera"
@property (nonatomic, assign) BOOL xboxSignedIn;
@property (nonatomic, assign) int xboxState;            // 0=Idle, 1=Starting, 2=Connecting, 3=Streaming, 4=Ended, 5=Failed
@property (nonatomic, copy) NSString* xboxMessage;
@property (nonatomic, assign) BOOL xboxHardwareDecode;
@property (nonatomic, assign) int width;
@property (nonatomic, assign) int height;
@property (nonatomic, assign) double transportFps;
@property (nonatomic, assign) double contentFps;
@property (nonatomic, assign) double outputFps;
@property (nonatomic, assign) double delayMs;
@property (nonatomic, assign) double latencyMs;
@property (nonatomic, assign) double estimateMs;
@property (nonatomic, assign) double decodeMs;
@property (nonatomic, assign) double rttMs;
@property (nonatomic, assign) double videoMbps;
@property (nonatomic, assign) double wifiBurstMs;
@property (nonatomic, assign) uint64_t dropped;
@property (nonatomic, assign) uint64_t decodeErrors;
@property (nonatomic, assign) BOOL autoPassthrough;
@property (nonatomic, assign) BOOL metalGpuActive;
@property (nonatomic, assign) BOOL metalFXActive;
@property (nonatomic, assign) BOOL pushFlowAvailable;
@property (nonatomic, assign) BOOL pushFlowActive;
@property (nonatomic, assign) BOOL awdlSuppressed;      // YES when awdl0 is currently DOWN (0 ms Handoff/AirDrop pulses)
@property (nonatomic, assign) BOOL awdlAutoAuthorized;  // YES when one-time sudoers rule is installed for hands-free auto toggle
@property (nonatomic, assign) BOOL noVideoWarning;
@property (nonatomic, assign) int outputWidth;
@property (nonatomic, assign) int outputHeight;

@property (nonatomic, assign) BOOL controllerConnected;
@property (nonatomic, copy) NSString* controllerName;
@property (nonatomic, assign) BOOL controllerUsbDetected;
@property (nonatomic, copy) NSString* controllerUsbName;
@property (nonatomic, assign) BOOL controllerHaptics;
@property (nonatomic, assign) uint16_t controllerButtons;
@property (nonatomic, assign) int16_t leftX;
@property (nonatomic, assign) int16_t leftY;
@property (nonatomic, assign) int16_t rightX;
@property (nonatomic, assign) int16_t rightY;
@property (nonatomic, assign) uint16_t leftTrigger;
@property (nonatomic, assign) uint16_t rightTrigger;
@end

@interface PushFPSBridge : NSObject

+ (instancetype)shared;

@property (nonatomic, assign) int targetMode;          // 0=Off, 1=60, 2=120, 3=Match display
@property (nonatomic, assign) BOOL hudLock;
@property (nonatomic, assign) BOOL hudBoxesEnabled;
@property (nonatomic, assign) BOOL showHudOutline;
@property (nonatomic, assign) BOOL removeDuplicates;
@property (nonatomic, assign) BOOL pacingRepair;
@property (nonatomic, assign) BOOL lowLatency;
@property (nonatomic, assign) BOOL autoSuppressAwdl;   // Automatically pause macOS awdl0 (Handoff/AirDrop) while streaming, restore on exit
@property (nonatomic, assign) int quality;             // 0=Fast, 1=Fine
@property (nonatomic, assign) int fgBackend;           // 0=Metal Optical 8x8, 1=PushFlow IA (RIFE M4 Neural Engine)
@property (nonatomic, assign) BOOL directPresent;      // YES = VSync Off + maximumDrawableCount=2 (~10-15 ms lower WindowServer latency)
@property (nonatomic, assign) BOOL showStats;
@property (nonatomic, assign) BOOL gamepadEnabled;
@property (nonatomic, assign) BOOL audioEnabled;
@property (nonatomic, assign) float audioVolume;
@property (nonatomic, assign) int audioTrimMs;
@property (nonatomic, assign) int fillMode;
@property (nonatomic, assign) int upscaleMode;         // 0=1080p, 1=2K (1440p), 2=4K (2160p) Metal output upscaling
@property (nonatomic, assign) int hdmiCaptureMode;     // 0=1080p 30 Hz, 1=2K (2560x1440) 30 Hz HDMI capture input
@property (nonatomic, copy) NSString* presetId;        // "gta6" by default
@property (nonatomic, readonly) BOOL isPortableMode;
@property (nonatomic, readonly) NSString* configFilePath;

- (void)attachMetalView:(PushFPSMetalView*)view;
- (void)applyHudBoxesCount:(int)count
                      box0:(simd_float4)b0
                      box1:(simd_float4)b1
                      box2:(simd_float4)b2
                      box3:(simd_float4)b3
                 featherPx:(float)feather;
- (void)setWindowFocused:(BOOL)focused;
- (void)saveConfig;

// Xbox account & streaming
- (void)beginXboxSignInWithCodeHandler:(void (^)(NSString* userCode, NSString* verificationUri))codeHandler
                            completion:(void (^)(BOOL signedIn, NSString* _Nullable error))completion;
- (void)cancelXboxSignIn;
- (void)signOutXbox;
- (void)refreshXboxConsoles:(void (^)(NSArray<PushFPSXboxConsole*>* consoles, NSString* _Nullable error))completion;
- (void)connectXboxServerId:(NSString*)serverId;
// Soft standby ("apagado simple", NOT full shutdown) / wake through Xbox Live, to reset the console's streaming.
- (void)sleepXboxServerId:(NSString*)serverId completion:(void (^)(BOOL ok, NSString* message))completion;
- (void)rebootXboxServerId:(NSString*)serverId completion:(void (^)(BOOL ok, NSString* message))completion;
- (void)wakeXboxServerId:(NSString*)serverId completion:(void (^)(BOOL ok, NSString* message))completion;
- (void)authorizeAutoAwdlWithCompletion:(void (^)(BOOL ok, NSString* message))completion;

// Local sources
- (void)startTestPattern:(BOOL)uneven;
- (NSArray<PushFPSCaptureDevice*>*)listCaptureDevices;
- (BOOL)startCaptureDevice:(NSString*)uniqueId;
- (void)stopAll;

- (PushFPSSnapshot*)pollSnapshot;

@end

NS_ASSUME_NONNULL_END
