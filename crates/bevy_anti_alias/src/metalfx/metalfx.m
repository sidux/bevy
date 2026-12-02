// Apple MetalFX temporal upscaling for Bevy (`metalfx` feature, Apple platforms).
//
// Objective-C owns the MetalFX scaler; wgpu owns the Metal device, the textures and the command buffer the scaler is
// encoded into. Adapted from ThreeRT's renderer/src/live/metalfx.m (MIT, https://github.com/meshy-dev/ThreeRT).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#if __has_include(<MetalFX/MetalFX.h>)
#import <MetalFX/MetalFX.h>
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED)
#define BEVY_FX_SDK_SCALE_QUERY (__MAC_OS_X_VERSION_MAX_ALLOWED >= 140000)
#elif defined(__IPHONE_OS_VERSION_MAX_ALLOWED)
#define BEVY_FX_SDK_SCALE_QUERY (__IPHONE_OS_VERSION_MAX_ALLOWED >= 170000)
#else
#define BEVY_FX_SDK_SCALE_QUERY 0
#endif

// A temporal scaler that takes, every frame, an input of any size within the device's supported scales, drawn in
// the top-left corner of textures of the output's size (Bevy's `MainPassResolutionOverride`).
//
// Returns NULL with *why: 1 = MetalFX or its temporal scaler is not available on this OS or device, 3 = it failed.
// scales receives the supported upscale range (output / input): [min, max].
void *bevy_metalfx_create(void *device, uint32_t ow, uint32_t oh, uint32_t color_format, uint32_t depth_format,
                          uint32_t motion_format, uint32_t output_format, float *scales, int32_t *why) {
    @autoreleasepool {
        *why = 1;
#if __has_include(<MetalFX/MetalFX.h>)
        if (@available(macOS 13, iOS 16, *)) {
            // Resolved at runtime, so the same binary runs where MetalFX is missing.
            NSBundle *framework = [NSBundle bundleWithPath:@"/System/Library/Frameworks/MetalFX.framework"];
            if (![framework load]) return NULL;
            Class cls = NSClassFromString(@"MTLFXTemporalScalerDescriptor");
            id<MTLDevice> gpu = (__bridge id<MTLDevice>)device;
            if (!cls || ![cls supportsDevice:gpu]) return NULL;
            scales[0] = 1.0f;
            scales[1] = 2.0f;
#if BEVY_FX_SDK_SCALE_QUERY
            if ([cls respondsToSelector:@selector(supportedInputContentMaxScaleForDevice:)]) {
                scales[0] = [cls supportedInputContentMinScaleForDevice:gpu];
                scales[1] = [cls supportedInputContentMaxScaleForDevice:gpu];
                if (!(scales[0] > 0 && scales[1] >= scales[0])) return NULL;
            }
#endif
            MTLFXTemporalScalerDescriptor *d = [cls new];
            d.inputWidth = ow;
            d.inputHeight = oh;
            d.outputWidth = ow;
            d.outputHeight = oh;
            d.colorTextureFormat = (MTLPixelFormat)color_format;
            d.depthTextureFormat = (MTLPixelFormat)depth_format;
            d.motionTextureFormat = (MTLPixelFormat)motion_format;
            d.outputTextureFormat = (MTLPixelFormat)output_format;
            d.autoExposureEnabled = NO;
            if ([d respondsToSelector:@selector(setInputContentPropertiesEnabled:)]) {
                d.inputContentPropertiesEnabled = YES;
                d.inputContentMinScale = scales[0];
                d.inputContentMaxScale = scales[1];
            }
            id made = [d newTemporalScalerWithDevice:gpu];
            *why = made ? 0 : 3;
            return (__bridge_retained void *)made;
        }
#endif
        return NULL;
    }
}

void bevy_metalfx_release(void *scaler) { CFRelease(scaler); }

// Encodes the scaler into a Metal command buffer. jitter: the input's sub-pixel offset, in input pixels; motion_scale:
// what turns the motion texture's values into input pixels pointing to the previous frame.
void bevy_metalfx_encode(void *scaler, void *command, void *color, void *depth, void *motion, void *output, bool reset,
                         uint32_t iw, uint32_t ih, float jx, float jy, float mx, float my) {
#if __has_include(<MetalFX/MetalFX.h>)
    @autoreleasepool {
        id<MTLFXTemporalScaler> s = (__bridge id<MTLFXTemporalScaler>)scaler;
        s.colorTexture = (__bridge id<MTLTexture>)color;
        s.depthTexture = (__bridge id<MTLTexture>)depth;
        s.motionTexture = (__bridge id<MTLTexture>)motion;
        s.outputTexture = (__bridge id<MTLTexture>)output;
        s.depthReversed = YES;
        s.jitterOffsetX = jx;
        s.jitterOffsetY = jy;
        s.motionVectorScaleX = mx;
        s.motionVectorScaleY = my;
        if ([(id)s respondsToSelector:@selector(setInputContentWidth:)]) {
            s.inputContentWidth = iw;
            s.inputContentHeight = ih;
        }
        s.reset = reset;
        id<MTLCommandBuffer> buffer = (__bridge id<MTLCommandBuffer>)command;
        [s encodeToCommandBuffer:buffer];
        // wgpu's command buffers do not retain what is encoded into them: keep the scaler alive until this one ends.
        [buffer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            (void)completed;
            (void)[(id)s class];
        }];
    }
#endif
}
