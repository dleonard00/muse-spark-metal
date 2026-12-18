#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Decode an image (local path, file://, data:<mime>;base64,..., or http(s)://...)
// into tightly-packed RGB888 uint8 pixels (out_w * out_h * 3 bytes).
// Caller must free *out_rgb_u8 using media_free().
// Returns 0 on success, negative error code on failure.
int media_decode_image_rgb(
    const char* src,
    uint8_t** out_rgb_u8,
    int32_t* out_w,
    int32_t* out_h
);

// High-quality Lanczos resize of tightly-packed RGB888 images via Accelerate/vImage.
// dst_rgb must point to at least dst_w * dst_h * 3 bytes.
// Returns 0 on success, negative error code on failure.
int media_resize_lanczos_rgb(
    const uint8_t* src_rgb,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    uint8_t* dst_rgb
);

// Decode uniformly sampled video frames (local path, file://, data:video/...;base64,...,
// or http(s)://...) matching MuseSparkVideoProcessor.sample_frames() floor rounding and
// even frame count (temporal_patch_size = 2).
// Primary path: AVFoundation (hardware VideoToolbox). Fallback: /opt/homebrew/bin/ffmpeg.
// *out_frames_rgb receives (*out_num_frames * *out_w * *out_h * 3) bytes of RGB888.
// *out_timestamps_f64 receives (*out_num_frames) timestamps in seconds (frame_index / source_fps).
// Caller must free both *out_frames_rgb and *out_timestamps_f64 with media_free().
// Returns 0 on success, negative error code on failure.
int media_decode_video_frames(
    const char* src,
    double target_fps,
    int32_t max_frames,
    uint8_t** out_frames_rgb,
    int32_t* out_num_frames,
    int32_t* out_w,
    int32_t* out_h,
    double** out_timestamps_f64
);

// Decode audio (local path, file://, data:audio/...;base64,..., or http(s)://...)
// into 24,000 Hz mono Float32 linear PCM.
// Primary path: AudioToolbox ExtAudioFile. Fallback: /opt/homebrew/bin/ffmpeg.
// Caller must free *out_pcm_f32 using media_free().
// Returns 0 on success, negative error code on failure.
int media_decode_audio_24k_mono(
    const char* src,
    float** out_pcm_f32,
    size_t* out_num_samples
);

// Free any buffer allocated by media_* functions.
void media_free(void* ptr);

#ifdef __cplusplus
}
#endif
