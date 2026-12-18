#import "media_macos.h"

#import <AVFoundation/AVFoundation.h>
#import <Accelerate/Accelerate.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static const char* kFfmpegPath = "/opt/homebrew/bin/ffmpeg";
static const char* kFfprobePath = "/opt/homebrew/bin/ffprobe";

// -----------------------------------------------------------------------------
// Source resolution helpers (local path, file://, data:;base64,, http(s)://)
// -----------------------------------------------------------------------------

typedef struct {
    NSData* data;         // non-nil for data: or http(s):
    NSString* file_path;  // local file path (either original or materialized temp file)
    BOOL is_temp_file;    // YES => unlink file_path on cleanup
} ResolvedSource;

static NSString* ext_from_mime(NSString* mime) {
    if (!mime || mime.length == 0) return @"bin";
    NSString* m = [mime lowercaseString];
    NSRange semi = [m rangeOfString:@";"];
    if (semi.location != NSNotFound) {
        m = [m substringToIndex:semi.location];
    }
    m = [m stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if ([m isEqualToString:@"video/mp4"]) return @"mp4";
    if ([m isEqualToString:@"video/quicktime"]) return @"mov";
    if ([m isEqualToString:@"video/x-m4v"] || [m isEqualToString:@"video/m4v"]) return @"m4v";
    if ([m isEqualToString:@"video/webm"]) return @"webm";
    if ([m isEqualToString:@"video/x-matroska"]) return @"mkv";
    if ([m isEqualToString:@"video/avi"] || [m isEqualToString:@"video/x-msvideo"]) return @"avi";
    if ([m isEqualToString:@"audio/wav"] || [m isEqualToString:@"audio/x-wav"] || [m isEqualToString:@"audio/wave"]) return @"wav";
    if ([m isEqualToString:@"audio/mpeg"] || [m isEqualToString:@"audio/mp3"]) return @"mp3";
    if ([m isEqualToString:@"audio/mp4"] || [m isEqualToString:@"audio/x-m4a"] || [m isEqualToString:@"audio/m4a"]) return @"m4a";
    if ([m isEqualToString:@"audio/aac"]) return @"aac";
    if ([m isEqualToString:@"audio/flac"] || [m isEqualToString:@"audio/x-flac"]) return @"flac";
    if ([m isEqualToString:@"audio/aiff"] || [m isEqualToString:@"audio/x-aiff"]) return @"aiff";
    if ([m isEqualToString:@"audio/ogg"] || [m isEqualToString:@"audio/opus"]) return @"ogg";
    if ([m isEqualToString:@"audio/webm"]) return @"webm";
    if ([m isEqualToString:@"image/jpeg"] || [m isEqualToString:@"image/jpg"]) return @"jpg";
    if ([m isEqualToString:@"image/png"]) return @"png";
    if ([m isEqualToString:@"image/webp"]) return @"webp";
    if ([m isEqualToString:@"image/heic"]) return @"heic";
    if ([m isEqualToString:@"image/gif"]) return @"gif";
    NSRange slash = [m rangeOfString:@"/"];
    if (slash.location != NSNotFound && slash.location + 1 < m.length) {
        NSString* sub = [m substringFromIndex:slash.location + 1];
        if (sub.length > 0 && sub.length <= 8) return sub;
    }
    return @"bin";
}

static BOOL write_temp_file(NSData* data, NSString* ext, NSString** out_path) {
    NSString* safe_ext = (ext && ext.length > 0) ? ext : @"bin";
    NSString* uuid = [[NSUUID UUID] UUIDString];
    NSString* name = [NSString stringWithFormat:@"muse_spark_media_%@.%@", uuid, safe_ext];
    NSString* path = [NSTemporaryDirectory() stringByAppendingPathComponent:name];
    NSError* err = nil;
    if (![data writeToFile:path options:NSDataWritingAtomic error:&err]) {
        fprintf(stderr, "[media] Failed to write temp file '%s': %s\n",
                path.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
        return NO;
    }
    *out_path = path;
    return YES;
}

static void cleanup_source(ResolvedSource* rs) {
    if (rs->is_temp_file && rs->file_path) {
        unlink(rs->file_path.UTF8String);
    }
    rs->data = nil;
    rs->file_path = nil;
    rs->is_temp_file = NO;
}

// Resolve `src` into memory data (for image) and/or a local file path (when need_file == YES).
static int resolve_source(const char* src, BOOL need_file, ResolvedSource* out) {
    out->data = nil;
    out->file_path = nil;
    out->is_temp_file = NO;
    if (!src || src[0] == '\0') return -1;

    NSString* str = [NSString stringWithUTF8String:src];
    if (!str) return -2;

    // 1. data:<mime>;base64,<b64>
    if (strncasecmp(src, "data:", 5) == 0) {
        NSRange comma = [str rangeOfString:@","];
        if (comma.location == NSNotFound) {
            fprintf(stderr, "[media] Invalid data URI (missing comma)\n");
            return -3;
        }
        NSString* header = [str substringWithRange:NSMakeRange(5, comma.location - 5)];
        NSString* payload = [str substringFromIndex:comma.location + 1];

        NSData* decoded = nil;
        if ([header rangeOfString:@";base64" options:NSCaseInsensitiveSearch].location != NSNotFound) {
            decoded = [[NSData alloc] initWithBase64EncodedString:payload
                                                          options:NSDataBase64DecodingIgnoreUnknownCharacters];
        } else {
            NSString* pct = [payload stringByRemovingPercentEncoding];
            decoded = [pct dataUsingEncoding:NSUTF8StringEncoding];
        }
        if (!decoded || decoded.length == 0) {
            fprintf(stderr, "[media] Failed to decode data URI payload\n");
            return -4;
        }
        out->data = decoded;
        if (need_file) {
            NSString* ext = ext_from_mime(header);
            NSString* tmp = nil;
            if (!write_temp_file(decoded, ext, &tmp)) return -5;
            out->file_path = tmp;
            out->is_temp_file = YES;
        }
        return 0;
    }

    // 2. http(s)://...
    if (strncasecmp(src, "http://", 7) == 0 || strncasecmp(src, "https://", 8) == 0) {
        NSURL* url = [NSURL URLWithString:str];
        if (!url) {
            fprintf(stderr, "[media] Invalid HTTP URL: %s\n", src);
            return -6;
        }
        NSURLSessionConfiguration* cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.timeoutIntervalForRequest = 30.0;
        cfg.timeoutIntervalForResource = 30.0;
        NSURLSession* session = [NSURLSession sessionWithConfiguration:cfg];

        __block NSData* fetched = nil;
        __block NSString* content_type = nil;
        __block NSInteger status_code = 0;
        __block NSError* req_err = nil;

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        NSURLSessionDataTask* task = [session dataTaskWithURL:url
                                            completionHandler:^(NSData* data, NSURLResponse* resp, NSError* err) {
            fetched = data;
            req_err = err;
            if ([resp isKindOfClass:[NSHTTPURLResponse class]]) {
                NSHTTPURLResponse* hresp = (NSHTTPURLResponse*)resp;
                status_code = hresp.statusCode;
                content_type = hresp.MIMEType;
            }
            dispatch_semaphore_signal(sem);
        }];
        [task resume];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        [session finishTasksAndInvalidate];

        if (req_err || !fetched || fetched.length == 0 || (status_code != 0 && (status_code < 200 || status_code >= 300))) {
            fprintf(stderr, "[media] HTTP fetch failed (%ld) for '%s': %s\n",
                    (long)status_code, src, req_err ? req_err.localizedDescription.UTF8String : "empty/non-2xx");
            return -7;
        }
        out->data = fetched;
        if (need_file) {
            NSString* ext = url.pathExtension;
            if (!ext || ext.length == 0 || ext.length > 8) {
                ext = ext_from_mime(content_type);
            }
            NSString* tmp = nil;
            if (!write_temp_file(fetched, ext, &tmp)) return -8;
            out->file_path = tmp;
            out->is_temp_file = YES;
        }
        return 0;
    }

    // 3. file://...
    if (strncasecmp(src, "file://", 7) == 0) {
        NSURL* url = [NSURL URLWithString:str];
        if (!url || !url.path) return -9;
        out->file_path = url.path;
        return 0;
    }

    // 4. Local file path
    out->file_path = str;
    return 0;
}

// -----------------------------------------------------------------------------
// Subprocess helper (fork + execv, zero shell injection, safe with spaces)
// -----------------------------------------------------------------------------

static int run_subprocess_capture(const char* exe, char* const argv[], uint8_t** out_buf, size_t* out_len) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -2;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        // Redirect stderr to /dev/null to keep console clean on fallback probes
        FILE* devnull = fopen("/dev/null", "w");
        if (devnull) {
            dup2(fileno(devnull), STDERR_FILENO);
            fclose(devnull);
        }
        execv(exe, argv);
        _exit(127);
    }

    close(pipefd[1]);
    size_t cap = 1024 * 1024;
    size_t len = 0;
    uint8_t* buf = (uint8_t*)malloc(cap);
    if (!buf) {
        close(pipefd[0]);
        waitpid(pid, NULL, 0);
        return -3;
    }

    for (;;) {
        if (len + 65536 > cap) {
            size_t new_cap = cap * 2;
            uint8_t* nb = (uint8_t*)realloc(buf, new_cap);
            if (!nb) {
                free(buf);
                close(pipefd[0]);
                waitpid(pid, NULL, 0);
                return -4;
            }
            buf = nb;
            cap = new_cap;
        }
        ssize_t n = read(pipefd[0], buf + len, cap - len);
        if (n > 0) {
            len += (size_t)n;
        } else if (n == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            free(buf);
            close(pipefd[0]);
            waitpid(pid, NULL, 0);
            return -5;
        }
    }
    close(pipefd[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        free(buf);
        return -6;
    }

    *out_buf = buf;
    *out_len = len;
    return 0;
}

// -----------------------------------------------------------------------------
// 1. Image decoding (CGImageSource + CGBitmapContext -> RGB888)
// -----------------------------------------------------------------------------

int media_decode_image_rgb(
    const char* src,
    uint8_t** out_rgb_u8,
    int32_t* out_w,
    int32_t* out_h
) {
    if (!src || !out_rgb_u8 || !out_w || !out_h) return -1;
    *out_rgb_u8 = NULL;
    *out_w = 0;
    *out_h = 0;

    @autoreleasepool {
        ResolvedSource rs;
        int rc = resolve_source(src, NO, &rs);
        if (rc != 0) return rc;

        CGImageSourceRef imgSrc = NULL;
        if (rs.data) {
            imgSrc = CGImageSourceCreateWithData((__bridge CFDataRef)rs.data, NULL);
        } else if (rs.file_path) {
            NSURL* fileURL = [NSURL fileURLWithPath:rs.file_path];
            imgSrc = CGImageSourceCreateWithURL((__bridge CFURLRef)fileURL, NULL);
        }
        cleanup_source(&rs);

        if (!imgSrc) {
            fprintf(stderr, "[media] CGImageSourceCreate failed for '%s'\n", src);
            return -10;
        }

        CGImageRef cgImg = CGImageSourceCreateImageAtIndex(imgSrc, 0, NULL);
        CFRelease(imgSrc);
        if (!cgImg) {
            fprintf(stderr, "[media] CGImageSourceCreateImageAtIndex failed\n");
            return -11;
        }

        size_t w = CGImageGetWidth(cgImg);
        size_t h = CGImageGetHeight(cgImg);
        if (w == 0 || h == 0 || w > 65536 || h > 65536) {
            CGImageRelease(cgImg);
            return -12;
        }

        size_t rgba_row = w * 4;
        uint8_t* rgba = (uint8_t*)calloc(h, rgba_row);
        if (!rgba) {
            CGImageRelease(cgImg);
            return -13;
        }

        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(
            rgba, w, h, 8, rgba_row, cs,
            (CGBitmapInfo)(kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big)
        );
        CGColorSpaceRelease(cs);
        if (!ctx) {
            free(rgba);
            CGImageRelease(cgImg);
            return -14;
        }

        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), cgImg);
        CGContextRelease(ctx);
        CGImageRelease(cgImg);

        uint8_t* rgb = (uint8_t*)malloc(w * h * 3);
        if (!rgb) {
            free(rgba);
            return -15;
        }

        vImage_Buffer srcBuf = { .data = rgba, .height = h, .width = w, .rowBytes = rgba_row };
        vImage_Buffer dstBuf = { .data = rgb,  .height = h, .width = w, .rowBytes = w * 3 };
        vImage_Error err = vImageConvert_RGBA8888toRGB888(&srcBuf, &dstBuf, kvImageNoFlags);
        free(rgba);
        if (err != kvImageNoError) {
            free(rgb);
            return -16;
        }

        *out_rgb_u8 = rgb;
        *out_w = (int32_t)w;
        *out_h = (int32_t)h;
        return 0;
    }
}

// -----------------------------------------------------------------------------
// 2. High-quality Lanczos resize (Accelerate/vImage)
// -----------------------------------------------------------------------------

int media_resize_lanczos_rgb(
    const uint8_t* src_rgb,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    uint8_t* dst_rgb
) {
    if (!src_rgb || !dst_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return -1;
    }
    if (src_w == dst_w && src_h == dst_h) {
        memcpy(dst_rgb, src_rgb, (size_t)src_w * (size_t)src_h * 3);
        return 0;
    }

    size_t sw = (size_t)src_w;
    size_t sh = (size_t)src_h;
    size_t dw = (size_t)dst_w;
    size_t dh = (size_t)dst_h;

    uint8_t* src_argb = (uint8_t*)malloc(sw * sh * 4);
    uint8_t* dst_argb = (uint8_t*)malloc(dw * dh * 4);
    if (!src_argb || !dst_argb) {
        free(src_argb);
        free(dst_argb);
        return -2;
    }

    vImage_Buffer v_src_rgb  = { .data = (void*)src_rgb, .height = sh, .width = sw, .rowBytes = sw * 3 };
    vImage_Buffer v_src_argb = { .data = src_argb,       .height = sh, .width = sw, .rowBytes = sw * 4 };
    vImage_Buffer v_dst_argb = { .data = dst_argb,       .height = dh, .width = dw, .rowBytes = dw * 4 };
    vImage_Buffer v_dst_rgb  = { .data = dst_rgb,        .height = dh, .width = dw, .rowBytes = dw * 3 };

    vImage_Error err = vImageConvert_RGB888toARGB8888(&v_src_rgb, NULL, 255, &v_src_argb, false, kvImageNoFlags);
    if (err == kvImageNoError) {
        err = vImageScale_ARGB8888(&v_src_argb, &v_dst_argb, NULL, kvImageHighQualityResampling);
    }
    if (err == kvImageNoError) {
        err = vImageConvert_ARGB8888toRGB888(&v_dst_argb, &v_dst_rgb, kvImageNoFlags);
    }

    free(src_argb);
    free(dst_argb);
    return (err == kvImageNoError) ? 0 : -3;
}

// -----------------------------------------------------------------------------
// 3. Video frame decoding (MuseSparkVideoProcessor.sample_frames exact parity)
// -----------------------------------------------------------------------------

static int64_t compute_video_sample_indices(
    int64_t total,
    double source_fps,
    double target_fps,
    int32_t max_frames,
    int64_t** out_indices
) {
    if (total <= 0 || max_frames <= 0 || !isfinite(target_fps) || target_fps <= 0.0 ||
        !isfinite(source_fps) || source_fps <= 0.0) {
        return -1;
    }
    // Exact MuseSparkVideoProcessor.sample_frames formula (video_processing.py:71-76)
    int64_t limit = (int64_t)max_frames;
    int64_t count = (int64_t)((double)total * target_fps / source_fps);
    if (count > limit) count = limit;
    if (count > total) count = total;

    const int64_t temporal_patch_size = 2;
    int64_t min_c = temporal_patch_size;
    if (limit < min_c) min_c = limit;
    if (total < min_c) min_c = total;
    int64_t even_c = (count / temporal_patch_size) * temporal_patch_size;
    count = (even_c >= min_c) ? even_c : min_c;
    if (count <= 0) count = 1;

    int64_t* idx = (int64_t*)malloc((size_t)count * sizeof(int64_t));
    if (!idx) return -2;

    if (count == 1) {
        idx[0] = 0;
    } else {
        for (int64_t k = 0; k < count; k++) {
            if (k == count - 1) {
                idx[k] = total - 1;
            } else {
                // Matches np.linspace(0, total - 1, count).astype(np.int64)
                double val = ((double)(total - 1) * (double)k) / (double)(count - 1);
                idx[k] = (int64_t)val;
            }
        }
    }
    *out_indices = idx;
    return count;
}

// Determine vImage rotation constant (0, 90, 180, 270 CW) from AVAssetTrack.preferredTransform
static uint8_t preferred_transform_vimage_rot(CGAffineTransform t) {
    double angle = atan2((double)t.b, (double)t.a); // radians
    double deg = angle * (180.0 / M_PI);
    while (deg < 0.0) deg += 360.0;
    if (deg > 45.0 && deg <= 135.0) return kRotate90DegreesClockwise;
    if (deg > 135.0 && deg <= 225.0) return kRotate180DegreesClockwise;
    if (deg > 225.0 && deg <= 315.0) return kRotate270DegreesClockwise;
    return kRotate0DegreesClockwise;
}

static int convert_bgra_pixelbuffer_to_rgb(
    CVPixelBufferRef pb,
    uint8_t vimage_rot,
    uint8_t* dst_rgb,
    int32_t expected_w,
    int32_t expected_h
) {
    CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    void* base = CVPixelBufferGetBaseAddress(pb);
    size_t bw = CVPixelBufferGetWidth(pb);
    size_t bh = CVPixelBufferGetHeight(pb);
    size_t rowBytes = CVPixelBufferGetBytesPerRow(pb);

    int ret = 0;
    if (!base || bw == 0 || bh == 0) {
        ret = -1;
    } else if (vimage_rot == kRotate0DegreesClockwise) {
        if ((int32_t)bw != expected_w || (int32_t)bh != expected_h) {
            ret = -2;
        } else {
            vImage_Buffer srcBuf = { .data = base, .height = bh, .width = bw, .rowBytes = rowBytes };
            vImage_Buffer dstBuf = { .data = dst_rgb, .height = bh, .width = bw, .rowBytes = bw * 3 };
            vImage_Error err = vImageConvert_BGRA8888toRGB888(&srcBuf, &dstBuf, kvImageNoFlags);
            if (err != kvImageNoError) ret = -3;
        }
    } else {
        size_t rw = (vimage_rot == kRotate180DegreesClockwise) ? bw : bh;
        size_t rh = (vimage_rot == kRotate180DegreesClockwise) ? bh : bw;
        if ((int32_t)rw != expected_w || (int32_t)rh != expected_h) {
            ret = -4;
        } else {
            uint8_t* tmp_bgra = (uint8_t*)malloc(rw * rh * 4);
            if (!tmp_bgra) {
                ret = -5;
            } else {
                uint8_t bg[4] = {0, 0, 0, 255};
                vImage_Buffer srcBuf = { .data = base, .height = bh, .width = bw, .rowBytes = rowBytes };
                vImage_Buffer rotBuf = { .data = tmp_bgra, .height = rh, .width = rw, .rowBytes = rw * 4 };
                vImage_Error err = vImageRotate90_ARGB8888(&srcBuf, &rotBuf, vimage_rot, bg, kvImageNoFlags);
                if (err == kvImageNoError) {
                    vImage_Buffer dstBuf = { .data = dst_rgb, .height = rh, .width = rw, .rowBytes = rw * 3 };
                    err = vImageConvert_BGRA8888toRGB888(&rotBuf, &dstBuf, kvImageNoFlags);
                }
                free(tmp_bgra);
                if (err != kvImageNoError) ret = -6;
            }
        }
    }

    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    return ret;
}

static int decode_video_avfoundation(
    NSString* file_path,
    double target_fps,
    int32_t max_frames,
    uint8_t** out_frames_rgb,
    int32_t* out_num_frames,
    int32_t* out_w,
    int32_t* out_h,
    double** out_timestamps_f64
) {
    NSURL* url = [NSURL fileURLWithPath:file_path];
    NSDictionary* opts = @{ AVURLAssetPreferPreciseDurationAndTimingKey: @YES };
    AVURLAsset* asset = [[AVURLAsset alloc] initWithURL:url options:opts];
    if (!asset) return -1;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NSArray<AVAssetTrack*>* tracks = [asset tracksWithMediaType:AVMediaTypeVideo];
#pragma clang diagnostic pop
    if (!tracks || tracks.count == 0) return -2;

    AVAssetTrack* track = tracks[0];
    CGSize nat = track.naturalSize;
    if (nat.width <= 0 || nat.height <= 0) return -3;

    uint8_t rot = preferred_transform_vimage_rot(track.preferredTransform);
    int32_t coded_w = (int32_t)llround(nat.width);
    int32_t coded_h = (int32_t)llround(nat.height);
    int32_t disp_w = (rot == kRotate90DegreesClockwise || rot == kRotate270DegreesClockwise) ? coded_h : coded_w;
    int32_t disp_h = (rot == kRotate90DegreesClockwise || rot == kRotate270DegreesClockwise) ? coded_w : coded_h;

    double source_fps = (double)track.nominalFrameRate;
    if (!isfinite(source_fps) || source_fps <= 0.0) {
        CMTime minDur = track.minFrameDuration;
        if (CMTIME_IS_VALID(minDur) && CMTimeGetSeconds(minDur) > 0.0) {
            source_fps = 1.0 / CMTimeGetSeconds(minDur);
        } else {
            source_fps = 24.0;
        }
    }

    double dur_sec = CMTimeGetSeconds(track.timeRange.duration);
    if (!isfinite(dur_sec) || dur_sec <= 0.0) {
        dur_sec = CMTimeGetSeconds(asset.duration);
    }
    if (!isfinite(dur_sec) || dur_sec <= 0.0) return -4;

    int64_t total_frames = llround(dur_sec * source_fps);
    if (total_frames <= 0) total_frames = 1;

    int64_t* indices = NULL;
    int64_t count = compute_video_sample_indices(total_frames, source_fps, target_fps, max_frames, &indices);
    if (count <= 0) return -5;

    size_t frame_bytes = (size_t)disp_w * (size_t)disp_h * 3;
    uint8_t* frames_buf = (uint8_t*)malloc((size_t)count * frame_bytes);
    double* ts_buf = (double*)malloc((size_t)count * sizeof(double));
    if (!frames_buf || !ts_buf) {
        free(indices);
        free(frames_buf);
        free(ts_buf);
        return -6;
    }

    for (int64_t k = 0; k < count; k++) {
        ts_buf[k] = (double)indices[k] / source_fps;
    }

    // Fast path for normal-length videos (<= 3600 frames = ~2 min @ 30fps):
    // sequential hardware decode via AVAssetReader gives 100% frame-exact indexing.
    if (total_frames <= 3600) {
        NSError* err = nil;
        AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&err];
        if (!reader) {
            free(indices);
            free(frames_buf);
            free(ts_buf);
            return -7;
        }

        NSDictionary* outSettings = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)
        };
        AVAssetReaderTrackOutput* output =
            [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:outSettings];
        output.alwaysCopiesSampleData = NO;
        if (![reader canAddOutput:output]) {
            free(indices);
            free(frames_buf);
            free(ts_buf);
            return -8;
        }
        [reader addOutput:output];
        if (![reader startReading]) {
            free(indices);
            free(frames_buf);
            free(ts_buf);
            return -9;
        }

        uint8_t* last_frame = (uint8_t*)malloc(frame_bytes);
        BOOL have_last = NO;
        int64_t frame_idx = 0;
        int64_t out_slot = 0;
        int conv_err = 0;

        while (out_slot < count) {
            CMSampleBufferRef sb = [output copyNextSampleBuffer];
            if (!sb) break;

            CVPixelBufferRef pb = CMSampleBufferGetImageBuffer(sb);
            if (pb) {
                BOOL needed = (frame_idx == indices[out_slot]);
                if (needed) {
                    conv_err = convert_bgra_pixelbuffer_to_rgb(
                        pb, rot, frames_buf + (size_t)out_slot * frame_bytes, disp_w, disp_h
                    );
                    if (conv_err != 0) {
                        CFRelease(sb);
                        break;
                    }
                    if (last_frame) {
                        memcpy(last_frame, frames_buf + (size_t)out_slot * frame_bytes, frame_bytes);
                        have_last = YES;
                    }
                    out_slot++;
                    // Handle duplicate target indices (e.g., if total < count)
                    while (out_slot < count && indices[out_slot] == frame_idx) {
                        memcpy(frames_buf + (size_t)out_slot * frame_bytes,
                               frames_buf + (size_t)(out_slot - 1) * frame_bytes, frame_bytes);
                        out_slot++;
                    }
                } else if (last_frame && frame_idx >= total_frames - 4) {
                    // Cache trailing frame in case actual decoded count is 1-2 frames below duration*fps
                    if (convert_bgra_pixelbuffer_to_rgb(pb, rot, last_frame, disp_w, disp_h) == 0) {
                        have_last = YES;
                    }
                }
                frame_idx++;
            }
            CFRelease(sb);
        }

        [reader cancelReading];

        if (conv_err != 0 || (out_slot == 0 && !have_last)) {
            free(last_frame);
            free(indices);
            free(frames_buf);
            free(ts_buf);
            return -10;
        }

        // Fill any remaining trailing slot if container duration rounded up by 1 frame
        while (out_slot < count) {
            if (have_last && last_frame) {
                memcpy(frames_buf + (size_t)out_slot * frame_bytes, last_frame, frame_bytes);
            } else if (out_slot > 0) {
                memcpy(frames_buf + (size_t)out_slot * frame_bytes,
                       frames_buf + (size_t)(out_slot - 1) * frame_bytes, frame_bytes);
            }
            out_slot++;
        }
        free(last_frame);
    } else {
        // Long video (> 3600 frames): random-access hardware seek via AVAssetImageGenerator
        AVAssetImageGenerator* gen = [[AVAssetImageGenerator alloc] initWithAsset:asset];
        gen.appliesPreferredTrackTransform = YES;
        gen.requestedTimeToleranceBefore = kCMTimeZero;
        gen.requestedTimeToleranceAfter = kCMTimeZero;

        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        uint8_t* rgba = (uint8_t*)malloc((size_t)disp_w * (size_t)disp_h * 4);
        if (!rgba) {
            CGColorSpaceRelease(cs);
            free(indices);
            free(frames_buf);
            free(ts_buf);
            return -11;
        }

        int fail = 0;
        for (int64_t k = 0; k < count; k++) {
            CMTime reqTime = CMTimeMakeWithSeconds(ts_buf[k], 60000);
            NSError* err = nil;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            CGImageRef cgImg = [gen copyCGImageAtTime:reqTime actualTime:NULL error:&err];
#pragma clang diagnostic pop
            if (!cgImg) {
                if (k > 0) {
                    memcpy(frames_buf + (size_t)k * frame_bytes,
                           frames_buf + (size_t)(k - 1) * frame_bytes, frame_bytes);
                    continue;
                }
                fail = -12;
                break;
            }
            CGContextRef ctx = CGBitmapContextCreate(
                rgba, (size_t)disp_w, (size_t)disp_h, 8, (size_t)disp_w * 4, cs,
                (CGBitmapInfo)(kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big)
            );
            if (!ctx) {
                CGImageRelease(cgImg);
                fail = -13;
                break;
            }
            CGContextSetBlendMode(ctx, kCGBlendModeCopy);
            CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)disp_w, (CGFloat)disp_h), cgImg);
            CGContextRelease(ctx);
            CGImageRelease(cgImg);

            vImage_Buffer sb = { .data = rgba, .height = (size_t)disp_h, .width = (size_t)disp_w, .rowBytes = (size_t)disp_w * 4 };
            vImage_Buffer db = { .data = frames_buf + (size_t)k * frame_bytes, .height = (size_t)disp_h, .width = (size_t)disp_w, .rowBytes = (size_t)disp_w * 3 };
            if (vImageConvert_RGBA8888toRGB888(&sb, &db, kvImageNoFlags) != kvImageNoError) {
                fail = -14;
                break;
            }
        }
        free(rgba);
        CGColorSpaceRelease(cs);
        if (fail != 0) {
            free(indices);
            free(frames_buf);
            free(ts_buf);
            return fail;
        }
    }

    free(indices);
    *out_frames_rgb = frames_buf;
    *out_num_frames = (int32_t)count;
    *out_w = disp_w;
    *out_h = disp_h;
    *out_timestamps_f64 = ts_buf;
    return 0;
}

static double parse_fps_fraction(const char* s) {
    if (!s || s[0] == '\0') return 0.0;
    double num = 0.0, den = 1.0;
    if (sscanf(s, "%lf/%lf", &num, &den) == 2) {
        return (den > 0.0) ? (num / den) : 0.0;
    }
    return strtod(s, NULL);
}

static int decode_video_ffmpeg_fallback(
    const char* file_path,
    double target_fps,
    int32_t max_frames,
    uint8_t** out_frames_rgb,
    int32_t* out_num_frames,
    int32_t* out_w,
    int32_t* out_h,
    double** out_timestamps_f64
) {
    // Probe video stream metadata via ffprobe
    char* probe_argv[] = {
        (char*)kFfprobePath,
        (char*)"-v", (char*)"error",
        (char*)"-select_streams", (char*)"v:0",
        (char*)"-show_entries", (char*)"stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,duration:format=duration",
        (char*)"-of", (char*)"default=noprint_wrappers=1",
        (char*)file_path,
        NULL
    };
    uint8_t* probe_raw = NULL;
    size_t probe_len = 0;
    if (run_subprocess_capture(kFfprobePath, probe_argv, &probe_raw, &probe_len) != 0) {
        return -20;
    }

    char* probe_str = (char*)malloc(probe_len + 1);
    if (!probe_str) { free(probe_raw); return -21; }
    memcpy(probe_str, probe_raw, probe_len);
    probe_str[probe_len] = '\0';
    free(probe_raw);

    int32_t w = 0, h = 0;
    int64_t nb_frames = 0;
    double avg_fps = 0.0, r_fps = 0.0, dur = 0.0;

    char* saveptr = NULL;
    for (char* line = strtok_r(probe_str, "\r\n", &saveptr);
         line != NULL;
         line = strtok_r(NULL, "\r\n", &saveptr)) {
        if (strncmp(line, "width=", 6) == 0) w = atoi(line + 6);
        else if (strncmp(line, "height=", 7) == 0) h = atoi(line + 7);
        else if (strncmp(line, "nb_frames=", 10) == 0 && strcmp(line + 10, "N/A") != 0) nb_frames = strtoll(line + 10, NULL, 10);
        else if (strncmp(line, "avg_frame_rate=", 15) == 0) avg_fps = parse_fps_fraction(line + 15);
        else if (strncmp(line, "r_frame_rate=", 13) == 0) r_fps = parse_fps_fraction(line + 13);
        else if (strncmp(line, "duration=", 9) == 0 && strcmp(line + 9, "N/A") != 0) {
            double d = strtod(line + 9, NULL);
            if (d > 0.0 && dur <= 0.0) dur = d;
        }
    }
    free(probe_str);

    if (w <= 0 || h <= 0) return -22;
    double source_fps = (avg_fps > 0.0 && isfinite(avg_fps)) ? avg_fps :
                        ((r_fps > 0.0 && isfinite(r_fps)) ? r_fps : 24.0);
    int64_t total_frames = (nb_frames > 0) ? nb_frames : (dur > 0.0 ? llround(dur * source_fps) : 0);
    if (total_frames <= 0) total_frames = 1;

    int64_t* indices = NULL;
    int64_t count = compute_video_sample_indices(total_frames, source_fps, target_fps, max_frames, &indices);
    if (count <= 0) return -23;

    size_t frame_bytes = (size_t)w * (size_t)h * 3;
    uint8_t* frames_buf = (uint8_t*)malloc((size_t)count * frame_bytes);
    double* ts_buf = (double*)malloc((size_t)count * sizeof(double));
    uint8_t* tmp_frame = (uint8_t*)malloc(frame_bytes);
    if (!frames_buf || !ts_buf || !tmp_frame) {
        free(indices); free(frames_buf); free(ts_buf); free(tmp_frame);
        return -24;
    }
    for (int64_t k = 0; k < count; k++) {
        ts_buf[k] = (double)indices[k] / source_fps;
    }

    // Stream RGB24 frames from ffmpeg and select exact frame indices
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        free(indices); free(frames_buf); free(ts_buf); free(tmp_frame);
        return -25;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        free(indices); free(frames_buf); free(ts_buf); free(tmp_frame);
        return -26;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        FILE* devnull = fopen("/dev/null", "w");
        if (devnull) { dup2(fileno(devnull), STDERR_FILENO); fclose(devnull); }
        char* ff_argv[] = {
            (char*)kFfmpegPath,
            (char*)"-nostdin",
            (char*)"-v", (char*)"error",
            (char*)"-i", (char*)file_path,
            (char*)"-f", (char*)"rawvideo",
            (char*)"-pix_fmt", (char*)"rgb24",
            (char*)"pipe:1",
            NULL
        };
        execv(kFfmpegPath, ff_argv);
        _exit(127);
    }
    close(pipefd[1]);

    int64_t frame_idx = 0;
    int64_t out_slot = 0;
    BOOL have_last = NO;
    while (out_slot < count) {
        size_t got = 0;
        while (got < frame_bytes) {
            ssize_t n = read(pipefd[0], tmp_frame + got, frame_bytes - got);
            if (n > 0) got += (size_t)n;
            else if (n == 0) break;
            else if (errno == EINTR) continue;
            else { got = 0; break; }
        }
        if (got < frame_bytes) break;
        have_last = YES;

        while (out_slot < count && indices[out_slot] == frame_idx) {
            memcpy(frames_buf + (size_t)out_slot * frame_bytes, tmp_frame, frame_bytes);
            out_slot++;
        }
        frame_idx++;
    }
    close(pipefd[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    if (out_slot == 0 && !have_last) {
        free(indices); free(frames_buf); free(ts_buf); free(tmp_frame);
        return -27;
    }
    while (out_slot < count) {
        memcpy(frames_buf + (size_t)out_slot * frame_bytes, tmp_frame, frame_bytes);
        out_slot++;
    }

    free(tmp_frame);
    free(indices);
    *out_frames_rgb = frames_buf;
    *out_num_frames = (int32_t)count;
    *out_w = w;
    *out_h = h;
    *out_timestamps_f64 = ts_buf;
    return 0;
}

int media_decode_video_frames(
    const char* src,
    double target_fps,
    int32_t max_frames,
    uint8_t** out_frames_rgb,
    int32_t* out_num_frames,
    int32_t* out_w,
    int32_t* out_h,
    double** out_timestamps_f64
) {
    if (!src || !out_frames_rgb || !out_num_frames || !out_w || !out_h || !out_timestamps_f64) {
        return -1;
    }
    *out_frames_rgb = NULL;
    *out_num_frames = 0;
    *out_w = 0;
    *out_h = 0;
    *out_timestamps_f64 = NULL;

    if (!isfinite(target_fps) || target_fps <= 0.0) target_fps = 2.0;
    if (max_frames <= 0) max_frames = 600;

    @autoreleasepool {
        ResolvedSource rs;
        int rc = resolve_source(src, YES, &rs);
        if (rc != 0) return rc;

        rc = decode_video_avfoundation(
            rs.file_path, target_fps, max_frames,
            out_frames_rgb, out_num_frames, out_w, out_h, out_timestamps_f64
        );
        if (rc != 0) {
            rc = decode_video_ffmpeg_fallback(
                rs.file_path.UTF8String, target_fps, max_frames,
                out_frames_rgb, out_num_frames, out_w, out_h, out_timestamps_f64
            );
        }
        cleanup_source(&rs);
        return rc;
    }
}

// -----------------------------------------------------------------------------
// 4. Audio decoding -> 24,000 Hz mono Float32 PCM (AudioToolbox + ffmpeg fallback)
// -----------------------------------------------------------------------------

static int decode_audio_audiotoolbox(
    NSString* file_path,
    float** out_pcm_f32,
    size_t* out_num_samples
) {
    NSURL* url = [NSURL fileURLWithPath:file_path];
    ExtAudioFileRef af = NULL;
    OSStatus st = ExtAudioFileOpenURL((__bridge CFURLRef)url, &af);
    if (st != noErr || !af) return -1;

    AudioStreamBasicDescription fileFmt;
    memset(&fileFmt, 0, sizeof(fileFmt));
    UInt32 propSize = sizeof(fileFmt);
    st = ExtAudioFileGetProperty(af, kExtAudioFileProperty_FileDataFormat, &propSize, &fileFmt);
    if (st != noErr || fileFmt.mChannelsPerFrame == 0) {
        ExtAudioFileDispose(af);
        return -2;
    }

    UInt32 ch = fileFmt.mChannelsPerFrame;
    AudioStreamBasicDescription clientFmt;
    memset(&clientFmt, 0, sizeof(clientFmt));
    clientFmt.mSampleRate = 24000.0;
    clientFmt.mFormatID = kAudioFormatLinearPCM;
    clientFmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    clientFmt.mBitsPerChannel = 32;
    clientFmt.mChannelsPerFrame = ch;
    clientFmt.mFramesPerPacket = 1;
    clientFmt.mBytesPerFrame = 4 * ch;
    clientFmt.mBytesPerPacket = 4 * ch;

    st = ExtAudioFileSetProperty(af, kExtAudioFileProperty_ClientDataFormat, sizeof(clientFmt), &clientFmt);
    if (st != noErr) {
        ExtAudioFileDispose(af);
        return -3;
    }

    // Request highest-quality sample rate conversion when resampling
    AudioConverterRef conv = NULL;
    UInt32 convSize = sizeof(conv);
    if (ExtAudioFileGetProperty(af, kExtAudioFileProperty_AudioConverter, &convSize, &conv) == noErr && conv) {
        UInt32 quality = kAudioConverterQuality_Max;
        AudioConverterSetProperty(conv, kAudioConverterSampleRateConverterQuality, sizeof(quality), &quality);
    }

    const UInt32 chunkFrames = 16384;
    float* scratch = (float*)malloc((size_t)chunkFrames * (size_t)ch * sizeof(float));
    if (!scratch) {
        ExtAudioFileDispose(af);
        return -4;
    }

    size_t cap = 24000 * 30; // initial 30s capacity
    size_t total = 0;
    float* pcm = (float*)malloc(cap * sizeof(float));
    if (!pcm) {
        free(scratch);
        ExtAudioFileDispose(af);
        return -5;
    }

    const float inv_ch = 1.0f / (float)ch;
    for (;;) {
        AudioBufferList abl;
        abl.mNumberBuffers = 1;
        abl.mBuffers[0].mNumberChannels = ch;
        abl.mBuffers[0].mDataByteSize = chunkFrames * clientFmt.mBytesPerFrame;
        abl.mBuffers[0].mData = scratch;

        UInt32 framesRead = chunkFrames;
        st = ExtAudioFileRead(af, &framesRead, &abl);
        if (st != noErr) {
            free(pcm);
            free(scratch);
            ExtAudioFileDispose(af);
            return -6;
        }
        if (framesRead == 0) break;

        if (total + framesRead > cap) {
            size_t new_cap = cap * 2;
            while (new_cap < total + framesRead) new_cap *= 2;
            float* np = (float*)realloc(pcm, new_cap * sizeof(float));
            if (!np) {
                free(pcm);
                free(scratch);
                ExtAudioFileDispose(af);
                return -7;
            }
            pcm = np;
            cap = new_cap;
        }

        if (ch == 1) {
            memcpy(pcm + total, scratch, (size_t)framesRead * sizeof(float));
        } else if (ch == 2) {
            for (UInt32 i = 0; i < framesRead; i++) {
                pcm[total + i] = 0.5f * (scratch[2 * i] + scratch[2 * i + 1]);
            }
        } else {
            for (UInt32 i = 0; i < framesRead; i++) {
                float acc = 0.0f;
                const float* row = scratch + (size_t)i * (size_t)ch;
                for (UInt32 c = 0; c < ch; c++) acc += row[c];
                pcm[total + i] = acc * inv_ch;
            }
        }
        total += framesRead;
    }

    free(scratch);
    ExtAudioFileDispose(af);

    if (total == 0) {
        free(pcm);
        return -8;
    }
    *out_pcm_f32 = pcm;
    *out_num_samples = total;
    return 0;
}

static int decode_audio_ffmpeg_fallback(
    const char* file_path,
    float** out_pcm_f32,
    size_t* out_num_samples
) {
    char* argv[] = {
        (char*)kFfmpegPath,
        (char*)"-nostdin",
        (char*)"-v", (char*)"error",
        (char*)"-i", (char*)file_path,
        (char*)"-f", (char*)"f32le",
        (char*)"-ac", (char*)"1",
        (char*)"-ar", (char*)"24000",
        (char*)"pipe:1",
        NULL
    };
    uint8_t* raw = NULL;
    size_t raw_len = 0;
    int rc = run_subprocess_capture(kFfmpegPath, argv, &raw, &raw_len);
    if (rc != 0 || raw_len < sizeof(float)) {
        free(raw);
        return -20;
    }
    *out_pcm_f32 = (float*)raw;
    *out_num_samples = raw_len / sizeof(float);
    return 0;
}

int media_decode_audio_24k_mono(
    const char* src,
    float** out_pcm_f32,
    size_t* out_num_samples
) {
    if (!src || !out_pcm_f32 || !out_num_samples) return -1;
    *out_pcm_f32 = NULL;
    *out_num_samples = 0;

    @autoreleasepool {
        ResolvedSource rs;
        int rc = resolve_source(src, YES, &rs);
        if (rc != 0) return rc;

        rc = decode_audio_audiotoolbox(rs.file_path, out_pcm_f32, out_num_samples);
        if (rc != 0) {
            rc = decode_audio_ffmpeg_fallback(rs.file_path.UTF8String, out_pcm_f32, out_num_samples);
        }
        cleanup_source(&rs);
        return rc;
    }
}

void media_free(void* ptr) {
    free(ptr);
}
