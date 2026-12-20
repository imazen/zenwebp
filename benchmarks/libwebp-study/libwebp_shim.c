#include <stdlib.h>
#include <stdint.h>
#include "webp/encode.h"
#include "webp/decode.h"

int libwebp_encoder_version(void) {
    return WebPGetEncoderVersion();
}

int libwebp_decoder_version(void) {
    return WebPGetDecoderVersion();
}

int libwebp_encode_lossy_rgb(
    const uint8_t* rgb,
    int width,
    int height,
    int method,
    float quality,
    uint8_t** out_buf,
    size_t* out_size
) {
    WebPConfig config;
    if (!WebPConfigInit(&config)) return 0;
    config.lossless = 0;
    config.method = method;
    config.quality = quality;
    config.thread_level = 0;

    WebPPicture pic;
    if (!WebPPictureInit(&pic)) return 0;
    pic.width = width;
    pic.height = height;
    pic.use_argb = 0;

    WebPMemoryWriter writer;
    WebPMemoryWriterInit(&writer);
    pic.writer = WebPMemoryWrite;
    pic.custom_ptr = &writer;

    if (!WebPPictureImportRGB(&pic, rgb, width * 3)) {
        WebPPictureFree(&pic);
        WebPMemoryWriterClear(&writer);
        return 0;
    }
    int ok = WebPEncode(&config, &pic);
    WebPPictureFree(&pic);
    if (!ok) {
        WebPMemoryWriterClear(&writer);
        return 0;
    }
    *out_buf = writer.mem;
    *out_size = writer.size;
    return 1;
}

int libwebp_encode_lossless_rgb(
    const uint8_t* rgb,
    int width,
    int height,
    int method,
    float quality,
    uint8_t** out_buf,
    size_t* out_size
) {
    WebPConfig config;
    if (!WebPConfigInit(&config)) return 0;
    config.lossless = 1;
    config.method = method;
    config.quality = quality;
    config.thread_level = 0;

    WebPPicture pic;
    if (!WebPPictureInit(&pic)) return 0;
    pic.width = width;
    pic.height = height;
    pic.use_argb = 1;

    WebPMemoryWriter writer;
    WebPMemoryWriterInit(&writer);
    pic.writer = WebPMemoryWrite;
    pic.custom_ptr = &writer;

    if (!WebPPictureImportRGB(&pic, rgb, width * 3)) {
        WebPPictureFree(&pic);
        WebPMemoryWriterClear(&writer);
        return 0;
    }
    int ok = WebPEncode(&config, &pic);
    WebPPictureFree(&pic);
    if (!ok) {
        WebPMemoryWriterClear(&writer);
        return 0;
    }
    *out_buf = writer.mem;
    *out_size = writer.size;
    return 1;
}

int libwebp_decode_rgb_into(
    const uint8_t* data,
    size_t size,
    uint8_t* out_buf,
    size_t out_size,
    int stride
) {
    return WebPDecodeRGBInto(data, size, out_buf, out_size, stride) != NULL ? 1 : 0;
}

int libwebp_decode_rgba_into(
    const uint8_t* data,
    size_t size,
    uint8_t* out_buf,
    size_t out_size,
    int stride
) {
    return WebPDecodeRGBAInto(data, size, out_buf, out_size, stride) != NULL ? 1 : 0;
}

uint8_t* libwebp_decode_rgb_alloc(const uint8_t* data, size_t size, int* w, int* h) {
    return WebPDecodeRGB(data, size, w, h);
}

uint8_t* libwebp_decode_rgba_alloc(const uint8_t* data, size_t size, int* w, int* h) {
    return WebPDecodeRGBA(data, size, w, h);
}

void libwebp_free_buf(uint8_t* buf) {
    WebPFree(buf);
}
