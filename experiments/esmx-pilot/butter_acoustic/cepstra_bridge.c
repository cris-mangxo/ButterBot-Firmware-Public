#include "cepstra_bridge.h"

#include "pocketsphinx_internal.h"
#ifdef BB_ESMX_BUTTER_SHARED_FRONTEND
#include "fe/fe_internal.h"
#endif
#include <stdlib.h>
#include <string.h>

#ifdef FIXED_POINT
#error "The cepstra experiment requires the pinned floating-point PocketSphinx build."
#endif

enum { MaxFrames = 512, MaxWidth = 32 };

struct bb_ps_cepstra {
    float32* original;
    float32* work;
    float32** rows;
    int width;
    int frames;
#ifdef BB_ESMX_BUTTER_SHARED_FRONTEND
    int raw_prefix_frames;
    float32 raw_tail[MaxWidth];
#endif
};

static void* alloc(size_t bytes) {
#ifdef ESP_PLATFORM
    extern void* bb_clock_malloc(size_t bytes);
    return bb_clock_malloc(bytes);
#else
    return malloc(bytes);
#endif
}

void bb_ps_free_cepstra(struct bb_ps_cepstra* cepstra) {
    if (cepstra == NULL)
        return;
    free(cepstra->rows);
    free(cepstra->work);
    free(cepstra->original);
    free(cepstra);
}

struct bb_ps_cepstra* bb_ps_capture_cepstra(ps_decoder_t* decoder, const int16_t* pcm, size_t samples) {
    int frames = 0, tail = 0;
    if (decoder == NULL || pcm == NULL || samples == 0 ||
        (decoder->acmod->state != ACMOD_IDLE && decoder->acmod->state != ACMOD_ENDED))
        return NULL;
    ps_config_t* config = decoder->acmod->config;
    // Such models change the front end's state between decodes or need a raw PCM log.
    if (ps_config_bool(config, "dither") || ps_config_bool(config, "remove_noise") ||
        ps_config_str(config, "rawlogdir"))
        return NULL;

    fe_t* fe = decoder->acmod->fe;
    const int width = fe_get_output_size(fe);
    if (fe_start_utt(fe) < 0 || width < 1 || width > MaxWidth ||
        fe_process_frames(fe, NULL, &samples, NULL, &frames) < 0 || frames < 1 || frames >= MaxFrames)
        return NULL;

    const size_t buffer_bytes = (size_t)(frames + 1) * (size_t)width * sizeof(float32);
    struct bb_ps_cepstra* cepstra = alloc(sizeof(*cepstra));
    if (cepstra == NULL)
        return NULL;
    *cepstra = (struct bb_ps_cepstra){.width = width, .original = alloc(buffer_bytes),
        .work = alloc(buffer_bytes), .rows = alloc((size_t)(frames + 1) * sizeof(float32*))};
    if (cepstra->original == NULL || cepstra->work == NULL || cepstra->rows == NULL) {
        bb_ps_free_cepstra(cepstra);
        return NULL;
    }
    for (int frame = 0; frame <= frames; ++frame)
        cepstra->rows[frame] = cepstra->original + (size_t)frame * (size_t)width;
    if (fe_process_frames(fe, &pcm, &samples, cepstra->rows, &frames) < 0 || samples != 0 ||
        fe_end_utt(fe, cepstra->rows[frames], &tail) < 0) {
        bb_ps_free_cepstra(cepstra);
        return NULL;
    }
    cepstra->frames = frames + tail;
    for (int frame = 0; frame < cepstra->frames; ++frame)
        cepstra->rows[frame] = cepstra->work + (size_t)frame * (size_t)width;
    return cepstra;
}

int bb_ps_replay_cepstra(ps_decoder_t* decoder, struct bb_ps_cepstra* cepstra) {
    if (decoder == NULL || cepstra == NULL || cepstra->width != fe_get_output_size(decoder->acmod->fe))
        return -1;
    // Complete-utterance normalization mutates the input rows in place.
    memcpy(cepstra->work, cepstra->original, (size_t)cepstra->frames * (size_t)cepstra->width * sizeof(float32));
    return ps_process_cep(decoder, cepstra->rows, cepstra->frames, 0, 1);
}

#ifdef BB_ESMX_BUTTER_SHARED_FRONTEND
struct bb_ps_cepstra* bb_ps_capture_cepstra_shared(ps_decoder_t* decoder, const int16_t* padded,
                                                   size_t samples, size_t raw_samples) {
    if (decoder == NULL || raw_samples == 0 || raw_samples >= samples)
        return NULL;
    fe_t* fe = decoder->acmod->fe;
    int shift, frame_size;
    fe_get_input_size(fe, &shift, &frame_size);
    if (fe->swap || shift <= 0 || frame_size <= shift)
        return NULL;

    struct bb_ps_cepstra* cepstra = bb_ps_capture_cepstra(decoder, padded, samples);
    if (cepstra == NULL)
        return NULL;

    // Full frames ending inside the raw PCM are identical in both views.
    const size_t full = raw_samples < (size_t)frame_size ? 0 :
        1 + (raw_samples - (size_t)frame_size) / (size_t)shift;
    const size_t start = full * (size_t)shift;
    const size_t tail = raw_samples - start;
    if (full == 0 || full >= (size_t)cepstra->frames || tail == 0 ||
        tail >= (size_t)frame_size || fe_start_utt(fe) < 0) {
        bb_ps_free_cepstra(cepstra);
        return NULL;
    }

    // Match fe_end_utt() on the unpadded view. The preceding sample is
    // the pre-emphasis state that processing the previous frame would leave.
    if (start != 0)
        fe->pre_emphasis_prior = padded[start - 1];
    if (fe_process_frame(fe, padded + start, (int32)tail, cepstra->raw_tail) != 1) {
        bb_ps_free_cepstra(cepstra);
        return NULL;
    }
    cepstra->raw_prefix_frames = (int)full;
    return cepstra;
}

int bb_ps_replay_raw_cepstra(ps_decoder_t* decoder, struct bb_ps_cepstra* cepstra) {
    if (decoder == NULL || cepstra == NULL || cepstra->width != fe_get_output_size(decoder->acmod->fe))
        return -1;
    const size_t width = (size_t)cepstra->width;
    const size_t prefix = (size_t)cepstra->raw_prefix_frames * width;
    memcpy(cepstra->work, cepstra->original, prefix * sizeof(float32));
    memcpy(cepstra->work + prefix, cepstra->raw_tail, width * sizeof(float32));
    return ps_process_cep(decoder, cepstra->rows, cepstra->raw_prefix_frames + 1, 0, 1);
}
#endif
