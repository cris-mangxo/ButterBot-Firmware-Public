/* Inspect the bridge's private frame buffers to compare the two paths exactly. */
#include "cepstra_bridge.c"
#include <assert.h>
#include <stdio.h>

enum { MaxSamples = 64000, TailSamples = 640 };

static void compare(ps_decoder_t* decoder, int16_t* pcm, size_t samples)
{
    struct bb_ps_cepstra* raw = bb_ps_capture_cepstra(decoder, pcm, samples);
    memset(pcm + samples, 0, TailSamples * sizeof(*pcm));
    struct bb_ps_cepstra* padded = bb_ps_capture_cepstra(decoder, pcm, samples + TailSamples);
    struct bb_ps_cepstra* shared = bb_ps_capture_cepstra_shared(decoder, pcm, samples + TailSamples, samples);
    assert(raw && padded && shared);
    assert(raw->width == shared->width && padded->width == shared->width);
    assert(raw->frames == shared->raw_prefix_frames + 1 && padded->frames == shared->frames);
    const size_t width = (size_t)shared->width;
    const size_t prefix = (size_t)shared->raw_prefix_frames * width;
    assert(memcmp(raw->original, shared->original, prefix * sizeof(float32)) == 0);
    assert(memcmp(raw->original + prefix, shared->raw_tail, width * sizeof(float32)) == 0);
    assert(memcmp(padded->original, shared->original, (size_t)padded->frames * width * sizeof(float32)) == 0);
    bb_ps_free_cepstra(raw);
    bb_ps_free_cepstra(padded);
    bb_ps_free_cepstra(shared);
}

int main(int argc, char** argv)
{
    if (argc != 3)
        return 2;
    ps_config_t* cfg = ps_config_init(NULL);
    ps_config_set_str(cfg, "hmm", argv[1]);
    ps_config_set_str(cfg, "dict", argv[2]);
    ps_config_set_str(cfg, "lm", NULL);
    ps_config_set_str(cfg, "loglevel", "ERROR");
    ps_config_set_bool(cfg, "mmap", 0);
    ps_config_set_float(cfg, "samprate", 16000);
    ps_decoder_t* decoder = ps_init(cfg);
    ps_config_free(cfg);
    assert(decoder);

    static int16_t pcm[MaxSamples + TailSamples + 1];
    const size_t got = fread(pcm, sizeof(*pcm), MaxSamples + 1, stdin);
    assert(!ferror(stdin) && got <= MaxSamples);
    if (got != 0) {
        compare(decoder, pcm, got);
    } else {
        int shift, frame_size;
        fe_get_input_size(decoder->acmod->fe, &shift, &frame_size);
        const size_t lengths[] = {(size_t)frame_size, (size_t)frame_size + 1,
                                  (size_t)(frame_size + shift - 1), (size_t)(frame_size + shift),
                                  16000, 32113, MaxSamples};
        for (size_t view = 0; view < sizeof(lengths) / sizeof(lengths[0]); ++view) {
            uint32_t state = 19;
            for (size_t i = 0; i < lengths[view]; ++i) {
                state = state * UINT32_C(1664525) + UINT32_C(1013904223);
                pcm[i] = (int16_t)((int32_t)(state >> 16) - 32768);
            }
            compare(decoder, pcm, lengths[view]);
        }
    }
    ps_free(decoder);
    return 0;
}
