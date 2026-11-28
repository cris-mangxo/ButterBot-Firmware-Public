#include "Audio/EsMxPilot/ClockModelVfs.h"
#include "Ci32Cases.h"
#include "ClockModelAssets.h"
#ifdef BB_ESMX_CI32_TAIL_BENCH
#include "TailActivity.h"
#include "TailTargetCases.h"
#endif
#ifdef BB_ESMX_CI32_SCORE_BENCH
#include "TailScore.h"
#include "TailScoreCases.h"
#endif

#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mbedtls/sha256.h"
#include <pocketsphinx.h>

#include <array>
#include <bit>
#include <cstdio>
#include <memory>
#include <string_view>

namespace {
using namespace EsMx::Pilot::Ci32Target;
constexpr uint32_t ExternalHeap = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
constexpr uint32_t InternalHeap = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
constexpr char Search[] = "bb-ci32-canonical";
static_assert(EsMx::Pilot::ClockModelAssets::Densities == 32);
static_assert(std::endian::native == std::endian::little);

class Sha256 {
public:
    Sha256() {
        mbedtls_sha256_init(&state);
        status = mbedtls_sha256_starts(&state, 0);
    }
    ~Sha256() { mbedtls_sha256_free(&state); }
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;

    void add(const void* bytes, size_t size) {
        if (status == 0 && size) {
            status = mbedtls_sha256_update(&state, static_cast<const unsigned char*>(bytes), size);
        }
    }

    void addBlock(const void* bytes, uint32_t size) {
        add(&size, sizeof(size));
        add(bytes, size);
    }

    std::array<char, 65> hex() {
        std::array<char, 65> result{};
        std::array<unsigned char, 32> raw{};
        if (status == 0 && mbedtls_sha256_finish(&state, raw.data()) == 0) {
            for (size_t i = 0; i < raw.size(); ++i) {
                std::snprintf(result.data() + i * 2, 3, "%02x", static_cast<unsigned>(raw[i]));
            }
        }
        return result;
    }
private:
    mbedtls_sha256_context state;
    int status;
};

std::array<char, 65> hashText(std::string_view value) {
    Sha256 hash;
    hash.add(value.data(), value.size());
    return hash.hex();
}

bool verifyFile(const char* path, std::string_view expected) {
    using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
    File file{std::fopen(path, "rb"), &std::fclose};
    if (!file) {
        return false;
    }

    Sha256 hash;
    std::array<unsigned char, 384> block;
    while (true) {
        const auto bytes = std::fread(block.data(), 1, block.size(), file.get());
        if (!bytes) {
            break;
        }
        hash.add(block.data(), bytes);
    }
    return !std::ferror(file.get()) && expected == hash.hex().data();
}

bool verifyInputs() {
    for (const auto& file : ModelHashes) {
        if (!verifyFile(file.path, file.sha256)) {
            std::printf("BB_CI32_INPUT_MISMATCH %s\n", file.path);
            return false;
        }
    }
    Sha256 hash;
    for (const auto& item : Cases) {
        const std::string_view name(item.name);
        const std::string_view expected(item.expected);
        hash.addBlock(name.data(), name.size());
        hash.addBlock(item.samples.data(), item.samples.size_bytes());
        hash.addBlock(expected.data(), expected.size());
    }
    const auto grammar = hashText(Grammar);
    const auto cases = hash.hex();
    std::printf("BB_CI32_INPUT_SHA %s %s\n", grammar.data(), cases.data());
    return std::string_view(grammar.data()) == GrammarSha && std::string_view(cases.data()) == CasesSha;
}

void reportHeap(const char* stage) {
    std::printf("BB_CI32_HEAP %s %zu %zu %zu %zu %zu %zu\n", stage,
                heap_caps_get_free_size(InternalHeap), heap_caps_get_largest_free_block(InternalHeap),
                heap_caps_get_minimum_free_size(InternalHeap),
                heap_caps_get_free_size(ExternalHeap), heap_caps_get_largest_free_block(ExternalHeap),
                heap_caps_get_minimum_free_size(ExternalHeap));
}

#ifdef BB_ESMX_CI32_TAIL_BENCH
bool measureTailActivity() {
    bool success = true;
    for (const auto& item : TailCases) {
        const auto start = esp_timer_get_time();
        const auto frames = postQualifierFrames(item.samples, item.qualifierEndFrame);
        const auto elapsed = esp_timer_get_time() - start;
        success &= frames == item.expectedFrames;
        std::printf("BB_TAIL_CASE %s %zu %d %d %lld\n", item.name, item.samples.size(),
                    frames, item.expectedFrames, static_cast<long long>(elapsed));
    }
    return success;
}
#endif
#ifdef BB_ESMX_CI32_SCORE_BENCH
bool measureTailScore() {
    auto total = 0u;
    auto errors = 0u;
    const auto start = esp_timer_get_time();
    for (const auto& sample : TailScoreCases) {
        const auto result = boundTailScore(sample.parameters, sample.features);
        const bool match = result.valid == sample.expected.valid && result.veto == sample.expected.veto &&
                           result.lowerQ32 == sample.expected.lowerQ32;
        errors += !match;
        ++total;
    }
    const auto elapsed = esp_timer_get_time() - start;
    std::printf("BB_SCORE_DONE %u %u %lld\n", total, errors, static_cast<long long>(elapsed));
    return errors == 0;
}
#endif
}

extern "C" void* bb_clock_malloc(size_t bytes) {
    return heap_caps_malloc(bytes, ExternalHeap);
}

extern "C" void* bb_clock_calloc(size_t count, size_t bytes) {
    return heap_caps_calloc(count, bytes, ExternalHeap);
}

extern "C" void* bb_clock_realloc(void* pointer, size_t bytes) {
    return heap_caps_realloc(pointer, bytes, ExternalHeap);
}

extern "C" void app_main() {
    reportHeap("boot");
    const auto beforeMount = esp_timer_get_time();
    const char* path = EsMx::Pilot::mountClockModel();
    std::printf("BB_CI32_MOUNT %lld\n", static_cast<long long>(esp_timer_get_time() - beforeMount));
    const auto beforeVerify = esp_timer_get_time();
    if (!path || !verifyInputs()) {
        std::puts("BB_CI32_FAIL model");
        return;
    }
    std::printf("BB_CI32_VERIFY %lld\n", static_cast<long long>(esp_timer_get_time() - beforeVerify));
    std::puts("BB_CI32_MODEL_OK");
#ifdef BB_ESMX_CI32_TAIL_BENCH
    if (!measureTailActivity()) {
        std::puts("BB_CI32_FAIL tail_activity");
        return;
    }
#endif
#ifdef BB_ESMX_CI32_SCORE_BENCH
    if (!measureTailScore()) {
        std::puts("BB_CI32_FAIL tail_score");
        return;
    }
#endif
    reportHeap("before");

    using Config = std::unique_ptr<ps_config_t, decltype(&ps_config_free)>;
    Config config{ps_config_init(nullptr), &ps_config_free};
    if (!config) {
        std::puts("BB_CI32_FAIL config");
        return;
    }
    ps_config_set_str(config.get(), "hmm", path);
    ps_config_set_str(config.get(), "dict", "/bbclock/clock.dict");
    ps_config_set_str(config.get(), "lm", nullptr);
    ps_config_set_str(config.get(), "loglevel", "ERROR");
    ps_config_set_float(config.get(), "samprate", 16000);
    ps_config_set_bool(config.get(), "mmap", false);

    const auto begin = esp_timer_get_time();
    using Decoder = std::unique_ptr<ps_decoder_t, decltype(&ps_free)>;
    Decoder decoder{ps_init(config.get()), &ps_free};
    if (!decoder || ps_add_jsgf_string(decoder.get(), Search, Grammar) < 0 ||
        ps_activate_search(decoder.get(), Search) < 0) {
        std::puts("BB_CI32_FAIL init");
        return;
    }
    std::printf("BB_CI32_WARMUP %lld\n", static_cast<long long>(esp_timer_get_time() - begin));
    reportHeap("warm");

    unsigned disagreements = 0;
    unsigned completed = 0;
    for (const auto& item : Cases) {
        const auto start = esp_timer_get_time();
        if (ps_start_utt(decoder.get()) < 0) {
            std::puts("BB_CI32_FAIL start");
            return;
        }
        const auto processed = ps_process_raw(decoder.get(), item.samples.data(), item.samples.size(), false, true);
        const auto ended = ps_end_utt(decoder.get());
        const auto* hypothesis = processed < 0 || ended < 0 ? nullptr : ps_get_hyp(decoder.get(), nullptr);
        const auto elapsed = esp_timer_get_time() - start;
        if (processed < 0 || ended < 0) {
            std::puts("BB_CI32_FAIL decode");
            return;
        }
        const std::string_view observed(hypothesis ? hypothesis : "");
        const bool equal = observed == item.expected;
        disagreements += !equal;
        ++completed;
        std::printf("BB_CI32_CASE %s %zu %d %lld %u\n", item.name, item.samples.size(),
                    ps_get_n_frames(decoder.get()), static_cast<long long>(elapsed), static_cast<unsigned>(equal));
        if (!equal) {
            // Use digests so the emulation log can be shared without the transcript.
            std::printf("BB_CI32_DIFFERENCE %s %s %s\n", item.name, hashText(observed).data(),
                        hashText(item.expected).data());
        }
    }
    reportHeap("after");
    std::printf("BB_CI32_STACK_FREE %u\n", static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)));
    std::printf("BB_CI32_DONE %u %u\n", completed, disagreements);
}
