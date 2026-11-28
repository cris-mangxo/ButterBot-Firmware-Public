#include "Audio/EsMxPilot/ClockModelVfs.h"
#include "Ci32Cases.h"
#include "ClockModelAssets.h"

#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mbedtls/sha256.h"
#include <pocketsphinx.h>

#include <array>
#include <cstdio>
#include <memory>
#include <string_view>

namespace {
using namespace EsMx::Pilot::Ci32Target;
constexpr uint32_t ExternalHeap = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
constexpr uint32_t InternalHeap = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
constexpr char Search[] = "bb-ci32-canonical";
static_assert(EsMx::Pilot::ClockModelAssets::Densities == 32);

bool verifyFile(const char* path, std::string_view expected) {
    using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
    File file{std::fopen(path, "rb"), &std::fclose};
    if (!file) {
        return false;
    }

    mbedtls_sha256_context state;
    mbedtls_sha256_init(&state);
    int status = mbedtls_sha256_starts(&state, 0);
    std::array<unsigned char, 384> block;
    while (status == 0) {
        const auto bytes = std::fread(block.data(), 1, block.size(), file.get());
        if (!bytes) {
            break;
        }
        status = mbedtls_sha256_update(&state, block.data(), bytes);
    }
    std::array<unsigned char, 32> digest{};
    const bool valid = status == 0 && !std::ferror(file.get()) &&
                       mbedtls_sha256_finish(&state, digest.data()) == 0;
    mbedtls_sha256_free(&state);
    if (!valid) {
        return false;
    }

    char hex[65]{};
    for (size_t i = 0; i < digest.size(); ++i) {
        std::snprintf(hex + i * 2, 3, "%02x", static_cast<unsigned>(digest[i]));
    }
    return expected == hex;
}

void reportHeap(const char* stage) {
    std::printf("BB_CI32_HEAP %s %zu %zu %zu %zu %zu %zu\n", stage,
                heap_caps_get_free_size(InternalHeap), heap_caps_get_largest_free_block(InternalHeap),
                heap_caps_get_minimum_free_size(InternalHeap),
                heap_caps_get_free_size(ExternalHeap), heap_caps_get_largest_free_block(ExternalHeap),
                heap_caps_get_minimum_free_size(ExternalHeap));
}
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
    const char* path = EsMx::Pilot::mountClockModel();
    if (!path || !verifyFile("/bbclock/means", MeansSha) ||
        !verifyFile("/bbclock/variances", VariancesSha) ||
        !verifyFile("/bbclock/clock.dict", DictionarySha)) {
        std::puts("BB_CI32_FAIL model");
        return;
    }
    std::puts("BB_CI32_MODEL_OK");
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
        const bool equal = std::string_view(hypothesis ? hypothesis : "") == item.expected;
        disagreements += !equal;
        ++completed;
        std::printf("BB_CI32_CASE %s %zu %d %lld %u\n", item.name, item.samples.size(),
                    ps_get_n_frames(decoder.get()), static_cast<long long>(elapsed), static_cast<unsigned>(equal));
    }
    reportHeap("after");
    std::printf("BB_CI32_STACK_FREE %u\n", static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)));
    std::printf("BB_CI32_DONE %u %u\n", completed, disagreements);
}
