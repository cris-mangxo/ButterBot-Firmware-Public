#include "Audio/AudioFrontend.h"
#include "Audio/EsMxPilot/AcousticSearch.h"
#include "Audio/EsMxPilot/ClockAcoustic.h"
#include "Audio/EsMxPilot/ClockModelVfs.h"
#include "../clock_target/main/VerifyModelFile.h"
#include "Audio/EsMxKws/PilotCapture.h"
#include "ClockTargetCases.h"
#include "Services/Audio/AACAudioGenerator.h"
#include "Services/Audio/FileAudioSource.h"
#include "Util/ServiceLocator.h"
#include "esp_efuse.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"

#include <array>
#include <cstdio>

extern "C" int bb_fsg_opposing_pool_active(const ps_decoder_t*);

namespace EsMx::Pilot {
namespace {

constexpr uint32_t ExternalCaps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
constexpr int64_t DeadlineUs = 3'000'000;
constexpr uint16_t VirtualMarker = 0x4251;
constexpr esp_efuse_desc_t MarkerField{EFUSE_BLK3, 0, 16};

struct ReplayServices {
    AudioFrontend* frontend;
    AACAudioGenerator* aac;
};

bool waitForFrames(const AudioFrontend& frontend, uint32_t wanted){
    for(unsigned attempt = 0; attempt < 100; ++attempt){
        if(frontend.processedReplayFrames() >= wanted){
            return true;
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }
    return false;
}

void measure(AudioFrontend& frontend, AACAudioGenerator& aac){
    if(!mountClockModel() || !verifyModelFile("/bbclock/means", ClockTargetMeansSha) ||
       !verifyModelFile("/bbclock/variances", ClockTargetVariancesSha)){
        std::puts("BB_APP_NO_MODEL");
        return;
    }
    const auto startPsram = heap_caps_get_free_size(ExternalCaps);
    // Idle production boot warms this decoder before ListenState loads the AFE.
    if(!prepareAcousticClock() || !isDiceScopeInstalled() ||
       !bb_fsg_opposing_pool_active(sharedAcousticDecoder())){
        std::puts("BB_APP_NO_DECODER");
        return;
    }
    const auto warmPsram = heap_caps_get_free_size(ExternalCaps);
    frontend.loadModel(false);
    // Decode an original resource before listening, like the prompt before a
    // physical turn. The speaker is absent and ListenState uses no camera model.
    std::array<uint8_t, 1024> rendered{};
    aac.open(std::make_unique<FileAudioSource>("/spiffs/dice/roll_1.aac"));
    const auto decoded = aac.getData(rendered.data(), rendered.size());
    aac.close();
    if(decoded == 0){
        std::puts("BB_APP_NO_AAC");
        return;
    }

    frontend.setMode(AudioFrontend::Mode::VAD);
    if(!waitForFrames(frontend, 3)){
        std::puts("BB_APP_NO_AFE");
        return;
    }
    const auto listeningPsram = heap_caps_get_free_size(ExternalCaps);
    std::printf("BB_APP_ACTIVE %u %zu %zu %zu %zu %u\n",
                static_cast<unsigned>(frontend.processedReplayFrames()), startPsram, warmPsram,
                listeningPsram, decoded, static_cast<unsigned>(ServiceLocator::IRStorageInstance->getCount()));
    PilotCapture capture;
    bool ok = true;
    for(const auto& item : TargetCases){
        const auto afeBefore = frontend.processedReplayFrames();
        ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_start());
        const auto result = capture.replay(item.samples);
        ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_stop());
        if(!result){
            std::puts("BB_APP_NO_CAPTURE");
            return;
        }

        const auto intent = static_cast<unsigned>(result->intent);
        const bool expected = intent == item.intent && result->disposition == item.upstream &&
                              result->butterCepstraOk;
        // A fast veto may finish within one AFE frame. Check pipeline
        // progress outside the timed worker window as well.
        const bool active = waitForFrames(frontend, afeBefore + 1);
        const auto afeFrames = frontend.processedReplayFrames() - afeBefore;
        ok &= expected && active;
        const bool withinBudget = result->inferUs > 0 && result->workerUs < DeadlineUs;
        std::printf("BB_APP_CASE %s %u %u %lld %lld %zu %u %u %u\n", item.name, intent,
                    static_cast<unsigned>(result->disposition), static_cast<long long>(result->inferUs),
                    static_cast<long long>(result->workerUs), result->psramMin, static_cast<unsigned>(afeFrames),
                    static_cast<unsigned>(expected), static_cast<unsigned>(withinBudget));
    }

    frontend.setMode(AudioFrontend::Mode::Off);
    frontend.unloadModel();
    ok &= heap_caps_check_integrity_all(false);
    std::puts(ok ? "BB_APP_DECISIONS_OK" : "BB_APP_FAIL");
}

}

bool hasVirtualReplayEfuse(){
    const esp_efuse_desc_t* marker[]{&MarkerField, nullptr};
    uint16_t value = 0;
    return esp_efuse_read_field_blob(marker, &value, 16) == ESP_OK && value == VirtualMarker;
}

void startAppReplay(AudioFrontend& frontend, AACAudioGenerator& aac){
    static ReplayServices services{ &frontend, &aac };
    if(xTaskCreate([](void* context){
        const auto& refs = *static_cast<const ReplayServices*>(context);
        measure(*refs.frontend, *refs.aac);
        vTaskDelete(nullptr);
    }, "esmx_app_replay", 8192, &services, 3, nullptr) != pdPASS){
        std::puts("BB_APP_FAIL");
    }
}

}
