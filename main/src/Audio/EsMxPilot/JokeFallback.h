#pragma once

#include <cstdint>
#include <span>

namespace bb::asr { struct LogMel; }
namespace EsMx::Kws {
enum class Intent : uint8_t;
struct WordFeatures;
}

namespace EsMx::Pilot {

struct ButterPhonemeEvidence {
    double posterior = 0;
    double margin = 0;
    float negation = 0;
    bool valid = false;
};

// Optionally carry evidence from the identical trimmed whole turn to Butter.
Kws::Intent recognizePhonemeFallback(bb::asr::LogMel& frontend, Kws::WordFeatures& words,
                                    std::span<const int16_t> pcm, ButterPhonemeEvidence* butterWholeTurn = nullptr);

#ifdef BB_ESMX_BUTTER_ACOUSTIC
ButterPhonemeEvidence measureButterPhonemes(bb::asr::LogMel& frontend, Kws::WordFeatures& words,
                                          std::span<const int16_t> pcm);
bool butterPhonemesAllowRequest(const ButterPhonemeEvidence& head);
bool confirmsButterPhonemes(const ButterPhonemeEvidence& head);
#endif

}
