#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

struct bb_ps_cepstra;

namespace EsMx::Pilot {

struct ButterSegment {
    int start = -1;
    int end = -1;
    int score = 0;
};

enum class ButterTerm { Object, ArticleObject, Opposition };
struct ButterHit {
    ButterTerm type;
    ButterSegment segment;
};

struct ButterEvidence {
    std::array<ButterHit, 32> hits{};
    std::size_t hitCount = 0;
    ButterSegment affirmObject;
    ButterSegment affirmArticle;
    int affirmScore = 0;
    int opposeScore = 0;
    int frames = 0;
    int lastSpeech = -1;
    bool affirmative = false;
    bool opposing = false;
    bool complete = false;
    bool ranFsg = false;
    bool unsupportedTerminalNo = false;
    ButterSegment terminalNo;
    ButterSegment affirmCourtesy;
    int speechEndBeforeCourtesy = -1;
    std::size_t courtesyPrefixSamples = 0;
};

#ifdef BB_ESMX_BUTTER_CEPSTRA
enum class ButterCepstraStatus : uint8_t { Unused, Used, Failed };
void resetButterCepstraStatus();
ButterCepstraStatus butterCepstraStatus();
#ifdef BB_ESMX_BUTTER_SHARED_FRONTEND
bool butterSharedFrontendUsed();
bb_ps_cepstra* prepareButterTurnCepstra(std::span<const int16_t> pcm);
#endif
#endif

bool butterOpposesRequest(std::string_view hypothesis);
bool admitsTerminalNoSupportCheck(std::string_view hypothesis);
ButterEvidence measureAcousticButter(std::span<const int16_t> pcm);
void locateButterCourtesyPause(std::span<const int16_t> pcm, ButterEvidence& evidence);
bool acceptsAcousticButter(const ButterEvidence& evidence);
std::span<const int16_t> acousticButterPhonemeInput(std::span<const int16_t> pcm,
                                                   bool allowSeparatedCourtesy = true,
                                                   bb_ps_cepstra* shared = nullptr);
bool butterSearchesAreStateless();
bool recognizesAcousticButter(std::span<const int16_t> pcm);

}
