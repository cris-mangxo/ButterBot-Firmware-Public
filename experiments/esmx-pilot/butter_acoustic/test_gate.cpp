#include "Audio/EsMxPilot/ButterAcoustic.h"
#include <algorithm>
#include <cassert>
#include <iostream>

int main(){
    using namespace EsMx::Pilot;
    assert(butterOpposesRequest("no mantequillabb"));
    assert(butterOpposesRequest("sin mantequillabb"));
    assert(butterOpposesRequest("mantequillabb cancela"));
    assert(butterOpposesRequest("mantequillabb no"));
    assert(butterOpposesRequest("mantequillabb por favor no"));
    assert(butterOpposesRequest("mantequillabb porfa mejor no"));
    assert(!butterOpposesRequest("mantequillabb por favor"));
    assert(!butterOpposesRequest("pásame la mantequillabb"));
    assert(admitsTerminalNoSupportCheck("pásame la mantequillabb no"));
    assert(admitsTerminalNoSupportCheck("mantequillabb no"));
    assert(!admitsTerminalNoSupportCheck("mantequillabb mejor no"));
    assert(!admitsTerminalNoSupportCheck("aquí está la mantequillabb no"));
    assert(!admitsTerminalNoSupportCheck("no pásame la mantequillabb no"));
    assert(!admitsTerminalNoSupportCheck("quiero mantequillabb no"));
    assert(!admitsTerminalNoSupportCheck("dónde está la mantequillabb no"));

    ButterEvidence spoken{
        .hitCount = 1, .affirmObject = {50, 124, -50}, .affirmArticle = {}, .affirmScore = -2500,
        .frames = 125, .lastSpeech = 100, .affirmative = true, .complete = true, .ranFsg = true, .terminalNo = {}, .affirmCourtesy = {},
    };
    spoken.hits[0] = {ButterTerm::Object, {48, 92, -1400}};
    assert(acceptsAcousticButter(spoken));

    auto extra = spoken;
    extra.hits[0].segment.start = 37;
    assert(!acceptsAcousticButter(extra));
    extra.hits[0].type = ButterTerm::ArticleObject;
    assert(!acceptsAcousticButter(extra));
    extra.affirmArticle = {39, 49, 0};
    assert(acceptsAcousticButter(extra));
    extra.hits[0].segment.end = 87;
    assert(!acceptsAcousticButter(extra));

    extra = spoken;
    extra.opposing = true;
    extra.opposeScore = -2600;
    assert(!acceptsAcousticButter(extra));
    extra.opposeScore = -3000;
    assert(acceptsAcousticButter(extra));

    extra = spoken;
    extra.hitCount = 3;
    extra.hits[1] = {ButterTerm::Object, {52, 92, -1600}};
    extra.hits[2] = {ButterTerm::Opposition, {80, 98, -1500}};
    assert(!acceptsAcousticButter(extra));
    extra.hits[2].segment.end = 97;
    assert(acceptsAcousticButter(extra));
    extra.hitCount = 0;
    assert(!acceptsAcousticButter(extra));

    extra = spoken;
    extra.complete = false;
    assert(!acceptsAcousticButter(extra));
    extra = spoken;
    extra.affirmative = false;
    assert(!acceptsAcousticButter(extra));
    extra = spoken;
    extra.affirmObject.end = 73;
    assert(!acceptsAcousticButter(extra));
    extra = spoken;
    extra.hits[0].segment.start = 75;
    assert(!acceptsAcousticButter(extra));
    extra = spoken;
    extra.hits[0].segment.score = -1801;
    assert(!acceptsAcousticButter(extra));
    extra = spoken;
    extra.frames = 210;
    extra.affirmObject.end = 100;
    extra.lastSpeech = 195;
    extra.affirmCourtesy = {130, 195, 0};
    assert(!acceptsAcousticButter(extra));
    extra.speechEndBeforeCourtesy = 100;
    extra.courtesyPrefixSamples = 115 * 160;
    assert(acceptsAcousticButter(extra));
    extra.opposing = true;
    extra.opposeScore = -2600;
    assert(!acceptsAcousticButter(extra));
    extra.opposing = false;
    extra.hitCount = 2;
    extra.hits[1] = {ButterTerm::Opposition, {174, 192, -1500}};
    assert(!acceptsAcousticButter(extra));
    constexpr int Frame = 160;
    const auto courtesyCut = [](int speechEnd, int secondSpeechStart, int secondSpeechEnd, int lastSpeech) {
        std::array<int16_t, 200 * Frame> pcm{};
        std::fill(pcm.begin() + 30 * Frame, pcm.begin() + (speechEnd + 1) * Frame, 500);
        std::fill(pcm.begin() + secondSpeechStart * Frame, pcm.begin() + (secondSpeechEnd + 1) * Frame, 500);
        if(lastSpeech > secondSpeechEnd){
            std::fill_n(pcm.begin() + lastSpeech * Frame, Frame, 500);
        }
        ButterEvidence evidence;
        evidence.affirmObject = {30, 100, 0};
        evidence.affirmCourtesy = {121, 175, 0};
        evidence.lastSpeech = lastSpeech;
        locateButterCourtesyPause(pcm, evidence);
        return evidence.courtesyPrefixSamples;
    };
    assert(courtesyCut(100, 121, 175, 175) == 110 * Frame);
    assert(courtesyCut(108, 121, 175, 175) == 114 * Frame);
    assert(courtesyCut(109, 121, 175, 175) == 0); // Only 11 frames of pause.
    assert(courtesyCut(94, 109, 175, 175) == 0); // Speech begins too far before the decoded courtesy.
    assert(courtesyCut(100, 160, 175, 175) == 0); // Courtesy segment lacks voiced support.
    assert(courtesyCut(100, 121, 175, 182) == 0); // Speech continues after the courtesy.
    std::cout << "BUTTER_GATE_HOST timing, opposition, cancellation and fail-closed coverage\n";
}
