#ifdef BB_ESMX_PILOT
#include "Recognition.h"
#ifdef BB_ESMX_CLOCK_ACOUSTIC
#include "ClockAcoustic.h"
#endif
#if (defined(BB_ESMX_D6_SCOPE_HOST) && !defined(ESP_PLATFORM)) || defined(BB_ESMX_D6_SCOPE_TARGET)
#include "DiceScope.h"
#endif
#ifdef BB_ESMX_JOKE_FALLBACK
#include "JokeFallback.h"
#endif

#include "DiceConsensus.h"
#include "phrase_bank.h"
#include "pilot_model.h"
#include "word_bank.h"
#include "word_extra.h"
#include "word_adapted.h"
#include "acoustic_dice.h"
#include "consensus_acoustic_dice.h"
#include "backup_acoustic_dice.h"

#include <algorithm>
#ifdef BB_ESMX_BUTTER_SHARED_FRONTEND
#include "cepstra_bridge.h"
#include <memory>
#endif

#ifdef BB_ESMX_BUTTER_ACOUSTIC
#include "ButterAcoustic.h"
#endif

namespace EsMx::Pilot {
namespace {

// The pilot owns a single recognition task, including its optional fallback.
bb::asr::LogMel frontend;
Kws::WordFeatures words;

RecognitionDecision recognizeTurn(std::span<const int16_t> pcm, bool* orderedRescue = nullptr){
	using namespace Kws;
	static const bool ready = bb::asr::logmel_init(&frontend);
	constexpr const WordBank* supplements[]{&PilotWordExtra, &PilotWordAdapted};

	Signature signature;
	if(!ready || !extract(frontend, pcm, signature)){
		return {Intent::Unknown, TurnDisposition::InvalidAudio};
	}

	const auto baseline = classify(signature, PilotModel, PilotLimits).intent;
	const auto verified = verifyPhrase(signature, baseline, PilotPhrases);
	words.count = 0;
	const auto wordIntent = completeWordDice(frontend, pcm, baseline, verified, PilotWordDice, words, supplements);
	const auto dice = resolveConsensusDice(signature, baseline, wordIntent, PilotAcousticDice, PilotConsensusDice,
	                                      words, PilotWordDice, PilotWordExtra, PilotWordAdapted,
	                                      ConsensusMode::OrderedDie, &PilotBackupDice);
	if(dice.intent != Intent::Unknown){
		if(orderedRescue){
			*orderedRescue = dice.orderedRescue;
		}
		return {dice.intent, TurnDisposition::Accepted};
	}
	if(dice.rejection == DiceRejection::None && verified == Intent::Unknown && baseline != Intent::Unknown){
		switch(baseline){
			case Intent::Fact: return {Intent::Unknown, TurnDisposition::FactVeto};
			case Intent::Dice6: return {Intent::Unknown, TurnDisposition::UnconfirmedDice};
			default: return {Intent::Unknown, TurnDisposition::PhraseRejected};
		}
	}
	switch(dice.rejection){
		case DiceRejection::NegationVeto: return {Intent::Unknown, TurnDisposition::DiceNegationVeto};
		case DiceRejection::NegationConflict: return {Intent::Unknown, TurnDisposition::DiceNegationConflict};
		case DiceRejection::None: return {Intent::Unknown, TurnDisposition::NoMatch};
	}
	return {Intent::Unknown, TurnDisposition::InvalidAudio};
}

bool hasSpeechEnergy(std::span<const int16_t> frame){
	constexpr uint64_t RmsFloor = 180;
	uint64_t energy = 0;
	for(const int32_t sample : frame){
		energy += static_cast<uint64_t>(sample * sample);
	}
	return energy >= frame.size() * RmsFloor * RmsFloor;
}

bool hasAmbiguousDiceFollowUp(std::span<const int16_t> pcm){
	constexpr size_t FrameSamples = bb::asr::kSampleRate / 50;
	constexpr size_t FollowUpGap = 12 * FrameSamples;
	constexpr unsigned MaxPrefixChecks = 2;
	size_t lastVoiceEnd = 0;
	unsigned checks = 0;
	for(size_t offset = 0; offset < pcm.size(); offset += FrameSamples){
		const auto frame = pcm.subspan(offset, std::min(FrameSamples, pcm.size() - offset));
		if(!hasSpeechEnergy(frame)){
			continue;
		}
		if(lastVoiceEnd && offset - lastVoiceEnd >= FollowUpGap){
			// A completed D6 request followed by separate speech is ambiguous.
			// Replay only complete prefixes and cap extra inference on the MCU.
			if(checks == MaxPrefixChecks || recognizeTurn(pcm.first(lastVoiceEnd)).intent == Kws::Intent::Dice6){
				return true;
			}
			++checks;
		}
		lastVoiceEnd = offset + frame.size();
	}
	return false;
}

#ifdef BB_ESMX_BUTTER_ACOUSTIC
bool confirmsButterRequest(std::span<const int16_t> pcm, bool allowSeparatedCourtesy,
                           const ButterPhonemeEvidence& wholeTurn = {}, bb_ps_cepstra* shared = nullptr){
    const auto fullTurnEvidence = [&]{
        return wholeTurn.valid ? wholeTurn : measureButterPhonemes(frontend, words, pcm);
    };
    if(!allowSeparatedCourtesy && butterSearchesAreStateless()){
        // Weak D6 conflicts only admit Butter on the full turn. Reject with
        // the compact model first and keep both acoustic gates for positives.
        return confirmsButterPhonemes(fullTurnEvidence()) && !acousticButterPhonemeInput(pcm, false).empty();
    }
    const auto request = acousticButterPhonemeInput(pcm, allowSeparatedCourtesy, shared);
    if(request.empty()){
        return false;
    }
    if(request.size() == pcm.size()){
        return confirmsButterPhonemes(fullTurnEvidence());
    }
    // Recover intent from the request prefix, but evaluate negation over all speech.
    return confirmsButterPhonemes(measureButterPhonemes(frontend, words, request)) &&
           butterPhonemesAllowRequest(fullTurnEvidence());
}
#endif

}

RecognitionDecision recognizeDetailed(std::span<const int16_t> pcm){
#ifdef BB_ESMX_D6_WITNESS_ENABLED
	bool orderedRescue = false;
	const auto decision = recognizeTurn(pcm, &orderedRescue);
#else
	const auto decision = recognizeTurn(pcm);
#endif
#ifdef BB_ESMX_D6_DIRECT_ENABLED
	// A compact D6 proposal can miss the phrase bank. Require the same complete
	// finite-verb request used by direct D6, before any witness failure can
	// produce UnconfirmedDice. Explicit vetoes never enter this route.
	if(decision.disposition == TurnDisposition::UnconfirmedDice && confirmsCompleteDiceRequest(pcm)){
		return hasAmbiguousDiceFollowUp(pcm)
		       ? RecognitionDecision{Kws::Intent::Unknown, TurnDisposition::DiceFollowUp}
		       : RecognitionDecision{Kws::Intent::Dice6, TurnDisposition::Accepted};
	}
#endif
	if(decision.intent == Kws::Intent::Dice6 && hasAmbiguousDiceFollowUp(pcm)){
		return {Kws::Intent::Unknown, TurnDisposition::DiceFollowUp};
	}
#ifdef BB_ESMX_D6_WITNESS_ENABLED
	if(orderedRescue && !confirmsDiceRescueWitness(pcm)){
		return {Kws::Intent::Unknown, TurnDisposition::UnconfirmedDice};
	}
#endif
	return decision;
}

namespace {

Kws::Intent recognizeTurnWithFallback(std::span<const int16_t> pcm,
                                      [[maybe_unused]] TurnDisposition* upstream){
	const auto decision = recognizeDetailed(pcm);
#ifdef BB_ESMX_QEMU_APP_REPLAY
	if(upstream){
		*upstream = decision.disposition;
	}
#endif
#ifdef BB_ESMX_JOKE_FALLBACK
	if(decision.allowsFallback()){
#ifdef BB_ESMX_BUTTER_ACOUSTIC
		ButterPhonemeEvidence wholeTurn;
		const auto phoneme = recognizePhonemeFallback(frontend, words, pcm, &wholeTurn);
#else
		const auto phoneme = recognizePhonemeFallback(frontend, words, pcm);
#endif
#ifdef BB_ESMX_BUTTER_SHARED_FRONTEND
		if(phoneme == Kws::Intent::Unknown){
			const std::unique_ptr<bb_ps_cepstra, decltype(&bb_ps_free_cepstra)> shared(
			    prepareButterTurnCepstra(pcm), bb_ps_free_cepstra);
			if(recognizesAcousticClock(pcm, shared.get())){
				return Kws::Intent::Time;
			}
			if(confirmsButterRequest(pcm, true, wholeTurn, shared.get())){
				return Kws::Intent::Butter;
			}
		}
#else
#ifdef BB_ESMX_CLOCK_ACOUSTIC
		if(phoneme == Kws::Intent::Unknown && recognizesAcousticClock(pcm)){
			return Kws::Intent::Time;
		}
#endif
#ifdef BB_ESMX_BUTTER_ACOUSTIC
		if(phoneme == Kws::Intent::Unknown && confirmsButterRequest(pcm, true, wholeTurn)){
			return Kws::Intent::Butter;
		}
#endif
#endif
#ifdef BB_ESMX_D6_DIRECT_ENABLED
		if(phoneme == Kws::Intent::Unknown &&
		   confirmsDiceScope(pcm, true) && !hasAmbiguousDiceFollowUp(pcm)){
			return Kws::Intent::Dice6;
		}
#endif
		return phoneme;
	}
#endif
#if defined(BB_ESMX_BUTTER_ACOUSTIC) && defined(BB_ESMX_BUTTER_WEAK_CONFLICT) && \
    (!defined(ESP_PLATFORM) || defined(BB_ESMX_BUTTER_BENCHMARK) || defined(BB_ESMX_BUTTER_APP_EXPERIMENT))
	// Only this experimental Butter route may evaluate the weak D6 conflict.
	if(decision.intent == Kws::Intent::Unknown && decision.disposition == TurnDisposition::DiceNegationConflict &&
	   confirmsButterRequest(pcm, false)){
		return Kws::Intent::Butter;
	}
#endif
#if (defined(BB_ESMX_D6_SCOPE_HOST) && !defined(ESP_PLATFORM)) || defined(BB_ESMX_D6_SCOPE_TARGET)
	if(decision.intent == Kws::Intent::Unknown && decision.disposition == TurnDisposition::DiceNegationConflict &&
	   confirmsDiceScope(pcm) && !hasAmbiguousDiceFollowUp(pcm)){
		return Kws::Intent::Dice6;
	}
#endif
	return decision.intent;
}

}

Kws::Intent recognize(std::span<const int16_t> pcm){
	return recognizeTurnWithFallback(pcm, nullptr);
}

#ifdef BB_ESMX_QEMU_APP_REPLAY
Kws::Intent recognize(std::span<const int16_t> pcm, TurnDisposition& upstream){
	return recognizeTurnWithFallback(pcm, &upstream);
}
#endif

}
#endif
