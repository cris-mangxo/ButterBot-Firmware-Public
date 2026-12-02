#pragma once

#if (defined(BB_ESMX_D6_SCOPE_HOST) && !defined(ESP_PLATFORM)) || defined(BB_ESMX_D6_SCOPE_TARGET)
#ifndef BB_ESMX_CLOCK_ACOUSTIC
#error "D6 scope requires the shared acoustic clock decoder"
#endif
#if defined(BB_ESMX_D6_SCOPE_TARGET) && !defined(ESP_PLATFORM)
#error "D6 scope target requires ESP32-S3"
#endif
#include <cstdint>
#include <pocketsphinx.h>
#include <span>

namespace EsMx::Pilot {

bool installDiceScopeSearches(ps_decoder_t* decoder, const char* keywords);
bool confirmsDiceScope(std::span<const int16_t> pcm, bool requireFiniteVerb = false);
#if (defined(BB_ESMX_D6_DIRECT_HOST) && !defined(ESP_PLATFORM)) || defined(BB_ESMX_D6_FULL_TARGET)
#define BB_ESMX_D6_DIRECT_ENABLED
bool confirmsCompleteDiceRequest(std::span<const int16_t> pcm);
#endif
#if (defined(BB_ESMX_D6_RESCUE_WITNESS_HOST) && !defined(ESP_PLATFORM)) || defined(BB_ESMX_D6_FULL_TARGET)
#define BB_ESMX_D6_WITNESS_ENABLED
bool installDiceRescueWitness(ps_decoder_t* decoder, const char* keywords);
bool confirmsDiceRescueWitness(std::span<const int16_t> pcm);
#endif

}
#endif
