#pragma once

#include <cstdint>
#include <span>

struct bb_ps_cepstra;

namespace EsMx::Pilot {

// Called only by the single recognition worker after an eligible abstention.
bool recognizesAcousticClock(std::span<const int16_t> pcm, bb_ps_cepstra* shared = nullptr);

#ifdef ESP_PLATFORM
bool prepareAcousticClock();
#ifdef BB_ESMX_D6_SCOPE_BENCH
bool isDiceScopeInstalledInBench();
#endif
void startAcousticClockWarmup();
#endif

}
