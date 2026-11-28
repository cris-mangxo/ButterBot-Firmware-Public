#pragma once

#include <cstdint>
#include <span>

namespace EsMx::Pilot::Ci32Target {

// Returns 10 ms frames after the qualifier, or -1 for an invalid PCM/segment.
int postQualifierFrames(std::span<const int16_t> pcm, int qualifierEndFrame) noexcept;

}
