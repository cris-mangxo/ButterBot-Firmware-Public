#include "TailActivity.h"

#include <cstddef>

namespace EsMx::Pilot::Ci32Target {

int postQualifierFrames(std::span<const int16_t> pcm, int qualifierEndFrame) noexcept {
    constexpr std::size_t SamplesPerFrame = 160;
    constexpr uint64_t AbsoluteEnergy = 160ull * 160ull * SamplesPerFrame;
    constexpr uint64_t PeakScaleSquared = 1600;
    const std::size_t frames = pcm.size() / SamplesPerFrame;
    if (pcm.size() > 64000 || qualifierEndFrame < 0 ||
        static_cast<std::size_t>(qualifierEndFrame) >= frames) {
        return -1;
    }

    const auto energy = [pcm](std::size_t frame) {
        uint64_t sum = 0;
        for (const auto sample : pcm.subspan(frame * SamplesPerFrame, SamplesPerFrame)) {
            const int32_t value = sample;
            sum += static_cast<uint64_t>(value * value);
        }
        return sum;
    };
    uint64_t peak = 0;
    for (std::size_t frame = 0; frame < frames; ++frame) {
        const auto level = energy(frame);
        if (level > peak) {
            peak = level;
        }
    }

    // Position at the end of the last matching 10 ms frame.
    for (std::size_t next = frames; next > static_cast<std::size_t>(qualifierEndFrame); --next) {
        const auto level = energy(next - 1);
        if (level >= AbsoluteEnergy && level * PeakScaleSquared >= peak) {
            return static_cast<int>(next) - qualifierEndFrame;
        }
    }
    return 0;
}

}
