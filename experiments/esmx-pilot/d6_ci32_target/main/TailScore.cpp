#include "TailScore.h"

#include <cstddef>

namespace EsMx::Pilot::Ci32Target {
namespace {
constexpr int32_t FeatureLimit = 64 * (1 << 12);
constexpr int32_t WeightLimit = 4 * (1 << 20);
constexpr int64_t OffsetLimit = 64 * (int64_t{1} << 32);

bool within(int64_t x, int64_t bound) noexcept {
    return -bound <= x && x <= bound;
}

int64_t magnitude(int64_t x) noexcept {
    return x < 0 ? -x : x;
}
}

ScoreBound boundTailScore(const ScoreParameters& parameters, const FeaturesQ12& features) noexcept {
    if (!within(parameters.biasQ32, OffsetLimit) || !within(parameters.thresholdQ32, OffsetLimit)) {
        return {};
    }
    auto score = parameters.biasQ32;
    // The bias has at most half of a Q32 unit of error.
    int64_t errorTimesFour = 2;
    for (std::size_t i = 0; i < features.size(); ++i) {
        const auto x = static_cast<int64_t>(features[i]);
        const auto w = static_cast<int64_t>(parameters.weightsQ20[i]);
        if (!within(x, FeatureLimit) || !within(w, WeightLimit)) {
            return {};
        }
        score += w * x;
        // If both operands have at most half a unit of error, the product
        // differs by at most (|w| + |x|)/2 + 1/4 in Q32 units.
        errorTimesFour += 2 * magnitude(w) + 2 * magnitude(x) + 1;
    }
    const auto lower = score - (errorTimesFour + 3) / 4;
    return {lower, true, lower >= parameters.thresholdQ32};
}
}
