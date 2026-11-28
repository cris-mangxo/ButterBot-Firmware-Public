#pragma once

#include <array>
#include <cstdint>

namespace EsMx::Pilot::Ci32Target {

using FeaturesQ12 = std::array<int32_t, 4>;

struct ScoreParameters {
    std::array<int32_t, 4> weightsQ20;
    int64_t biasQ32;
    int64_t thresholdQ32;
};

struct ScoreBound {
    int64_t lowerQ32;
    bool valid;
    bool veto;
};

// Weights, features and bias are rounded to nearest. The threshold is rounded up.
ScoreBound boundTailScore(const ScoreParameters& parameters, const FeaturesQ12& features) noexcept;

}
