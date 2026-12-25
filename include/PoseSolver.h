#pragma once

#include "Frame.h"
#include "SystemConfig.h"

#include <memory>

namespace ray_gate_slam {

struct PoseSolveOutput {
    int inliers   = 0;
    bool converged = false;
    bool used_fallback = false;
};

class IPoseSolver {
public:
    virtual ~IPoseSolver() = default;

    virtual PoseSolveOutput Solve(Frame& frame) const = 0;
};

std::unique_ptr<IPoseSolver> CreatePoseSolver(const RobustPoseConfig& config);

} // namespace ray_gate_slam