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

// 真实 Seam：隔离 Tracking 状态机与具体位姿求解后端（two adapters = real seam）
class IPoseSolver {
public:
    virtual ~IPoseSolver() = default;

    // 就地更新 frame.Pose() 与 frame.Outliers()，返回内点统计
    virtual PoseSolveOutput Solve(Frame& frame) const = 0;
};

// 工厂：根据 SystemConfig::pose_optimizer.solver_type 创建 RobustGnc 或 G2o Adapter
std::unique_ptr<IPoseSolver> CreatePoseSolver(const RobustPoseConfig& config);

} // namespace ray_gate_slam