#pragma once

#include "SystemConfig.h"

#include <Eigen/Core>
#include <Eigen/StdVector>
#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ray_gate_slam {

struct RobustCorrespondence {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d point_camera = Eigen::Vector3d::Zero();
    Eigen::Vector3d point_world  = Eigen::Vector3d::Zero();
    std::size_t feature_index    = 0;
    double pixel_sigma2          = 1.0;
    double focal_px              = 525.0;
};

enum class RobustFallbackReason : std::uint8_t {
    None = 0,
    FewPoints,
    Degenerate,
    LowInliers,
    PoseJump
};

struct RobustPoseResult {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Sophus::SE3f T_cw;
    std::vector<double> point_weights;
    std::vector<std::uint8_t> outliers;
    std::size_t inliers   = 0;
    int steps_used        = 0;
    double weighted_cost  = 0.0;
    bool converged        = false;
    bool success          = false;
    RobustFallbackReason fallback = RobustFallbackReason::None;
};

struct AnisoGnLinearization {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    double cost = 0.0;
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
};

class RobustPoseOptimizer {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    using Correspondences = std::vector<RobustCorrespondence,
                                        Eigen::aligned_allocator<RobustCorrespondence>>;

    explicit RobustPoseOptimizer(const RobustPoseConfig& config = RobustPoseConfig());
    void configure(const RobustPoseConfig& config);

    RobustPoseResult optimize(const Correspondences& correspondences,
                              const Sophus::SE3f& initial_T_cw) const;

    // F2.3 生产级解析雅可比与正规方程装配（与 anisoGnStep 共享唯一实现）
    static Eigen::Matrix<double, 3, 6> computePointJacobian(const Eigen::Vector3d& pred_cam);

    static AnisoGnLinearization evaluateAnisoGnSystem(const Correspondences& correspondences,
                                                      const std::vector<double>& weights,
                                                      const RobustPoseConfig& cfg,
                                                      const Sophus::SE3d& T_wc);

    static Sophus::SE3d projectTrustRegion(const Sophus::SE3d& T_init,
                                           const Sophus::SE3d& T_candidate,
                                           double max_dt_m,
                                           double max_drot_deg);

    static bool acceptHybrid(const Sophus::SE3f& T_gnc,
                             const Sophus::SE3f& T_ref,
                             int n_inliers,
                             const RobustPoseConfig& cfg);

private:
    RobustPoseConfig config_;
};

} // namespace ray_gate_slam