#include "PoseSolver.h"

#include "Optimizer.h"
#include "RobustPoseOptimizer.h"

#include <cmath>
#include <vector>

namespace ray_gate_slam {
namespace {

class G2oPoseAdapter final : public IPoseSolver {
public:
    PoseSolveOutput Solve(Frame& frame) const override {
        const int inliers = Optimizer::PoseOptimization(frame);
        return {inliers, inliers >= 10, false};
    }
};

class RobustGncPoseAdapter final : public IPoseSolver {
public:
    explicit RobustGncPoseAdapter(const RobustPoseConfig& cfg)
        : config_(cfg), optimizer_(cfg) {}

    PoseSolveOutput Solve(Frame& frame) const override {
        const auto& mps     = frame.MapPoints();
        const auto& kps     = frame.KeyPoints();
        const auto& depths  = frame.Depths();
        const auto& inv_s2  = frame.InvLevelSigma2();
        const auto& cam     = frame.Camera();

        RobustPoseOptimizer::Correspondences pairs;
        pairs.reserve(mps.size());

        for (std::size_t i = 0; i < mps.size(); ++i) {
            const auto& mp = mps[i];
            if (!mp || mp->IsBad()) continue;
            const double z = depths[i];
            if (!(z > 0.0) || !std::isfinite(z)) continue;
            if (cam.max_depth_m > 0.0 && z > cam.max_depth_m) continue;

            RobustCorrespondence corr;
            corr.point_camera = Eigen::Vector3d(
                (kps[i].pt.x - cam.cx) * z / cam.fx,
                (kps[i].pt.y - cam.cy) * z / cam.fy,
                z);
            corr.point_world   = mp->GetWorldPos().cast<double>();
            corr.feature_index = i;
            const int oct = kps[i].octave;
            corr.pixel_sigma2 = (oct >= 0 && static_cast<std::size_t>(oct) < inv_s2.size())
                                    ? (1.0 / static_cast<double>(inv_s2[oct])) : 1.0;
            corr.focal_px = cam.fx;
            pairs.push_back(corr);
        }

        const RobustPoseResult res = optimizer_.optimize(pairs, frame.Pose());
        if (!res.success || res.outliers.size() != pairs.size() || !res.T_cw.matrix().allFinite()) {
            // 安全回退到 g2o 后端
            const int fallback_inliers = Optimizer::PoseOptimization(frame);
            return {fallback_inliers, fallback_inliers >= config_.min_inliers, true};
        }

        frame.SetPose(res.T_cw);
        auto& outliers = frame.Outliers();
        std::fill(outliers.begin(), outliers.end(), std::uint8_t{1});

        int gnc_inliers = 0;
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            const std::size_t feat = pairs[i].feature_index;
            outliers[feat] = res.outliers[i];
            if (outliers[feat] == 0) ++gnc_inliers;
        }

        if (!config_.hybrid_refine) {
            return {gnc_inliers, res.converged, false};
        }

        // 可选 g2o HybridRefine：固定 GNC 外点后精修，未通过跳变验收则无损回滚
        const Sophus::SE3f T_gnc = frame.Pose();
        const auto outliers_gnc  = outliers;
        const int refined_inliers = Optimizer::PoseOptimization(frame);

        if (!RobustPoseOptimizer::acceptHybrid(T_gnc, frame.Pose(), refined_inliers, config_)) {
            frame.SetPose(T_gnc);
            outliers = outliers_gnc;
            return {gnc_inliers, res.converged, false};
        }
        return {refined_inliers, res.converged, false};
    }

private:
    RobustPoseConfig config_;
    RobustPoseOptimizer optimizer_;
};

} // namespace

std::unique_ptr<IPoseSolver> CreatePoseSolver(const RobustPoseConfig& config) {
    if (config.solver_type == PoseSolverType::G2o) {
        return std::make_unique<G2oPoseAdapter>();
    }
    return std::make_unique<RobustGncPoseAdapter>(config);
}

} // namespace ray_gate_slam