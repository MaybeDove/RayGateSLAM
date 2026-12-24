#include "SystemConfig.h"

#include <opencv2/core/persistence.hpp>

#include <sstream>
#include <stdexcept>

namespace ray_gate_slam {
namespace {

template <typename T>
T ReadRequired(const cv::FileStorage& fs, const char* key) {
    const cv::FileNode node = fs[key];
    if (node.empty()) {
        throw std::runtime_error(std::string("Missing required YAML key: ") + key);
    }
    T val{};
    node >> val;
    return val;
}

template <typename T>
T ReadOptional(const cv::FileStorage& fs, const char* key, const T& default_val) {
    const cv::FileNode node = fs[key];
    if (node.empty()) return default_val;
    T val{};
    node >> val;
    return val;
}

void CheckPositive(double v, const char* name) {
    if (!(v > 0.0)) {
        std::ostringstream oss;
        oss << "Config invariant violated: " << name << " must be > 0 (got " << v << ")";
        throw std::runtime_error(oss.str());
    }
}

} // namespace

SystemConfig SystemConfig::LoadFromYaml(const std::filesystem::path& yaml_path) {
    cv::FileStorage fs(yaml_path.string(), cv::FileStorage::READ);
    if (!fs.isOpened()) {
        throw std::runtime_error("Failed to open YAML config: " + yaml_path.string());
    }

    SystemConfig cfg;

    // 1. Camera & RGB-D
    cfg.camera.width            = ReadRequired<int>(fs, "Camera.width");
    cfg.camera.height           = ReadRequired<int>(fs, "Camera.height");
    cfg.camera.fps              = ReadOptional<float>(fs, "Camera.fps", 30.0f);
    cfg.camera.is_rgb           = ReadOptional<int>(fs, "Camera.RGB", 1) != 0;
    cfg.camera.fx               = ReadRequired<double>(fs, "Camera1.fx");
    cfg.camera.fy               = ReadRequired<double>(fs, "Camera1.fy");
    cfg.camera.cx               = ReadRequired<double>(fs, "Camera1.cx");
    cfg.camera.cy               = ReadRequired<double>(fs, "Camera1.cy");
    cfg.camera.dist_coeffs[0]   = ReadOptional<double>(fs, "Camera1.k1", 0.0);
    cfg.camera.dist_coeffs[1]   = ReadOptional<double>(fs, "Camera1.k2", 0.0);
    cfg.camera.dist_coeffs[2]   = ReadOptional<double>(fs, "Camera1.p1", 0.0);
    cfg.camera.dist_coeffs[3]   = ReadOptional<double>(fs, "Camera1.p2", 0.0);
    cfg.camera.dist_coeffs[4]   = ReadOptional<double>(fs, "Camera1.k3", 0.0);
    cfg.camera.depth_map_factor = ReadRequired<double>(fs, "RGBD.DepthMapFactor");
    cfg.camera.baseline_m       = ReadRequired<double>(fs, "Stereo.b");
    cfg.camera.th_depth_factor  = ReadRequired<double>(fs, "Stereo.ThDepth");
    cfg.camera.max_depth_m      = ReadOptional<double>(fs, "System.thFarPoints", 5.0);

    // 2. ORB Extractor
    cfg.orb.n_features   = ReadOptional<int>(fs, "ORBextractor.nFeatures", 1000);
    cfg.orb.scale_factor = ReadOptional<float>(fs, "ORBextractor.scaleFactor", 1.2f);
    cfg.orb.n_levels     = ReadOptional<int>(fs, "ORBextractor.nLevels", 8);
    cfg.orb.init_th_fast = ReadOptional<int>(fs, "ORBextractor.iniThFAST", 20);
    cfg.orb.min_th_fast  = ReadOptional<int>(fs, "ORBextractor.minThFAST", 7);

    // 3. Semantic Frontend (LibTorch)
    cfg.semantic.enabled        = ReadOptional<int>(fs, "Semantic.Enabled", 1) != 0;
    cfg.semantic.model_path     = ReadOptional<std::string>(fs, "Semantic.ModelPath", "");
    cfg.semantic.conf_threshold = ReadOptional<float>(fs, "Semantic.ConfThreshold", 0.25f);
    cfg.semantic.iou_threshold  = ReadOptional<float>(fs, "Semantic.IouThreshold", 0.50f);
    cfg.semantic.input_size     = ReadOptional<int>(fs, "Semantic.InputSize", 640);
    cfg.semantic.use_fp16       = ReadOptional<int>(fs, "Semantic.UseFP16", 1) != 0;

    // 4. Mapping Synchronous
    cfg.mapping.synchronous_local_mapping = ReadOptional<int>(fs, "Mapping.Synchronous", 0) != 0;

    // 5. Robust Pose Optimizer (Welsch-GNC + AnisoGN)
    auto& po = cfg.pose_optimizer;
    const std::string solver_str = ReadOptional<std::string>(fs, "PoseOpt.Solver", "robust_gnc");
    if (solver_str == "robust_gnc") {
        po.solver_type = PoseSolverType::RobustGnc;
    } else if (solver_str == "g2o") {
        po.solver_type = PoseSolverType::G2o;
    } else {
        throw std::runtime_error("Unknown PoseOpt.Solver='" + solver_str + "' (expected robust_gnc|g2o)");
    }

    po.annealing_steps = ReadOptional<int>(fs, "PoseOpt.AnnealingSteps", po.annealing_steps);
    po.annealing_decay_ratio = ReadOptional<double>(fs, "PoseOpt.AnnealingDecayRatio", po.annealing_decay_ratio);
    po.alpha_min           = ReadOptional<double>(fs, "PoseOpt.AlphaMin", po.alpha_min);
    po.zeta_point          = ReadOptional<double>(fs, "PoseOpt.ZetaPoint", po.zeta_point);
    po.chi2_min            = ReadOptional<double>(fs, "PoseOpt.Chi2Min", po.chi2_min);
    po.chi2_max            = ReadOptional<double>(fs, "PoseOpt.Chi2Max", po.chi2_max);
    po.convergence_tol     = ReadOptional<double>(fs, "PoseOpt.ConvergenceTol", po.convergence_tol);

    po.depth_noise_coeff   = ReadOptional<double>(fs, "PoseOpt.DepthNoiseCoeff", po.depth_noise_coeff);
    po.min_lateral_sigma_m = ReadOptional<double>(fs, "PoseOpt.MinLateralSigmaM", po.min_lateral_sigma_m);
    po.gn_iters            = ReadOptional<int>(fs, "PoseOpt.GnIters", po.gn_iters);
    po.gn_max_lm_retries   = ReadOptional<int>(fs, "PoseOpt.GnMaxLmRetries", po.gn_max_lm_retries);

    po.min_inliers         = ReadOptional<int>(fs, "PoseOpt.MinInliers", po.min_inliers);
    po.max_pose_jump_m     = ReadOptional<double>(fs, "PoseOpt.MaxPoseJumpM", po.max_pose_jump_m);
    po.trust_max_trans_m   = ReadOptional<double>(fs, "PoseOpt.TrustMaxTransM", po.trust_max_trans_m);
    po.trust_max_rot_deg   = ReadOptional<double>(fs, "PoseOpt.TrustMaxRotDeg", po.trust_max_rot_deg);

    po.hybrid_refine       = ReadOptional<int>(fs, "PoseOpt.HybridRefine", po.hybrid_refine ? 1 : 0) != 0;
    po.hybrid_max_jump_m   = ReadOptional<double>(fs, "PoseOpt.HybridMaxJumpM", po.hybrid_max_jump_m);
    po.hybrid_max_rot_deg  = ReadOptional<double>(fs, "PoseOpt.HybridMaxRotDeg", po.hybrid_max_rot_deg);
    po.ray_aligned_omega   = ReadOptional<int>(fs, "PoseOpt.RayAlignedOmega", po.ray_aligned_omega ? 1 : 0) != 0;

    // 6. Hygiene
    auto& hy = cfg.hygiene;
    hy.mask_dilation_radius = ReadOptional<int>(fs, "Hygiene.MaskDilationRadius", hy.mask_dilation_radius);

    hy.birth_gate_enabled = ReadOptional<int>(fs, "Hygiene.BirthGate", hy.birth_gate_enabled ? 1 : 0) != 0;
    hy.birth_gate_radius  = ReadOptional<int>(fs, "Hygiene.BirthGateRadius", hy.birth_gate_radius);
    hy.birth_gate_jump_m  = ReadOptional<double>(fs, "Hygiene.BirthGateJumpM", hy.birth_gate_jump_m);

    hy.dist_field_margin_enabled =
        ReadOptional<int>(fs, "Hygiene.DistFieldMargin", hy.dist_field_margin_enabled ? 1 : 0) != 0;
    hy.dist_field_alpha      = ReadOptional<float>(fs, "Hygiene.DistFieldAlpha", hy.dist_field_alpha);
    hy.dist_field_min_radius = ReadOptional<float>(fs, "Hygiene.DistFieldMinRadius", hy.dist_field_min_radius);
    hy.dist_field_max_radius = ReadOptional<float>(fs, "Hygiene.DistFieldMaxRadius", hy.dist_field_max_radius);
    hy.min_static_kps        = ReadOptional<int>(fs, "Hygiene.MinStaticKps", hy.min_static_kps);

    hy.freespace_gate_enabled =
        ReadOptional<int>(fs, "Hygiene.FreeSpaceGate", hy.freespace_gate_enabled ? 1 : 0) != 0;
    hy.freespace_max_depth_m   = ReadOptional<float>(fs, "Hygiene.FreeSpaceMaxDepthM", hy.freespace_max_depth_m);
    hy.freespace_min_conflicts = ReadOptional<int>(fs, "Hygiene.FreeSpaceMinConflicts", hy.freespace_min_conflicts);
    hy.freespace_conservative_3x3 =
        ReadOptional<int>(fs, "Hygiene.FreeSpaceConservative3x3", hy.freespace_conservative_3x3 ? 1 : 0) != 0;
    hy.freespace_local_cluster =
        ReadOptional<int>(fs, "Hygiene.FreeSpaceLocalCluster", hy.freespace_local_cluster ? 1 : 0) != 0;
    hy.freespace_physical_radius_m =
        ReadOptional<float>(fs, "Hygiene.FreeSpacePhysicalRadiusM", hy.freespace_physical_radius_m);
    hy.freespace_cluster_radius_px =
        ReadOptional<float>(fs, "Hygiene.FreeSpaceClusterRadiusPx", hy.freespace_cluster_radius_px);
    hy.freespace_cluster_min_neighbors =
        ReadOptional<int>(fs, "Hygiene.FreeSpaceClusterMinNeighbors", hy.freespace_cluster_min_neighbors);

    // 7. Loop Closing & DCS Controls
    auto& lc = cfg.loop_closing;
    lc.enabled            = ReadOptional<int>(fs, "LoopClosing.Enabled", lc.enabled ? 1 : 0) != 0;
    lc.persistent_loops   = ReadOptional<int>(fs, "LoopClosing.PersistentLoops", lc.persistent_loops ? 1 : 0) != 0;
    lc.use_dcs            = ReadOptional<int>(fs, "LoopClosing.UseDCS", lc.use_dcs ? 1 : 0) != 0;
    lc.dcs_phi            = ReadOptional<double>(fs, "LoopClosing.DcsPhi", lc.dcs_phi);
    lc.dcs_scale_rotation = ReadOptional<int>(fs, "LoopClosing.DcsScaleRotation", lc.dcs_scale_rotation ? 1 : 0) != 0;
    lc.dcs_rot_scale_m    = ReadOptional<double>(fs, "LoopClosing.DcsRotScaleM", lc.dcs_rot_scale_m);

    cfg.Validate();
    return cfg;
}

void SystemConfig::Validate() const {
    CheckPositive(camera.width, "camera.width");
    CheckPositive(camera.height, "camera.height");
    CheckPositive(camera.fx, "camera.fx");
    CheckPositive(camera.fy, "camera.fy");
    CheckPositive(camera.depth_map_factor, "camera.depth_map_factor");
    CheckPositive(camera.baseline_m, "camera.baseline_m");
    CheckPositive(orb.n_features, "orb.n_features");
    CheckPositive(orb.n_levels, "orb.n_levels");
    if (!(pose_optimizer.annealing_decay_ratio > 0.0 &&
          pose_optimizer.annealing_decay_ratio <= 1.0)) {
        throw std::runtime_error(
            "Config invariant violated: pose_optimizer.annealing_decay_ratio must be in (0, 1]");
    }
    if (hygiene.mask_dilation_radius < 0 || hygiene.birth_gate_radius < 0) {
        throw std::runtime_error("Config invariant violated: hygiene radius must be >= 0");
    }
    if (hygiene.dist_field_alpha < 0.0f || hygiene.dist_field_min_radius < 0.0f ||
        hygiene.dist_field_max_radius < hygiene.dist_field_min_radius) {
        throw std::runtime_error("Config invariant violated: invalid Hygiene.DistField* radius range");
    }
    if (hygiene.min_static_kps < 0) {
        throw std::runtime_error("Config invariant violated: hygiene.min_static_kps must be >= 0");
    }
    if (loop_closing.use_dcs) {
        CheckPositive(loop_closing.dcs_phi, "loop_closing.dcs_phi");
        if (loop_closing.dcs_scale_rotation) {
            CheckPositive(loop_closing.dcs_rot_scale_m, "loop_closing.dcs_rot_scale_m");
        }
    }
    CheckPositive(hygiene.birth_gate_jump_m, "hygiene.birth_gate_jump_m");
    CheckPositive(hygiene.freespace_physical_radius_m, "hygiene.freespace_physical_radius_m");
    CheckPositive(hygiene.freespace_cluster_radius_px, "hygiene.freespace_cluster_radius_px");
    if (hygiene.freespace_cluster_min_neighbors < 1) {
        throw std::runtime_error(
            "Config invariant violated: hygiene.freespace_cluster_min_neighbors must be >= 1");
    }
    CheckPositive(pose_optimizer.annealing_steps, "pose_optimizer.annealing_steps");
}

} // namespace ray_gate_slam