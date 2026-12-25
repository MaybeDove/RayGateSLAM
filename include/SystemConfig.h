#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <string>

namespace ray_gate_slam {

struct CameraConfig {
    int width  = 640;
    int height = 480;
    float fps  = 30.0f;
    bool is_rgb = true;

    double fx = 535.4;
    double fy = 539.2;
    double cx = 320.1;
    double cy = 247.6;
    std::array<double, 5> dist_coeffs{0.0, 0.0, 0.0, 0.0, 0.0};

    double depth_map_factor = 5000.0;
    double baseline_m       = 0.075;
    double th_depth_factor  = 40.0;
    double max_depth_m      = 5.0;

    double bf() const noexcept { return baseline_m * fx; }
    double th_depth_m() const noexcept { return baseline_m * th_depth_factor; }
};

struct OrbConfig {
    int n_features     = 1000;
    float scale_factor = 1.2f;
    int n_levels       = 8;
    int init_th_fast   = 20;
    int min_th_fast    = 7;
};

struct SemanticConfig {
    std::string model_path;
    bool enabled              = true;
    float conf_threshold      = 0.25f;
    float iou_threshold       = 0.50f;
    int input_size            = 640;
    bool use_fp16             = true;
};

struct MappingConfig {
    bool synchronous_local_mapping = false;
};

enum class PoseSolverType { RobustGnc, G2o };

struct RobustPoseConfig {
    int annealing_steps          = 15;
    double annealing_decay_ratio = 0.1;
    double alpha_min             = 0.25;
    double zeta_point            = 0.40;
    double chi2_min              = 4.642;
    double chi2_max              = 16.27;
    double convergence_tol       = 1e-4;
    double depth_noise_coeff     = 0.0025;
    double min_lateral_sigma_m   = 1e-3;
    int gn_iters                 = 2;
    int gn_max_lm_retries        = 3;
    int min_inliers              = 10;
    double max_pose_jump_m       = 0.50;
    double trust_max_trans_m     = 0.20;
    double trust_max_rot_deg     = 5.0;
    bool hybrid_refine           = true;
    double hybrid_max_jump_m     = 0.05;
    double hybrid_max_rot_deg    = 2.0;
    PoseSolverType solver_type   = PoseSolverType::RobustGnc;
    bool ray_aligned_omega       = true;
};

struct LoopClosingConfig {
    bool   enabled             = true;
    bool   persistent_loops    = true;
    bool   use_dcs             = true;
    double dcs_phi             = 0.05;
    bool   dcs_scale_rotation  = true;
    double dcs_rot_scale_m     = 1.5;
};

struct HygieneConfig {
    bool  dist_field_margin_enabled = true;
    float dist_field_alpha          = 0.4f;
    float dist_field_min_radius     = 4.0f;
    float dist_field_max_radius     = 18.0f;
    int   min_static_kps            = 150;

    bool  freespace_gate_enabled          = true;
    float freespace_max_depth_m           = 2.5f;
    int   freespace_min_conflicts         = 15;
    bool  freespace_conservative_3x3      = true;
    bool  freespace_local_cluster         = true;
    float freespace_physical_radius_m     = 0.05f;
    float freespace_cluster_radius_px     = 45.0f;
    int   freespace_cluster_min_neighbors = 3;

    bool   birth_gate_enabled = true;
    int    birth_gate_radius  = 3;
    double birth_gate_jump_m  = 0.10;

    int mask_dilation_radius  = 3;
};

struct SystemConfig {
    CameraConfig camera;
    OrbConfig orb;
    SemanticConfig semantic;
    MappingConfig mapping;
    RobustPoseConfig pose_optimizer;
    LoopClosingConfig loop_closing;
    HygieneConfig hygiene;

    static SystemConfig LoadFromYaml(const std::filesystem::path& yaml_path);

    void Validate() const;
};

} // namespace ray_gate_slam