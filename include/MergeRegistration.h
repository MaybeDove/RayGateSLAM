#pragma once

#include <sophus/se3.hpp>

#include <cstdint>
#include <utility>
#include <vector>

namespace ray_gate_slam {

class KeyFrame;

struct MergeRegistrationConfig {
    float max_depth_m = 5.0f;         // 过滤过远高噪 RGB-D 深度
    int max_hamming_dist = 50;        // ORB 描述子最大汉明距离
    float ratio_thresh = 0.78f;       // Lowe 比率阈值
    int ransac_iters = 300;           // RANSAC 迭代次数
    float edge_len_tol_m = 0.12f;     // 3 点三角形边长刚体预检容差
    float min_inlier_dist_m = 0.05f;  // 最小 3D 内点距离容差
    float depth_rel_thresh = 0.03f;   // 随深度放宽的相对容差
    int min_inliers = 20;             // 通过几何验证的最小内点数
    float max_rmse_m = 0.08f;         // 精修后最大 3D RMSE
    std::uint32_t ransac_seed = 42;   // 固定种子保证完全确定性
};

struct MergeEstimateResult {
    bool valid = false;
    Sophus::SE3f T_dst_src;                         // P_dst = T_dst_src * P_src
    int inliers = 0;
    float rmse_m = 0.0f;
    std::vector<std::pair<int, int>> inlier_matches; // (curr_kp_idx, match_kp_idx)
};

// 求解将 curr_kf 所属子图(src)对齐到 match_kf 所属子图(dst)的 6-DoF SE(3) 变换
MergeEstimateResult EstimateMergeSE3(const KeyFrame& curr_kf,
                                     const KeyFrame& match_kf,
                                     const MergeRegistrationConfig& cfg = {});

} // namespace ray_gate_slam