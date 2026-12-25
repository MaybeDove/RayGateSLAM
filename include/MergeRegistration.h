#pragma once

#include <sophus/se3.hpp>

#include <cstdint>
#include <utility>
#include <vector>

namespace ray_gate_slam {

class KeyFrame;

struct MergeRegistrationConfig {
    float max_depth_m = 5.0f;
    int max_hamming_dist = 50;
    float ratio_thresh = 0.78f;
    int ransac_iters = 300;
    float edge_len_tol_m = 0.12f;
    float min_inlier_dist_m = 0.05f;
    float depth_rel_thresh = 0.03f;
    int min_inliers = 20;
    float max_rmse_m = 0.08f;
    std::uint32_t ransac_seed = 42;
};

struct MergeEstimateResult {
    bool valid = false;
    Sophus::SE3f T_dst_src;
    int inliers = 0;
    float rmse_m = 0.0f;
    std::vector<std::pair<int, int>> inlier_matches;
};

MergeEstimateResult EstimateMergeSE3(const KeyFrame& curr_kf,
                                     const KeyFrame& match_kf,
                                     const MergeRegistrationConfig& cfg = {});

} // namespace ray_gate_slam