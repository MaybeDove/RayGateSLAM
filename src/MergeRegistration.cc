#include "MergeRegistration.h"

#include "KeyFrame.h"
#include "MapPoint.h"

#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace ray_gate_slam {
namespace {

struct ValidFeature3D {
    int kp_idx = -1;
    Eigen::Vector3f p_world;
    float depth_m = 0.0f;
};

// 提取关键帧中具有可靠 3D 坐标的特征点（优先使用已有有效 MapPoint，缺失时用 RGB-D 深度反投影）
std::vector<ValidFeature3D> ExtractValid3DFeatures(const KeyFrame& kf, float max_depth_m) {
    const auto mps = kf.GetMapPointMatches();
    const auto& depths = kf.Depths();
    const auto& descs = kf.Descriptors();
    const Sophus::SE3f T_cw = kf.GetPose();

    const std::size_t n = descs.size();
    std::vector<ValidFeature3D> out;
    out.reserve(n);

    for (std::size_t i = 0; i < n; ++i) {
        Eigen::Vector3f p_w;
        float z = 0.0f;

        if (i < mps.size() && mps[i] && !mps[i]->IsBad()) {
            p_w = mps[i]->GetWorldPos();
            z = (T_cw * p_w).z();
        } else if (i < depths.size() && depths[i] > 0.1f && depths[i] < max_depth_m) {
            if (!kf.UnprojectPoint(static_cast<int>(i), p_w)) continue;
            z = depths[i];
        } else {
            continue;
        }

        if (z > 0.1f && z < max_depth_m && p_w.allFinite()) {
            out.push_back({static_cast<int>(i), p_w, z});
        }
    }
    return out;
}

struct Corr3D {
    int curr_kp_idx = -1;
    int match_kp_idx = -1;
    Eigen::Vector3f p_src;
    Eigen::Vector3f p_dst;
    float max_z = 0.0f;
};

// 硬件 POPCNT 描述子匹配：Lowe 比率检验 + 双向互为最近邻
std::vector<Corr3D> MatchFeaturesMutual(const KeyFrame& curr_kf,
                                        const KeyFrame& match_kf,
                                        const std::vector<ValidFeature3D>& feats_curr,
                                        const std::vector<ValidFeature3D>& feats_match,
                                        const MergeRegistrationConfig& cfg) {
    const std::size_t m = feats_curr.size();
    const std::size_t n = feats_match.size();
    if (m < 3 || n < 3) return {};

    const auto& descs_curr  = curr_kf.Descriptors();
    const auto& descs_match = match_kf.Descriptors();

    std::vector<int> best_j_for_i(m, -1);
    std::vector<int> best_i_for_j(n, -1);
    std::vector<int> best_d_for_j(n, std::numeric_limits<int>::max());

    for (std::size_t i = 0; i < m; ++i) {
        int best1 = std::numeric_limits<int>::max();
        int best2 = std::numeric_limits<int>::max();
        int best_j = -1;
        const auto& da = descs_curr[feats_curr[i].kp_idx];

        for (std::size_t j = 0; j < n; ++j) {
            const int d = MapPoint::HammingDistance(da, descs_match[feats_match[j].kp_idx]);
            if (d < best1) {
                best2 = best1;
                best1 = d;
                best_j = static_cast<int>(j);
            } else if (d < best2) {
                best2 = d;
            }
            if (d < best_d_for_j[j]) {
                best_d_for_j[j] = d;
                best_i_for_j[j] = static_cast<int>(i);
            }
        }

        if (best_j >= 0 && best1 <= cfg.max_hamming_dist &&
            static_cast<float>(best1) < cfg.ratio_thresh * static_cast<float>(best2)) {
            best_j_for_i[i] = best_j;
        }
    }

    std::vector<Corr3D> corrs;
    corrs.reserve(std::min(m, n));
    for (std::size_t i = 0; i < m; ++i) {
        const int j = best_j_for_i[i];
        if (j >= 0 && best_i_for_j[j] == static_cast<int>(i)) {
            corrs.push_back({
                feats_curr[i].kp_idx,
                feats_match[j].kp_idx,
                feats_curr[i].p_world,
                feats_match[j].p_world,
                std::max(feats_curr[i].depth_m, feats_match[j].depth_m)
            });
        }
    }
    return corrs;
}

// Kabsch / Umeyama 6-DoF SE(3) 闭式解（内部双精度保证 SVD 数值稳定）
bool SolveKabschSE3(const std::vector<Corr3D>& corrs,
                    const std::vector<std::size_t>& indices,
                    Sophus::SE3f& T_dst_src_out) {
    const std::size_t k = indices.size();
    if (k < 3) return false;

    Eigen::Vector3d mean_src = Eigen::Vector3d::Zero();
    Eigen::Vector3d mean_dst = Eigen::Vector3d::Zero();
    for (std::size_t idx : indices) {
        mean_src += corrs[idx].p_src.cast<double>();
        mean_dst += corrs[idx].p_dst.cast<double>();
    }
    mean_src /= static_cast<double>(k);
    mean_dst /= static_cast<double>(k);

    Eigen::Matrix3d W = Eigen::Matrix3d::Zero();
    for (std::size_t idx : indices) {
        const Eigen::Vector3d ps = corrs[idx].p_src.cast<double>() - mean_src;
        const Eigen::Vector3d pd = corrs[idx].p_dst.cast<double>() - mean_dst;
        W += pd * ps.transpose();
    }

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(W, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix3d U = svd.matrixU();
    const Eigen::Matrix3d V = svd.matrixV();

    Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
    if ((U * V.transpose()).determinant() < 0.0) {
        S(2, 2) = -1.0;  // 消除镜像反射，强制 R ∈ SO(3)
    }

    const Eigen::Matrix3d R = U * S * V.transpose();
    const Eigen::Vector3d t = mean_dst - R * mean_src;
    if (!R.allFinite() || !t.allFinite()) return false;

    Eigen::Quaternionf q(R.cast<float>());
    q.normalize();
    T_dst_src_out = Sophus::SE3f(q, t.cast<float>());
    return true;
}

bool CheckRigidTriangle(const Corr3D& c0, const Corr3D& c1, const Corr3D& c2, float tol_m) {
    // 1. 排除共线退化三角形
    const Eigen::Vector3f e01_s = c1.p_src - c0.p_src;
    const Eigen::Vector3f e02_s = c2.p_src - c0.p_src;
    if (e01_s.cross(e02_s).norm() < 1e-3f) return false;

    // 2. 刚体边长不变性预检（在 SVD 前极速剔除明显外点三元组）
    const float d01_s = e01_s.norm();
    const float d02_s = e02_s.norm();
    const float d12_s = (c2.p_src - c1.p_src).norm();

    const float d01_d = (c1.p_dst - c0.p_dst).norm();
    const float d02_d = (c2.p_dst - c0.p_dst).norm();
    const float d12_d = (c2.p_dst - c1.p_dst).norm();

    return std::abs(d01_s - d01_d) <= tol_m &&
           std::abs(d02_s - d02_d) <= tol_m &&
           std::abs(d12_s - d12_d) <= tol_m;
}

std::vector<std::size_t> CollectInliers(const std::vector<Corr3D>& corrs,
                                        const Sophus::SE3f& T_dst_src,
                                        const MergeRegistrationConfig& cfg,
                                        float& rmse_out) {
    std::vector<std::size_t> inliers;
    inliers.reserve(corrs.size());
    double sq_err_sum = 0.0;

    for (std::size_t i = 0; i < corrs.size(); ++i) {
        const float err = (T_dst_src * corrs[i].p_src - corrs[i].p_dst).norm();
        const float thresh = std::max(cfg.min_inlier_dist_m, cfg.depth_rel_thresh * corrs[i].max_z);
        if (err <= thresh) {
            inliers.push_back(i);
            sq_err_sum += static_cast<double>(err) * static_cast<double>(err);
        }
    }

    rmse_out = inliers.empty()
                   ? std::numeric_limits<float>::infinity()
                   : static_cast<float>(std::sqrt(sq_err_sum / static_cast<double>(inliers.size())));
    return inliers;
}

} // namespace

MergeEstimateResult EstimateMergeSE3(const KeyFrame& curr_kf,
                                     const KeyFrame& match_kf,
                                     const MergeRegistrationConfig& cfg) {
    MergeEstimateResult result;

    const auto feats_curr  = ExtractValid3DFeatures(curr_kf, cfg.max_depth_m);
    const auto feats_match = ExtractValid3DFeatures(match_kf, cfg.max_depth_m);
    const auto corrs = MatchFeaturesMutual(curr_kf, match_kf, feats_curr, feats_match, cfg);
    if (static_cast<int>(corrs.size()) < cfg.min_inliers) {
        return result;
    }

    std::mt19937 rng(cfg.ransac_seed);
    std::uniform_int_distribution<std::size_t> dist(0, corrs.size() - 1);

    std::vector<std::size_t> best_inliers;
    float best_rmse = std::numeric_limits<float>::infinity();
    Sophus::SE3f best_T;

    std::vector<std::size_t> sample(3);
    for (int iter = 0; iter < cfg.ransac_iters; ++iter) {
        const std::size_t i0 = dist(rng);
        const std::size_t i1 = dist(rng);
        const std::size_t i2 = dist(rng);
        if (i0 == i1 || i1 == i2 || i0 == i2) continue;

        if (!CheckRigidTriangle(corrs[i0], corrs[i1], corrs[i2], cfg.edge_len_tol_m)) continue;

        sample[0] = i0;
        sample[1] = i1;
        sample[2] = i2;

        Sophus::SE3f T_cand;
        if (!SolveKabschSE3(corrs, sample, T_cand)) continue;

        float cand_rmse = 0.0f;
        auto inliers = CollectInliers(corrs, T_cand, cfg, cand_rmse);
        if (inliers.size() > best_inliers.size() ||
            (inliers.size() == best_inliers.size() && cand_rmse < best_rmse)) {
            best_inliers = std::move(inliers);
            best_rmse = cand_rmse;
            best_T = T_cand;
        }
    }

    if (static_cast<int>(best_inliers.size()) < cfg.min_inliers) {
        return result;
    }

    // 两轮全内点 Kabsch 精修
    Sophus::SE3f refined_T = best_T;
    std::vector<std::size_t> refined_inliers = std::move(best_inliers);
    float refined_rmse = best_rmse;

    for (int pass = 0; pass < 2; ++pass) {
        if (!SolveKabschSE3(corrs, refined_inliers, refined_T)) return result;
        refined_inliers = CollectInliers(corrs, refined_T, cfg, refined_rmse);
        if (static_cast<int>(refined_inliers.size()) < cfg.min_inliers) return result;
    }

    if (refined_rmse > cfg.max_rmse_m) {
        return result;
    }

    result.valid = true;
    result.T_dst_src = refined_T;
    result.inliers = static_cast<int>(refined_inliers.size());
    result.rmse_m = refined_rmse;
    result.inlier_matches.reserve(refined_inliers.size());
    for (std::size_t idx : refined_inliers) {
        result.inlier_matches.emplace_back(corrs[idx].curr_kp_idx, corrs[idx].match_kp_idx);
    }
    return result;
}

} // namespace ray_gate_slam