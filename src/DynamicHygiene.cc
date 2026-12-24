#include "DynamicHygiene.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace ray_gate_slam {
namespace {

inline bool AnyNonZeroInBox(const cv::Mat& mask, int cx, int cy, int r) {
    const int y0 = std::max(0, cy - r);
    const int y1 = std::min(mask.rows - 1, cy + r);
    const int x0 = std::max(0, cx - r);
    const int x1 = std::min(mask.cols - 1, cx + r);
    for (int y = y0; y <= y1; ++y) {
        const auto* row = mask.ptr<std::uint8_t>(y);
        for (int x = x0; x <= x1; ++x) {
            if (row[x] != 0) return true;
        }
    }
    return false;
}

} // namespace

DynamicHygiene::BirthGate::BirthGate(const HygieneConfig& cfg,
                                     const cv::Mat& depth_m,
                                     const cv::Mat& raw_prior_mask,
                                     const cv::Mat& freespace_mask)
    : r_dilate_(std::max(0, cfg.mask_dilation_radius)),
      r_birth_(cfg.birth_gate_radius),
      max_jump_m_(static_cast<float>(cfg.birth_gate_jump_m)),
      depth_m_(depth_m) {
    if (!cfg.birth_gate_enabled || depth_m_.empty() || depth_m_.type() != CV_32FC1) {
        enabled_ = false;
        return;
    }
    enabled_ = true;
    rows_ = depth_m_.rows;
    cols_ = depth_m_.cols;

    if (!raw_prior_mask.empty() &&
        raw_prior_mask.size() == depth_m_.size() &&
        raw_prior_mask.type() == CV_8UC1) {
        raw_prior_mask_ = raw_prior_mask;
        has_prior_ = true;
    }
    if (!freespace_mask.empty() &&
        freespace_mask.size() == depth_m_.size() &&
        freespace_mask.type() == CV_8UC1) {
        freespace_mask_ = freespace_mask;
        has_fs_ = true;
    }
}

bool DynamicHygiene::BirthGate::Allows(const cv::Point2f& pt) const {
    if (!enabled_) return true;

    const int x = std::clamp(static_cast<int>(std::floor(pt.x)), 0, cols_ - 1);
    const int y = std::clamp(static_cast<int>(std::floor(pt.y)), 0, rows_ - 1);

    const float d0 = depth_m_.at<float>(y, x);
    if (!(d0 > 0.0f) || !std::isfinite(d0)) return false;

    // 无任何动态/遮挡掩膜时，有效深度点直接放行
    if (!has_prior_ && !has_fs_) return true;

    // 1. 内环检查：等价于 (Dilate(raw_prior, r_dilate_) | freespace)[y, x] != 0
    if (has_fs_ && freespace_mask_.at<std::uint8_t>(y, x) != 0) return false;
    if (has_prior_ && AnyNonZeroInBox(raw_prior_mask_, x, y, r_dilate_)) return false;

    if (r_birth_ <= 0) return true;

    // 2. 外环带检查：等价于 max_pool2d(dyn_body, r_birth_)[y, x] > 0
    //    纯静态安全区（不在动态边缘带内）直接放行，免扫深度邻域
    const bool in_halo =
        (has_fs_ && AnyNonZeroInBox(freespace_mask_, x, y, r_birth_)) ||
        (has_prior_ && AnyNonZeroInBox(raw_prior_mask_, x, y, r_dilate_ + r_birth_));
    if (!in_halo) return true;

    // 3. 仅对落在动态边缘带内的候选点检验局部深度极差（带早退）
    const int y0 = std::max(0, y - r_birth_);
    const int y1 = std::min(rows_ - 1, y + r_birth_);
    const int x0 = std::max(0, x - r_birth_);
    const int x1 = std::min(cols_ - 1, x + r_birth_);

    float d_min = d0;
    float d_max = d0;
    for (int yy = y0; yy <= y1; ++yy) {
        const float* row = depth_m_.ptr<float>(yy);
        for (int xx = x0; xx <= x1; ++xx) {
            const float d = row[xx];
            if (d > 0.0f && std::isfinite(d)) {
                if (d < d_min) d_min = d;
                if (d > d_max) d_max = d;
                if ((d_max - d_min) > max_jump_m_) return false;
            }
        }
    }
    return true;
}

DynamicHygiene::BirthGate DynamicHygiene::MakeBirthGate(
    const cv::Mat& depth_m,
    const cv::Mat& raw_prior_mask,
    const cv::Mat& freespace_mask) const {
    return BirthGate(cfg_, depth_m, raw_prior_mask, freespace_mask);
}

std::vector<std::size_t> DynamicHygiene::SelectStaticKeyPointIndices(
    const cv::Mat& raw_prior_mask,
    const std::vector<float>& scale_factors,
    const std::vector<cv::KeyPoint>& keypoints) const {
    cv::Mat static_bin;
    cv::compare(raw_prior_mask, 0, static_bin, cv::CMP_EQ);

    std::vector<std::size_t> selected_idx;
    selected_idx.reserve(keypoints.size());

    const int total_pixels = static_bin.rows * static_bin.cols;
    if (cv::countNonZero(static_bin) == total_pixels) {
        for (std::size_t i = 0; i < keypoints.size(); ++i) selected_idx.push_back(i);
        return selected_idx;
    }

    const int max_x = static_bin.cols - 1;
    const int max_y = static_bin.rows - 1;

    if (!cfg_.dist_field_margin_enabled) {
        for (std::size_t i = 0; i < keypoints.size(); ++i) {
            const int x = std::clamp(static_cast<int>(std::floor(keypoints[i].pt.x)), 0, max_x);
            const int y = std::clamp(static_cast<int>(std::floor(keypoints[i].pt.y)), 0, max_y);
            if (static_bin.at<std::uint8_t>(y, x) != 0) {
                selected_idx.push_back(i);
            }
        }
        return selected_idx;
    }

    cv::Mat dist_map;
    cv::distanceTransform(static_bin, dist_map, cv::DIST_L2, cv::DIST_MASK_PRECISE);

    constexpr float kBasePatchRadius = 15.0f;
    const std::size_t min_static_kps = static_cast<std::size_t>(std::max(0, cfg_.min_static_kps));

    struct MarginCandidate {
        float margin;
        std::size_t idx;
    };
    std::vector<MarginCandidate> border_cands;
    border_cands.reserve(keypoints.size() / 4);

    for (std::size_t i = 0; i < keypoints.size(); ++i) {
        const auto& kp = keypoints[i];
        const int x = std::clamp(static_cast<int>(std::floor(kp.pt.x)), 0, max_x);
        const int y = std::clamp(static_cast<int>(std::floor(kp.pt.y)), 0, max_y);

        const float d = dist_map.at<float>(y, x);
        if (d <= 0.0f) continue;

        const int oct = std::clamp(kp.octave, 0, static_cast<int>(scale_factors.size()) - 1);
        const float r_req = std::clamp(cfg_.dist_field_alpha * kBasePatchRadius * scale_factors[oct],
                                       cfg_.dist_field_min_radius, cfg_.dist_field_max_radius);
        const float margin = (r_req > 1e-6f) ? (d / r_req) : 1.0f;

        if (margin >= 1.0f) {
            selected_idx.push_back(i);
        } else {
            border_cands.push_back({margin, i});
        }
    }

    if (selected_idx.size() < min_static_kps && !border_cands.empty()) {
        const std::size_t need = std::min(min_static_kps - selected_idx.size(), border_cands.size());
        auto nth = border_cands.begin() + static_cast<std::ptrdiff_t>(need);
        std::nth_element(border_cands.begin(), nth, border_cands.end(),
                         [](const MarginCandidate& a, const MarginCandidate& b) {
                             return a.margin > b.margin;
                         });
        for (std::size_t k = 0; k < need; ++k) {
            selected_idx.push_back(border_cands[k].idx);
        }
    }
    return selected_idx;
}

bool DynamicHygiene::CheckFreeSpaceConflict(
    float proj_u, float proj_v, float proj_depth,
    const cv::Mat& depth_m,
    std::vector<FreeSpaceConflict>& out_close_conflicts) const {
    if (!cfg_.freespace_gate_enabled || depth_m.empty() || depth_m.type() != CV_32F) {
        return false;
    }

    const int u = std::clamp(static_cast<int>(std::lround(proj_u)), 0, depth_m.cols - 1);
    const int v = std::clamp(static_cast<int>(std::lround(proj_v)), 0, depth_m.rows - 1);
    const float conflict_th = std::max(0.25f, 0.12f * proj_depth);

    float z_check = 0.0f;
    if (!cfg_.freespace_conservative_3x3) {
        // 基线单像素采样（A/B 严格对照口径）
        const float z_obs = depth_m.at<float>(v, u);
        if (!(z_obs > 0.1f) || !std::isfinite(z_obs)) return false;
        z_check = z_obs;
    } else {
        // FS-C3: Dynablox 风格 3x3 保守邻域采样（取最大有效深度，要求至少半数像素有效）
        const int y0 = std::max(0, v - 1);
        const int y1 = std::min(depth_m.rows - 1, v + 1);
        const int x0 = std::max(0, u - 1);
        const int x1 = std::min(depth_m.cols - 1, u + 1);

        int total_cells = 0;
        int valid_cells = 0;
        float z_max = 0.0f;

        for (int yy = y0; yy <= y1; ++yy) {
            const float* row = depth_m.ptr<float>(yy);
            for (int xx = x0; xx <= x1; ++xx) {
                ++total_cells;
                const float d = row[xx];
                if (d > 0.1f && std::isfinite(d)) {
                    ++valid_cells;
                    if (d > z_max) z_max = d;
                }
            }
        }
        // 深度空洞边缘有效像素不足，或邻域内最大深度仍未显著近于地图点 -> 不判冲突
        if (valid_cells * 2 < total_cells || !(z_max > 0.1f)) {
            return false;
        }
        z_check = z_max;
    }

    if ((proj_depth - z_check) > conflict_th) {
        if (z_check < cfg_.freespace_max_depth_m) {
            out_close_conflicts.push_back({u, v, z_check});
        }
        return true;
    }
    return false;
}

cv::Mat DynamicHygiene::BuildFreeSpaceMask(
    const std::vector<FreeSpaceConflict>& close_conflicts,
    cv::Size img_size,
    float fx) const {
    if (!cfg_.freespace_gate_enabled || close_conflicts.empty()) {
        return {};
    }

    if (!cfg_.freespace_local_cluster) {
        // 基线全局计数断崖模式（A/B 严格对照口径）
        const std::size_t min_cnt =
            static_cast<std::size_t>(std::max(1, cfg_.freespace_min_conflicts));
        if (close_conflicts.size() < min_cnt) {
            return {};
        }
        cv::Mat mask = cv::Mat::zeros(img_size, CV_8UC1);
        for (const auto& c : close_conflicts) {
            const int radius = std::clamp(static_cast<int>(18.0f / c.z_obs), 12, 32);
            cv::circle(mask, cv::Point2i(c.u, c.v), radius, cv::Scalar(1), cv::FILLED);
        }
        return mask;
    }

    // FS-CL: 2.5D 空间局部聚类门控 + 焦距归一化物理半径
    const int min_neighbors = std::max(1, cfg_.freespace_cluster_min_neighbors);
    const std::size_t n = close_conflicts.size();
    if (n <= static_cast<std::size_t>(min_neighbors)) {
        return {};
    }

    const float r_cluster2 = cfg_.freespace_cluster_radius_px * cfg_.freespace_cluster_radius_px;
    constexpr float kMaxDepthDiffM = 0.30f;
    const float safe_fx = (fx > 1.0f) ? fx : 535.4f;
    const float focal_phys_px = safe_fx * cfg_.freespace_physical_radius_m;

    cv::Mat mask;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& ci = close_conflicts[i];
        int neighbors = 0;

        for (std::size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const auto& cj = close_conflicts[j];
            if (std::abs(ci.z_obs - cj.z_obs) > kMaxDepthDiffM) continue;

            const float du = static_cast<float>(ci.u - cj.u);
            const float dv = static_cast<float>(ci.v - cj.v);
            if ((du * du + dv * dv) <= r_cluster2) {
                if (++neighbors >= min_neighbors) break;
            }
        }

        if (neighbors >= min_neighbors) {
            if (mask.empty()) {
                mask = cv::Mat::zeros(img_size, CV_8UC1);
            }
            const int radius = std::clamp(
                static_cast<int>(std::lround(focal_phys_px / ci.z_obs)), 12, 32);
            cv::circle(mask, cv::Point2i(ci.u, ci.v), radius, cv::Scalar(1), cv::FILLED);
        }
    }
    return mask;
}

} // namespace ray_gate_slam