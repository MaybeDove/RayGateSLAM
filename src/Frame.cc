#include "Frame.h"

#include <algorithm>
#include <cmath>

namespace ray_gate_slam {

std::atomic<std::uint64_t> Frame::next_id_{0};

Frame::Frame(double timestamp,
             const CameraConfig& camera,
             const OrbConfig& orb,
             std::vector<cv::KeyPoint> keypoints,
             std::vector<OrbDescriptor> descriptors,
             const cv::Mat& depth_m,
             std::vector<float> scale_factors,
             std::vector<float> inv_level_sigma2)
    : id_(next_id_.fetch_add(1, std::memory_order_relaxed)),
      timestamp_(timestamp),
      camera_(camera),
      orb_(orb),
      keypoints_(std::move(keypoints)),
      descriptors_(std::move(descriptors)),
      scale_factors_(std::move(scale_factors)),
      inv_level_sigma2_(std::move(inv_level_sigma2)),
      log_scale_factor_(std::log(orb_.scale_factor)),
      map_points_(keypoints_.size()),
      outliers_(keypoints_.size(), 0) {
    ExtractDepths(depth_m);
    BuildSpatialGrid();
}

void Frame::SetPose(const Sophus::SE3f& T_cw) {
    T_cw_ = T_cw;
    T_wc_ = T_cw.inverse();
    has_pose_ = true;
}

void Frame::ExtractDepths(const cv::Mat& depth_m) {
    depths_.assign(keypoints_.size(), -1.0f);
    if (depth_m.empty()) return;

    const int rows = depth_m.rows;
    const int cols = depth_m.cols;
    for (std::size_t i = 0; i < keypoints_.size(); ++i) {
        const int u = static_cast<int>(std::lround(keypoints_[i].pt.x));
        const int v = static_cast<int>(std::lround(keypoints_[i].pt.y));
        if (u < 0 || u >= cols || v < 0 || v >= rows) continue;
        const float d = depth_m.at<float>(v, u);
        if (d > 0.0f && std::isfinite(d)) {
            depths_[i] = d;
        }
    }
}

void Frame::BuildSpatialGrid() {
    grid_w_inv_ = static_cast<float>(kGridCols) / static_cast<float>(camera_.width);
    grid_h_inv_ = static_cast<float>(kGridRows) / static_cast<float>(camera_.height);
    for (std::size_t i = 0; i < keypoints_.size(); ++i) {
        const int gx = std::clamp(static_cast<int>(keypoints_[i].pt.x * grid_w_inv_), 0, kGridCols - 1);
        const int gy = std::clamp(static_cast<int>(keypoints_[i].pt.y * grid_h_inv_), 0, kGridRows - 1);
        grid_cells_[gx][gy].push_back(static_cast<int>(i));
    }
}

std::optional<FrustumProjection> Frame::ProjectToFrustum(const MapPoint& mp,
                                                         float viewing_cos_limit) const {
    if (!has_pose_ || mp.IsBad()) return std::nullopt;

    const MapPointGeometrySnapshot geom = mp.GetGeometrySnapshot();
    const Eigen::Vector3f Pc = T_cw_ * geom.world_pos;
    if (Pc.z() <= 0.0f) return std::nullopt;

    const float inv_z = 1.0f / Pc.z();
    const float u = static_cast<float>(camera_.fx) * Pc.x() * inv_z + static_cast<float>(camera_.cx);
    const float v = static_cast<float>(camera_.fy) * Pc.y() * inv_z + static_cast<float>(camera_.cy);
    if (u < 0.0f || u >= static_cast<float>(camera_.width) ||
        v < 0.0f || v >= static_cast<float>(camera_.height)) {
        return std::nullopt;
    }

    const Eigen::Vector3f PO = geom.world_pos - T_wc_.translation();
    const float dist = PO.norm();
    if (dist < geom.MinDistanceInvariance() || dist > geom.MaxDistanceInvariance()) {
        return std::nullopt;
    }

    const float view_cos = PO.dot(geom.normal_vector) / std::max(dist, 1e-6f);
    if (view_cos < viewing_cos_limit) return std::nullopt;

    FrustumProjection proj;
    proj.u = u;
    proj.v = v;
    proj.depth = Pc.z();
    proj.view_cos = view_cos;
    proj.predicted_level = geom.PredictScale(dist, log_scale_factor_, orb_.n_levels);
    return proj;
}

std::vector<int> Frame::GetFeaturesInArea(float x, float y, float radius,
                                          int min_level, int max_level) const {
    std::vector<int> indices;
    const int min_x = std::max(0, static_cast<int>(std::floor((x - radius) * grid_w_inv_)));
    const int max_x = std::min(kGridCols - 1, static_cast<int>(std::ceil((x + radius) * grid_w_inv_)));
    const int min_y = std::max(0, static_cast<int>(std::floor((y - radius) * grid_h_inv_)));
    const int max_y = std::min(kGridRows - 1, static_cast<int>(std::ceil((y + radius) * grid_h_inv_)));
    if (min_x > max_x || min_y > max_y) return indices;

    const bool check_levels = (min_level >= 0) || (max_level >= 0);
    for (int gx = min_x; gx <= max_x; ++gx) {
        for (int gy = min_y; gy <= max_y; ++gy) {
            const auto& cell = grid_cells_[gx][gy];
            for (int idx : cell) {
                const auto& kp = keypoints_[idx];
                if (check_levels) {
                    if (min_level >= 0 && kp.octave < min_level) continue;
                    if (max_level >= 0 && kp.octave > max_level) continue;
                }
                if (std::abs(kp.pt.x - x) < radius && std::abs(kp.pt.y - y) < radius) {
                    indices.push_back(idx);
                }
            }
        }
    }
    return indices;
}

bool Frame::UnprojectPoint(int kp_idx, Eigen::Vector3f& world_pt) const {
    if (!has_pose_ || kp_idx < 0 || static_cast<std::size_t>(kp_idx) >= depths_.size()) return false;
    const float z = depths_[kp_idx];
    if (!(z > 0.0f)) return false;
    const float x = (keypoints_[kp_idx].pt.x - static_cast<float>(camera_.cx)) * z / static_cast<float>(camera_.fx);
    const float y = (keypoints_[kp_idx].pt.y - static_cast<float>(camera_.cy)) * z / static_cast<float>(camera_.fy);
    world_pt = T_wc_ * Eigen::Vector3f(x, y, z);
    return true;
}

KeyFrameData Frame::ToKeyFrameData() const {
    KeyFrameData data;
    data.frame_id         = id_;
    data.timestamp        = timestamp_;
    data.T_cw             = T_cw_;
    data.camera           = camera_;
    data.orb              = orb_;
    data.keypoints        = keypoints_;
    data.depths           = depths_;
    data.descriptors      = descriptors_;
    data.scale_factors    = scale_factors_;
    data.inv_level_sigma2 = inv_level_sigma2_;
    data.map_points       = map_points_;
    return data;
}

} // namespace ray_gate_slam