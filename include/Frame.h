#pragma once

#include "KeyFrame.h"
#include "MapPoint.h"
#include "SystemConfig.h"

#include <Eigen/Core>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ray_gate_slam {

// 纯值语义投影结果：彻底替代原版污染 MapPoint 的 mTrackProjX/Y 等字段
struct FrustumProjection {
    float u = 0.0f;
    float v = 0.0f;
    float depth = 0.0f;
    float view_cos = 0.0f;
    int predicted_level = 0;
};

class Frame {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Frame() = default;
    Frame(double timestamp,
          const CameraConfig& camera,
          const OrbConfig& orb,
          std::vector<cv::KeyPoint> keypoints,
          std::vector<OrbDescriptor> descriptors,
          const cv::Mat& depth_m,
          std::vector<float> scale_factors,
          std::vector<float> inv_level_sigma2);

    // 位姿管理
    void SetPose(const Sophus::SE3f& T_cw);
    bool HasPose() const noexcept { return has_pose_; }
    const Sophus::SE3f& Pose() const noexcept { return T_cw_; }
    Sophus::SE3f PoseInverse() const noexcept { return T_wc_; }
    const Eigen::Vector3f& CameraCenter() const noexcept { return T_wc_.translation(); }

    // 零副作用视锥投影（单点）
    std::optional<FrustumProjection> ProjectToFrustum(const MapPoint& mp,
                                                      float viewing_cos_limit) const;

    // 空间网格特征检索（支持尺度区间过滤，零拷贝 cell 引用）
    std::vector<int> GetFeaturesInArea(float x, float y, float radius,
                                       int min_level = -1, int max_level = -1) const;

    // 反投影单个特征点至世界坐标系
    bool UnprojectPoint(int kp_idx, Eigen::Vector3f& world_pt) const;

    // 打包为 KeyFrameData，无缝对接候选 2 的 KeyFrame 构造
    KeyFrameData ToKeyFrameData() const;

    // 基础访问器
    std::uint64_t Id() const noexcept { return id_; }
    double Timestamp() const noexcept { return timestamp_; }
    std::size_t NumKeyPoints() const noexcept { return keypoints_.size(); }

    const CameraConfig& Camera() const noexcept { return camera_; }
    const std::vector<cv::KeyPoint>& KeyPoints() const noexcept { return keypoints_; }
    const std::vector<float>& Depths() const noexcept { return depths_; }
    const std::vector<OrbDescriptor>& Descriptors() const noexcept { return descriptors_; }
    const std::vector<float>& ScaleFactors() const noexcept { return scale_factors_; }
    const std::vector<float>& InvLevelSigma2() const noexcept { return inv_level_sigma2_; }
      
    std::vector<std::shared_ptr<MapPoint>>& MapPoints() noexcept { return map_points_; }
    const std::vector<std::shared_ptr<MapPoint>>& MapPoints() const noexcept { return map_points_; }
    std::vector<std::uint8_t>& Outliers() noexcept { return outliers_; }
    const std::vector<std::uint8_t>& Outliers() const noexcept { return outliers_; }

private:
    void ExtractDepths(const cv::Mat& depth_m);
    void BuildSpatialGrid();

    static constexpr int kGridCols = 64;
    static constexpr int kGridRows = 48;
    static std::atomic<std::uint64_t> next_id_;

    std::uint64_t id_ = 0;
    double timestamp_ = 0.0;
    CameraConfig camera_;
    OrbConfig orb_;

    Sophus::SE3f T_cw_;
    Sophus::SE3f T_wc_;
    bool has_pose_ = false;

    std::vector<cv::KeyPoint> keypoints_;
    std::vector<OrbDescriptor> descriptors_;
    std::vector<float> depths_;
    std::vector<float> scale_factors_;
    std::vector<float> inv_level_sigma2_;
    float log_scale_factor_ = 0.0f;

    std::vector<std::shared_ptr<MapPoint>> map_points_;
    std::vector<std::uint8_t> outliers_;

    float grid_w_inv_ = 0.0f;
    float grid_h_inv_ = 0.0f;
    std::vector<int> grid_cells_[kGridCols][kGridRows];
};

} // namespace ray_gate_slam