#pragma once

#include "MapPoint.h"
#include "SystemConfig.h"

#include <Eigen/Core>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>
#include <torch/torch.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <shared_mutex>
#include <vector>
#include <unordered_map>

namespace ray_gate_slam {

class Map;

struct FrameInstanceMeta {
    std::uint16_t local_id = 0;
    int cls_id             = -1;
    float score            = 0.0f;
};

struct KeyFrameData {
    std::uint64_t frame_id = 0;
    double timestamp       = 0.0;
    Sophus::SE3f T_cw;
    CameraConfig camera;
    OrbConfig orb;

    std::vector<cv::KeyPoint> keypoints;
    std::vector<float> depths;                 // <= 0 表示无有效深度
    std::vector<OrbDescriptor> descriptors;    // 与 keypoints 一一对应
    std::vector<float> scale_factors;
    std::vector<float> inv_level_sigma2;
    std::vector<std::shared_ptr<MapPoint>> map_points;
    std::vector<std::uint16_t> kp_local_inst_ids;              // 与 keypoints 一一对应，0 为背景
    std::unordered_map<std::uint16_t, FrameInstanceMeta> inst_metas; // local_id -> (cls_id, score)
};

class KeyFrame : public std::enable_shared_from_this<KeyFrame> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    KeyFrame(KeyFrameData data, std::weak_ptr<Map> map);
    ~KeyFrame() = default;

    KeyFrame(const KeyFrame&) = delete;
    KeyFrame& operator=(const KeyFrame&) = delete;

    // 位姿管理（读写锁保护）
    void SetPose(const Sophus::SE3f& T_cw);
    Sophus::SE3f GetPose() const;
    Sophus::SE3f GetPoseInverse() const;
    Eigen::Vector3f GetCameraCenter() const;

    // 地图点观测管理（线程安全）
    void AddMapPoint(const std::shared_ptr<MapPoint>& mp, int kp_idx);
    void EraseMapPointMatch(int kp_idx);
    void ReplaceMapPointMatch(int kp_idx, const std::shared_ptr<MapPoint>& mp);
    std::shared_ptr<MapPoint> GetMapPoint(int kp_idx) const;
    std::vector<std::shared_ptr<MapPoint>> GetMapPointMatches() const;
    std::size_t TrackedMapPoints(std::size_t min_obs = 1) const;

    // 共视图与生成树（按 weight DESC, kf_id ASC 确定性有序）
    void UpdateConnections();
    void AddConnection(const std::shared_ptr<KeyFrame>& kf, int weight);
    void EraseConnection(std::uint64_t kf_id);
    std::vector<std::shared_ptr<KeyFrame>> GetBestCovisibilityKeyFrames(std::size_t n) const;
    std::vector<std::shared_ptr<KeyFrame>> GetCovisiblesByWeight(int min_weight) const;
    int GetWeight(std::uint64_t kf_id) const;

    // 返回当前关键帧在最新地图坐标系下的位姿（若已被剔除，自动沿存活祖先链路还原）
    Sophus::SE3f GetResolvedPose() const;
    std::shared_ptr<KeyFrame> GetParent() const;

    // 几何与特征查询
    std::vector<int> GetFeaturesInArea(float x, float y, float radius) const;
    bool UnprojectPoint(int kp_idx, Eigen::Vector3f& world_pt) const;
    OrbDescriptor GetDescriptor(int kp_idx) const { return descriptors_[kp_idx]; }
    float GetKeyPointScaleFactor(int kp_idx) const { return scale_factors_[keypoints_[kp_idx].octave]; }
    float GetMaxScaleFactor() const { return scale_factors_.back(); }

    // LibTorch 高效张量视图：返回 [N, 32] uint8 描述子张量（CPU 零拷贝视图 / GPU 异步搬运）
    torch::Tensor GetDescriptorsTensor(torch::Device device = torch::kCPU) const;

    // 生命周期（无锁 IsBad）
    void SetBadFlag();
    bool IsBad() const noexcept { return is_bad_.load(std::memory_order_acquire); }

    // 不可变元信息
    std::uint64_t Id() const noexcept { return id_; }
    std::uint64_t FrameId() const noexcept { return frame_id_; }
    double Timestamp() const noexcept { return timestamp_; }
    std::size_t NumKeyPoints() const noexcept { return keypoints_.size(); }
    const std::vector<cv::KeyPoint>& KeyPoints() const noexcept { return keypoints_; }
    const std::vector<float>& Depths() const noexcept { return depths_; }
    const std::vector<OrbDescriptor>& Descriptors() const noexcept { return descriptors_; }
    const std::vector<float>& ScaleFactors() const noexcept { return scale_factors_; }
    const std::vector<float>& InvLevelSigma2() const noexcept { return inv_level_sigma2_; }
    const CameraConfig& Camera() const noexcept { return camera_; }
    const std::vector<std::uint16_t>& KeyPointLocalInstIds() const noexcept {
        return kp_local_inst_ids_;
    }
    const std::unordered_map<std::uint16_t, FrameInstanceMeta>& InstanceMetas() const noexcept {
        return inst_metas_;
    }

    std::shared_ptr<Map> GetMap() const;
    void UpdateMap(const std::shared_ptr<Map>& new_map);

private:
    void BuildSpatialGrid();
    void UpdateBestCovisiblesLocked();

    static constexpr int kGridCols = 64;
    static constexpr int kGridRows = 48;
    static std::atomic<std::uint64_t> next_id_;

    const std::uint64_t id_;
    const std::uint64_t frame_id_;
    const double timestamp_;
    const CameraConfig camera_;
    const OrbConfig orb_;

    const std::vector<cv::KeyPoint> keypoints_;
    const std::vector<float> depths_;
    const std::vector<OrbDescriptor> descriptors_;
    const std::vector<float> scale_factors_;
    const std::vector<float> inv_level_sigma2_;
    const std::vector<std::uint16_t> kp_local_inst_ids_;
    const std::unordered_map<std::uint16_t, FrameInstanceMeta> inst_metas_;

    float grid_w_inv_ = 0.0f;
    float grid_h_inv_ = 0.0f;
    std::vector<int> grid_cells_[kGridCols][kGridRows];

    std::weak_ptr<Map> map_;

    // 位姿（pose_mutex_ 保护）
    Sophus::SE3f T_cw_;
    Sophus::SE3f T_wc_;
    mutable std::shared_mutex pose_mutex_;

    // 地图点关联（features_mutex_ 保护）
    std::vector<std::shared_ptr<MapPoint>> map_points_;
    mutable std::shared_mutex features_mutex_;

    // 共视图与生成树（conn_mutex_ 保护）
    struct CovisEdge {
        std::weak_ptr<KeyFrame> kf;
        int weight = 0;
    };
    std::map<std::uint64_t, CovisEdge> connected_kfs_;
    std::vector<std::pair<std::weak_ptr<KeyFrame>, int>> ordered_covisibles_;
    std::weak_ptr<KeyFrame> parent_;
    std::map<std::uint64_t, std::weak_ptr<KeyFrame>> children_;
    bool first_connection_ = true;
    mutable std::shared_mutex conn_mutex_;
    Sophus::SE3f T_kf_parent_;
    std::shared_ptr<KeyFrame> bad_parent_;

    std::atomic<bool> is_bad_{false};
};

} // namespace ray_gate_slam