#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <shared_mutex>
#include <unordered_map>

namespace ray_gate_slam {

class KeyFrame;
class Map;

using OrbDescriptor = std::array<std::uint8_t, 32>;

struct MapPointSemanticState {
    int semantic_class         = -1;
    std::uint64_t instance_id  = 0;
    float class_confidence     = 0.0f;
};

struct MapPointGeometrySnapshot {
    Eigen::Vector3f world_pos     = Eigen::Vector3f::Zero();
    Eigen::Vector3f normal_vector = Eigen::Vector3f::Zero();
    float min_distance            = 0.0f;
    float max_distance            = 0.0f;

    float MinDistanceInvariance() const noexcept { return 0.8f * min_distance; }
    float MaxDistanceInvariance() const noexcept { return 1.2f * max_distance; }

    int PredictScale(float current_dist, float log_scale_factor, int n_levels) const noexcept {
        const float ratio = max_distance / std::max(current_dist, 1e-6f);
        const int scale = static_cast<int>(std::ceil(std::log(ratio) / log_scale_factor));
        return std::clamp(scale, 0, n_levels - 1);
    }
};

class MapPoint : public std::enable_shared_from_this<MapPoint> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    struct Observation {
        std::weak_ptr<KeyFrame> kf;
        int kp_idx = -1;
    };

    MapPoint(const Eigen::Vector3f& world_pos,
             const OrbDescriptor& descriptor,
             std::shared_ptr<KeyFrame> ref_kf,
             std::weak_ptr<Map> map);

    ~MapPoint() = default;
    MapPoint(const MapPoint&) = delete;
    MapPoint& operator=(const MapPoint&) = delete;

    void SetWorldPos(const Eigen::Vector3f& pos);
    Eigen::Vector3f GetWorldPos() const;
    Eigen::Vector3f GetNormal() const;
    MapPointGeometrySnapshot GetGeometrySnapshot() const;

    void AddObservation(const std::shared_ptr<KeyFrame>& kf, int kp_idx);
    void EraseObservation(std::uint64_t kf_id);
    int GetIndexInKeyFrame(std::uint64_t kf_id) const;
    bool IsInKeyFrame(std::uint64_t kf_id) const;
    std::map<std::uint64_t, Observation> GetObservations() const;
    std::size_t NumObservations() const;
    std::shared_ptr<KeyFrame> GetReferenceKeyFrame() const;

    void SetBadFlag();
    bool IsBad() const noexcept { return is_bad_.load(std::memory_order_acquire); }
    void Replace(const std::shared_ptr<MapPoint>& replacement);
    std::shared_ptr<MapPoint> GetReplaced() const;

    void IncreaseVisible(int n = 1) noexcept { visible_cnt_.fetch_add(n, std::memory_order_relaxed); }
    void IncreaseFound(int n = 1) noexcept { found_cnt_.fetch_add(n, std::memory_order_relaxed); }
    float GetFoundRatio() const noexcept;
    int GetFoundCount() const noexcept { return found_cnt_.load(std::memory_order_relaxed); }

    void ComputeDistinctiveDescriptor();
    OrbDescriptor GetDescriptor() const;
    void UpdateNormalAndDepth();

    float GetMinDistanceInvariance() const;
    float GetMaxDistanceInvariance() const;
    int PredictScale(float current_dist, float log_scale_factor, int n_levels) const;

    std::uint64_t Id() const noexcept { return id_; }
    std::uint64_t FirstKeyFrameId() const noexcept { return first_kf_id_; }

    std::shared_ptr<Map> GetMap() const;
    void UpdateMap(const std::shared_ptr<Map>& new_map);
    
    static int HammingDistance(const OrbDescriptor& a, const OrbDescriptor& b) noexcept;

    void AddSemanticVote(int cls_id, float score, std::uint64_t global_inst_id);
    void ReplaceInstanceId(std::uint64_t old_id, std::uint64_t new_id);
    MapPointSemanticState GetSemanticState() const;

private:
    static std::atomic<std::uint64_t> next_id_;

    const std::uint64_t id_;
    const std::uint64_t first_kf_id_;
    std::weak_ptr<Map> map_;

    Eigen::Vector3f world_pos_     = Eigen::Vector3f::Zero();
    Eigen::Vector3f normal_vector_ = Eigen::Vector3f::Zero();
    float min_distance_            = 0.0f;
    float max_distance_            = 0.0f;
    mutable std::shared_mutex geom_mutex_;

    std::map<std::uint64_t, Observation> observations_;
    std::weak_ptr<KeyFrame> ref_kf_;
    OrbDescriptor descriptor_{};
    std::shared_ptr<MapPoint> replaced_;
    mutable std::shared_mutex obs_mutex_;

    std::atomic<bool> is_bad_{false};
    std::atomic<int> visible_cnt_{1};
    std::atomic<int> found_cnt_{1};

    mutable std::shared_mutex sem_mutex_;
    std::unordered_map<int, float> class_votes_;
    std::unordered_map<std::uint64_t, int> inst_votes_;
    MapPointSemanticState cached_sem_;
    void RecomputeCachedSemanticLocked();
};

} // namespace ray_gate_slam