// include/InstanceAssociator.h
#pragma once

#include <Eigen/Core>
#include <atomic>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <vector>
#include <mutex>

namespace ray_gate_slam {

class KeyFrame;
class MapPoint;

struct Object3D {
    std::uint64_t id = 0;
    int cls_id       = -1;
    int obs_frames   = 0;
    Eigen::Vector3f bbox_min = Eigen::Vector3f::Zero();
    Eigen::Vector3f bbox_max = Eigen::Vector3f::Zero();
    std::vector<std::weak_ptr<MapPoint>> map_points;
};

struct AssociatorConfig {
    int min_vote_points      = 5;     // 复用已有 3D 实例所需的最小共视地图点数
    float min_vote_ratio     = 0.40f; // 主导实例票数占该 2D 实例已归属总票数的最低比例
    int min_spawn_points     = 8;     // 新建全局 3D 实例所需的最小有效 3D 地图点数
    int min_merge_votes      = 5;     // 触发两个同类 3D 实例合并的次高票数门槛
};

class InstanceAssociator {
public:
    explicit InstanceAssociator(const AssociatorConfig& cfg = {}) : cfg_(cfg) {}

    // Seam 入口：由 LocalMapping::ProcessOneKeyFrame 在 AssociateAndInsertKeyFrame 后调用
    void AssociateKeyFrame(const std::shared_ptr<KeyFrame>& kf);

    // 下游查询（供可视化 / 3D 场景图序列化 / 语义导出）
    std::vector<Object3D> GetActiveObjects(int min_points = 10) const;

    void Reset() {
        std::unique_lock lock(mutex_);
        objects_.clear();
        next_object_id_.store(1, std::memory_order_relaxed);
    }

private:
    std::uint64_t SpawnObjectLocked(int cls_id);
    void MergeObjectsLocked(std::uint64_t keep_id, std::uint64_t drop_id);

    AssociatorConfig cfg_;
    mutable std::shared_mutex mutex_;
    std::atomic<std::uint64_t> next_object_id_{1};
    std::unordered_map<std::uint64_t, Object3D> objects_;
};

} // namespace ray_gate_slam