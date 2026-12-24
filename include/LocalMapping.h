#pragma once

#include "SystemConfig.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace ray_gate_slam {

class KeyFrame;
class MapPoint;
class MapMerger;
class LoopClosing;
class InstanceAssociator;

class LocalMapping {
public:
    explicit LocalMapping(const SystemConfig& config);
    ~LocalMapping();

    LocalMapping(const LocalMapping&) = delete;
    LocalMapping& operator=(const LocalMapping&) = delete;

    void SetMapMerger(MapMerger* map_merger) noexcept { map_merger_ = map_merger; }
    void SetLoopCloser(LoopClosing* loop_closer) noexcept { loop_closer_ = loop_closer; }

    // 后台线程主循环（异步模式由 SlamSystem 启动）
    void Run();

    // 插入新关键帧：同步模式下直接就地处理，异步模式下入队并唤醒线程
    void InsertKeyFrame(std::shared_ptr<KeyFrame> kf);

    // 线程控制（全部基于 condition_variable 与 atomic，零 usleep）
    void RequestStop();
    void Release();
    void RequestFinish();
    void Reset();
    void InterruptBA() noexcept { abort_ba_.store(true, std::memory_order_release); }

    void SetInstanceAssociator(InstanceAssociator* associator) noexcept {
        instance_associator_ = associator;
    }

    bool IsStopped() const noexcept { return stopped_.load(std::memory_order_acquire); }
    bool IsFinished() const noexcept { return finished_.load(std::memory_order_acquire); }
    bool AcceptKeyFrames() const noexcept { return accept_kfs_.load(std::memory_order_acquire); }


private:
    void ProcessOneKeyFrame(const std::shared_ptr<KeyFrame>& kf);
    void AssociateAndInsertKeyFrame(const std::shared_ptr<KeyFrame>& kf);
    void CullRecentMapPoints(std::uint64_t current_kf_id);
    void SearchInNeighbors(const std::shared_ptr<KeyFrame>& kf);
    void CullRedundantKeyFrames(const std::shared_ptr<KeyFrame>& kf);

    SystemConfig config_;
    MapMerger* map_merger_ = nullptr;

    LoopClosing* loop_closer_ = nullptr;

    InstanceAssociator* instance_associator_ = nullptr;

    std::deque<std::shared_ptr<KeyFrame>> new_kf_queue_;
    std::vector<std::weak_ptr<MapPoint>> recent_map_points_;

    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;

    std::atomic<bool> abort_ba_{false};
    std::atomic<bool> accept_kfs_{true};
    std::atomic<bool> stop_requested_{false};
    int stop_count_ = 0;
    std::atomic<bool> stopped_{false};
    std::atomic<bool> finish_requested_{false};
    std::atomic<bool> finished_{true};
};

} // namespace ray_gate_slam