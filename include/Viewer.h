#pragma once

#include "FrameDrawer.h"
#include "MapDrawer.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>

namespace ray_gate_slam {

struct ViewerCallbacks {
    std::function<void(bool)> on_localization_mode;
    std::function<void()> on_reset;
    std::function<void()> on_shutdown;
};

class Viewer {
public:
    Viewer(std::shared_ptr<FrameDrawer> frame_drawer,
           std::shared_ptr<MapDrawer> map_drawer,
           const ViewerConfig& config = ViewerConfig{},
           ViewerCallbacks callbacks  = ViewerCallbacks{});
    ~Viewer();

    Viewer(const Viewer&) = delete;
    Viewer& operator=(const Viewer&) = delete;

    // 渲染主循环（通常在独立线程启动）
    void Run();

    // 线程安全控制（condition_variable + atomic，零 usleep）
    void RequestStop();
    void Release();
    void RequestFinish();

    bool IsStopped() const noexcept { return stopped_.load(std::memory_order_acquire); }
    bool IsFinished() const noexcept { return finished_.load(std::memory_order_acquire); }

private:
    std::shared_ptr<FrameDrawer> frame_drawer_;
    std::shared_ptr<MapDrawer> map_drawer_;
    ViewerConfig config_;
    ViewerCallbacks callbacks_;

    mutable std::mutex state_mutex_;
    std::condition_variable state_cv_;

    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> stopped_{false};
    std::atomic<bool> finish_requested_{false};
    std::atomic<bool> finished_{true};
};

} // namespace ray_gate_slam