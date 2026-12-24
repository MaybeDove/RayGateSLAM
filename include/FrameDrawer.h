#pragma once

#include "Tracking.h"

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace ray_gate_slam {

// 轻量值语义快照：彻底切断 FrameDrawer 对 Tracking / Atlas 内部状态的穿透依赖
struct FrameSnapshot {
    cv::Mat image;                        // CV_8UC3 (BGR) 或 CV_8UC1
    cv::Mat instance_mask;                // 可选：CV_16UC1 / CV_8UC1 (非0为动态语义掩膜)
    std::vector<cv::Point2f> inlier_pts;  // 跟踪内点（绿色）
    std::vector<cv::Point2f> outlier_pts; // 被 RobustPoseOptimizer 剔除的外点（红色）
    TrackingState state   = TrackingState::NoImagesYet;
    bool localization_only = false;
    std::size_t num_maps  = 1;
    std::size_t num_kfs   = 0;
    std::size_t num_mps   = 0;
};

class FrameDrawer {
public:
    FrameDrawer();
    ~FrameDrawer() = default;

    FrameDrawer(const FrameDrawer&) = delete;
    FrameDrawer& operator=(const FrameDrawer&) = delete;

    // 线程安全写入最新帧快照（移动语义，零多余拷贝）
    void Update(FrameSnapshot snapshot);

    // 线程安全渲染带特征点、可选语义掩膜与底部状态栏的 BGR 图像
    cv::Mat DrawFrame(float image_scale = 1.0f) const;

private:
    static cv::Mat AppendStatusBar(const cv::Mat& canvas, const FrameSnapshot& snap);

    mutable std::mutex mutex_;
    FrameSnapshot latest_;
};

} // namespace ray_gate_slam