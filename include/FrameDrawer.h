#pragma once

#include "Tracking.h"

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace ray_gate_slam {

struct FrameSnapshot {
    cv::Mat image;
    cv::Mat instance_mask;
    std::vector<cv::Point2f> inlier_pts;
    std::vector<cv::Point2f> outlier_pts;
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

    void Update(FrameSnapshot snapshot);

    cv::Mat DrawFrame(float image_scale = 1.0f) const;

private:
    static cv::Mat AppendStatusBar(const cv::Mat& canvas, const FrameSnapshot& snap);

    mutable std::mutex mutex_;
    FrameSnapshot latest_;
};

} // namespace ray_gate_slam