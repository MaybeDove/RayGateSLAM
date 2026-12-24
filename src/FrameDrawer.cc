#include "FrameDrawer.h"

#include <opencv2/imgproc.hpp>

#include <sstream>

namespace ray_gate_slam {

FrameDrawer::FrameDrawer() {
    latest_.image = cv::Mat::zeros(480, 640, CV_8UC3);
}

void FrameDrawer::Update(FrameSnapshot snapshot) {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_ = std::move(snapshot);
}

cv::Mat FrameDrawer::DrawFrame(float image_scale) const {
    FrameSnapshot snap;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        snap = latest_;
    }

    cv::Mat canvas;
    if (snap.image.empty()) {
        canvas = cv::Mat::zeros(480, 640, CV_8UC3);
    } else if (snap.image.channels() == 1) {
        cv::cvtColor(snap.image, canvas, cv::COLOR_GRAY2BGR);
    } else {
        canvas = snap.image.clone();
    }

    // 1. 可选：动态语义掩膜半透明红色叠加（OpenCV 向量化，零手写像素循环）
    if (!snap.instance_mask.empty() && snap.instance_mask.size() == canvas.size()) {
        cv::Mat dyn_bin = (snap.instance_mask != 0);
        cv::Mat overlay = canvas.clone();
        overlay.setTo(cv::Scalar(40, 40, 220), dyn_bin);
        cv::addWeighted(overlay, 0.35, canvas, 0.65, 0.0, canvas);
    }

    if (image_scale != 1.0f && image_scale > 0.0f) {
        cv::resize(canvas, canvas,
                   cv::Size(static_cast<int>(canvas.cols / image_scale),
                            static_cast<int>(canvas.rows / image_scale)));
    }

    const float inv_scale = (image_scale > 0.0f) ? (1.0f / image_scale) : 1.0f;

    // 2. 绘制跟踪内点（绿）与被剔除的动态外点（红）
    if (snap.state == TrackingState::Ok) {
        constexpr float kBoxHalf = 4.0f;
        const cv::Scalar kInlierColor(0, 230, 0);
        const cv::Scalar kOutlierColor(0, 0, 255);

        for (const auto& pt : snap.inlier_pts) {
            const cv::Point2f p = pt * inv_scale;
            cv::rectangle(canvas, p - cv::Point2f(kBoxHalf, kBoxHalf),
                          p + cv::Point2f(kBoxHalf, kBoxHalf), kInlierColor, 1);
            cv::circle(canvas, p, 2, kInlierColor, cv::FILLED);
        }
        for (const auto& pt : snap.outlier_pts) {
            const cv::Point2f p = pt * inv_scale;
            cv::circle(canvas, p, 3, kOutlierColor, cv::FILLED);
        }
    }

    return AppendStatusBar(canvas, snap);
}

cv::Mat FrameDrawer::AppendStatusBar(const cv::Mat& canvas, const FrameSnapshot& snap) {
    std::ostringstream ss;
    switch (snap.state) {
        case TrackingState::NoImagesYet:
            ss << " WAITING FOR IMAGES";
            break;
        case TrackingState::NotInitialized:
            ss << " INITIALIZING RGB-D MAP...";
            break;
        case TrackingState::Ok:
            ss << (snap.localization_only ? " LOCALIZATION | " : " SLAM | ")
               << "Maps: " << snap.num_maps
               << ", KFs: " << snap.num_kfs
               << ", MPs: " << snap.num_mps
               << ", Inliers: " << snap.inlier_pts.size()
               << ", Outliers: " << snap.outlier_pts.size();
            break;
        case TrackingState::RecentlyLost:
        case TrackingState::Lost:
            ss << " TRACK LOST - RELOCALIZING...";
            break;
    }

    int baseline = 0;
    const cv::Size text_sz = cv::getTextSize(ss.str(), cv::FONT_HERSHEY_PLAIN, 1.0, 1, &baseline);
    const int bar_h = text_sz.height + 10;

    cv::Mat out = cv::Mat::zeros(canvas.rows + bar_h, canvas.cols, canvas.type());
    canvas.copyTo(out.rowRange(0, canvas.rows));
    cv::putText(out, ss.str(), cv::Point(6, out.rows - 5),
                cv::FONT_HERSHEY_PLAIN, 1.0, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    return out;
}

} // namespace ray_gate_slam