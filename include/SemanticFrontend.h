#pragma once

#include "SystemConfig.h"

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace ray_gate_slam {

struct SemanticInstance {
    std::uint16_t id = 0;   // 1..N，与 instance_mask 中的像素值一致
    int cls_id       = -1;  // COCO 类别 ID (0 = person)
    float score      = 0.0f;
    cv::Rect box;           // 原图坐标系下的边界框
};

struct SemanticResult {
    cv::Mat prior_dynamic_mask;            // CV_8UC1: 仅先验动态类（COCO person=0），原始未膨胀
    cv::Mat instance_mask;                 // CV_16UC1: 非先验动态的前景实例 ID（1..N），0 为背景，供 3D 实例关联
    std::vector<SemanticInstance> objects; // 按置信度降序排列的检测实例
    double infer_ms = 0.0;
};

class SemanticFrontend {
public:
    explicit SemanticFrontend(const SemanticConfig& config);
    ~SemanticFrontend();

    SemanticFrontend(const SemanticFrontend&) = delete;
    SemanticFrontend& operator=(const SemanticFrontend&) = delete;

    SemanticResult Infer(const cv::Mat& image, bool is_rgb = false) const;

    cv::Mat InferMask(const cv::Mat& image, bool is_rgb = true) const {
        return Infer(image, is_rgb).instance_mask;
    }

    bool IsCuda() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ray_gate_slam