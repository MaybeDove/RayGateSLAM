#pragma once

#include "SystemConfig.h"

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace ray_gate_slam {

struct SemanticInstance {
    std::uint16_t id = 0;
    int cls_id       = -1;
    float score      = 0.0f;
    cv::Rect box;
};

struct SemanticResult {
    cv::Mat prior_dynamic_mask;
    cv::Mat instance_mask;
    std::vector<SemanticInstance> objects;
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