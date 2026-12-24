#pragma once

#include "MapPoint.h"
#include "SystemConfig.h"

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <torch/torch.h>

#include <memory>
#include <vector>

namespace ray_gate_slam {

enum class OrbBackendType {
    Cpu,      // 纯 CPU 回退（无 GPU 或低延迟小图场景）
    LibTorch  // ATen 向量化金字塔 + 分离式高斯模糊 + 批量 rBRIEF（优先 CUDA）
};

struct OrbExtractionResult {
    std::vector<cv::KeyPoint> keypoints;
    std::vector<OrbDescriptor> descriptors;  // 与 MapPoint/KeyFrame/Frame 严格对齐
    torch::Tensor descriptors_tensor;        // [N, 32] uint8，可直接喂给 GPU ORBmatcher
};

class ORBextractor {
public:
    explicit ORBextractor(const OrbConfig& config,
                          OrbBackendType backend = OrbBackendType::LibTorch);
    ~ORBextractor();

    ORBextractor(const ORBextractor&) = delete;
    ORBextractor& operator=(const ORBextractor&) = delete;
    ORBextractor(ORBextractor&&) noexcept;
    ORBextractor& operator=(ORBextractor&&) noexcept;

    // 线程安全 const 接口：
    // gray 为 CV_8UC1 灰度图；可选 mask（CV_8UC1，遵循 OpenCV 惯例：0=跳过，非0=保留）
    OrbExtractionResult Extract(const cv::Mat& gray, const cv::Mat& mask = cv::Mat()) const;

    // 零拷贝只读金字塔元信息
    int Levels() const noexcept;
    float ScaleFactor() const noexcept;
    const std::vector<float>& ScaleFactors() const noexcept;
    const std::vector<float>& InvScaleFactors() const noexcept;
    const std::vector<float>& LevelSigma2() const noexcept;
    const std::vector<float>& InvLevelSigma2() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ray_gate_slam