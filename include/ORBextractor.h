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
    Cpu,
    LibTorch
};

struct OrbExtractionResult {
    std::vector<cv::KeyPoint> keypoints;
    std::vector<OrbDescriptor> descriptors;
    torch::Tensor descriptors_tensor;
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

    OrbExtractionResult Extract(const cv::Mat& gray, const cv::Mat& mask = cv::Mat()) const;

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