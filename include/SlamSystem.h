#pragma once

#include "SystemConfig.h"
#include "InstanceAssociator.h"

#include <opencv2/core/mat.hpp>
#include <sophus/se3.hpp>

#include <filesystem>
#include <memory>

namespace ray_gate_slam {

struct SparseMapStats {
    std::size_t num_maps = 0;
    std::size_t num_keyframes = 0;
    std::size_t num_mappoints = 0;
    double mean_track_length = 0.0;
};

class SlamSystem {
public:
    explicit SlamSystem(const SystemConfig& config);
    ~SlamSystem();

    SlamSystem(const SlamSystem&) = delete;
    SlamSystem& operator=(const SlamSystem&) = delete;
    SlamSystem(SlamSystem&&) noexcept;
    SlamSystem& operator=(SlamSystem&&) noexcept;
    SparseMapStats GetSparseMapStats() const;

    Sophus::SE3f TrackRGBD(const cv::Mat& rgb, const cv::Mat& depth, double timestamp);

    std::vector<Object3D> GetActiveObjects(int min_points = 10) const;

    void SetLocalizationOnly(bool enabled);
    void Reset();

    void Shutdown();

    void SaveTrajectoryTUM(const std::filesystem::path& path) const;
    void SaveKeyFrameTrajectoryTUM(const std::filesystem::path& path) const;

    bool SaveInstanceMap(const std::filesystem::path& out_dir) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ray_gate_slam