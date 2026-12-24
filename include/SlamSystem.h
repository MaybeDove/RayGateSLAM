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
    double mean_track_length = 0.0;  // 存活地图点的平均被观测关键帧数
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

    // 主入口：输入同步的 RGB (CV_8UC3) 与 Depth (CV_16U/CV_32F)，返回当前帧位姿 T_cw
    // 若 config.semantic.enabled == true，内部自动调用 LibTorch SemanticFrontend 生成掩膜并透传 GPU 张量
    Sophus::SE3f TrackRGBD(const cv::Mat& rgb, const cv::Mat& depth, double timestamp);

    std::vector<Object3D> GetActiveObjects(int min_points = 10) const;

    // 运行期模式切换与地图重置
    void SetLocalizationOnly(bool enabled);
    void Reset();

    // 显式安全停机（析构函数也会幂等调用）
    void Shutdown();

    // 标准 TUM 格式轨迹导出
    void SaveTrajectoryTUM(const std::filesystem::path& path) const;
    void SaveKeyFrameTrajectoryTUM(const std::filesystem::path& path) const;

    // 导出主地图全部有效地图点的 3D 实例归属（map_points_instances.csv + instances_summary.json）
    // 建议在 Shutdown() 之后调用以获得无锁竞争的静止快照
    bool SaveInstanceMap(const std::filesystem::path& out_dir) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ray_gate_slam