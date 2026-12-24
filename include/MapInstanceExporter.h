// include/MapInstanceExporter.h
#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <unordered_map>
#include <vector>

namespace ray_gate_slam {

class InstanceAssociator;
class Map;

struct MapPointExportRecord {
    std::uint64_t mp_id       = 0;
    Eigen::Vector3d pos_w     = Eigen::Vector3d::Zero();
    std::uint64_t inst_id     = 0;     // 0: 背景/未归属; >=1: 全局 3D 实例 ID
    int class_id              = -1;    // -1: 未分类/背景; 0..79: COCO 类别 ID
    float class_conf          = 0.0f;  // 主导类别置信度占比
    std::size_t obs_count     = 0;
    std::uint64_t first_kf_id = 0;
    std::uint64_t last_kf_id  = 0;
};

struct InstanceExportConfig {
    int min_instance_points   = 8;     // 低于此点数的碎片实例不写入 summary JSON
    double bbox_quantile_trim = 0.02;  // 2%–98% 分位裁切；点数 < 10 自动退回原始极值
};

struct InstanceExportStats {
    bool ok                        = false;
    std::size_t total_points       = 0;
    std::size_t instance_points    = 0;
    std::size_t exported_instances = 0;
};

class MapInstanceExporter {
public:
    // 纯数据 seam：确定性排序、分位数去噪 3D 包围盒并原子写出 CSV 与 JSON（可直接做 L0 单测）
    static InstanceExportStats ExportRecords(
        std::vector<MapPointExportRecord> records,
        const std::filesystem::path& out_dir,
        const std::unordered_map<std::uint64_t, int>& inst_obs_frames = {},
        const InstanceExportConfig& cfg = {});

    // 面向 Map / InstanceAssociator 的薄 adapter
    static InstanceExportStats ExportMap(
        const Map& active_map,
        const InstanceAssociator* associator,
        const std::filesystem::path& out_dir,
        const InstanceExportConfig& cfg = {});

    // 标准 COCO-80 类别名称查询（越界或 <0 返回 "unknown"）
    static const char* CocoClassName(int class_id) noexcept;
};

} // namespace ray_gate_slam