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
    std::uint64_t inst_id     = 0;
    int class_id              = -1;
    float class_conf          = 0.0f;
    std::size_t obs_count     = 0;
    std::uint64_t first_kf_id = 0;
    std::uint64_t last_kf_id  = 0;
};

struct InstanceExportConfig {
    int min_instance_points   = 8;
    double bbox_quantile_trim = 0.02;
};

struct InstanceExportStats {
    bool ok                        = false;
    std::size_t total_points       = 0;
    std::size_t instance_points    = 0;
    std::size_t exported_instances = 0;
};

class MapInstanceExporter {
public:
    static InstanceExportStats ExportRecords(
        std::vector<MapPointExportRecord> records,
        const std::filesystem::path& out_dir,
        const std::unordered_map<std::uint64_t, int>& inst_obs_frames = {},
        const InstanceExportConfig& cfg = {});

    static InstanceExportStats ExportMap(
        const Map& active_map,
        const InstanceAssociator* associator,
        const std::filesystem::path& out_dir,
        const InstanceExportConfig& cfg = {});

    static const char* CocoClassName(int class_id) noexcept;
};

} // namespace ray_gate_slam