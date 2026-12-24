#pragma once

#include "Map.h"

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <shared_mutex>
#include <vector>

namespace ray_gate_slam {

class Atlas {
public:
    explicit Atlas(std::uint64_t init_kf_id = 0);
    ~Atlas() = default;

    Atlas(const Atlas&) = delete;
    Atlas& operator=(const Atlas&) = delete;

    // 多地图生命周期管理（线程安全 + 无死锁 + RAII）
    std::shared_ptr<Map> CreateNewMap();
    std::shared_ptr<Map> ActiveMap();
    bool SwitchToMap(std::uint64_t map_id);
    void DiscardMap(std::uint64_t map_id);
    void ClearActiveMap();
    void ClearAll();

    // 确定性有序查询（按 map_id 升序）
    std::vector<std::shared_ptr<Map>> GetAllMaps() const;
    std::size_t NumMaps() const;
    std::size_t TotalKeyFrames() const;
    std::size_t TotalMapPoints() const;

    // LibTorch 批量导出：合并所有活跃子地图的点云为单一 [N_total, 3] float32 张量
    torch::Tensor ExportAllPointCloudsTensor(torch::Device device = torch::kCPU) const;

    // 导出当前活跃地图的关键帧 TUM 轨迹（对接 SlamSystem）
    void SaveKeyFrameTrajectoryTUM(const std::filesystem::path& path) const;

    // 返回除 active_map_ 外的所有历史子图（供跨图检索使用）
    std::vector<std::shared_ptr<Map>> GetInactiveMaps() const;

    // 原子切换并清理：若 active_map_ 为 src_map_id 则切至 dst_map_id，随后从 maps_ 移除 src_map_id
    bool CommitMapMerge(std::uint64_t dst_map_id, std::uint64_t src_map_id);

private:
    std::shared_ptr<Map> CreateNewMapLocked();

    std::map<std::uint64_t, std::shared_ptr<Map>> maps_;
    std::shared_ptr<Map> active_map_;
    std::uint64_t next_init_kf_id_ = 0;

    mutable std::shared_mutex mutex_;
};

} // namespace ray_gate_slam