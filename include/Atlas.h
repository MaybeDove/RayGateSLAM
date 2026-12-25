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

    std::shared_ptr<Map> CreateNewMap();
    std::shared_ptr<Map> ActiveMap();
    bool SwitchToMap(std::uint64_t map_id);
    void DiscardMap(std::uint64_t map_id);
    void ClearActiveMap();
    void ClearAll();

    std::vector<std::shared_ptr<Map>> GetAllMaps() const;
    std::size_t NumMaps() const;
    std::size_t TotalKeyFrames() const;
    std::size_t TotalMapPoints() const;

    torch::Tensor ExportAllPointCloudsTensor(torch::Device device = torch::kCPU) const;

    void SaveKeyFrameTrajectoryTUM(const std::filesystem::path& path) const;

    std::vector<std::shared_ptr<Map>> GetInactiveMaps() const;

    bool CommitMapMerge(std::uint64_t dst_map_id, std::uint64_t src_map_id);

private:
    std::shared_ptr<Map> CreateNewMapLocked();

    std::map<std::uint64_t, std::shared_ptr<Map>> maps_;
    std::shared_ptr<Map> active_map_;
    std::uint64_t next_init_kf_id_ = 0;

    mutable std::shared_mutex mutex_;
};

} // namespace ray_gate_slam