#include "Atlas.h"

#include "KeyFrame.h"

#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace ray_gate_slam {

Atlas::Atlas(std::uint64_t init_kf_id) : next_init_kf_id_(init_kf_id) {
    std::unique_lock lock(mutex_);
    CreateNewMapLocked();
}

std::shared_ptr<Map> Atlas::CreateNewMapLocked() {
    if (active_map_) {
        const std::uint64_t max_kf = active_map_->MaxKeyFrameId();
        if (next_init_kf_id_ <= max_kf) {
            next_init_kf_id_ = max_kf + 1;
        }
    }
    auto new_map = std::make_shared<Map>(next_init_kf_id_);
    maps_[new_map->Id()] = new_map;
    active_map_ = new_map;
    return active_map_;
}

std::shared_ptr<Map> Atlas::CreateNewMap() {
    std::unique_lock lock(mutex_);
    return CreateNewMapLocked();
}

std::shared_ptr<Map> Atlas::ActiveMap() {
    {
        std::shared_lock lock(mutex_);
        if (active_map_) return active_map_;
    }
    std::unique_lock lock(mutex_);
    if (!active_map_) CreateNewMapLocked();
    return active_map_;
}

bool Atlas::SwitchToMap(std::uint64_t map_id) {
    std::unique_lock lock(mutex_);
    auto it = maps_.find(map_id);
    if (it == maps_.end()) return false;
    active_map_ = it->second;
    return true;
}

bool Atlas::CommitMapMerge(std::uint64_t dst_map_id, std::uint64_t src_map_id) {
    if (dst_map_id == src_map_id) return false;

    std::unique_lock lock(mutex_);
    auto dst_it = maps_.find(dst_map_id);
    auto src_it = maps_.find(src_map_id);
    if (dst_it == maps_.end() || src_it == maps_.end()) {
        return false;
    }

    if (active_map_ && active_map_->Id() == src_map_id) {
        active_map_ = dst_it->second;
    }
    maps_.erase(src_it);
    return true;
}

void Atlas::DiscardMap(std::uint64_t map_id) {
    std::unique_lock lock(mutex_);
    auto it = maps_.find(map_id);
    if (it == maps_.end()) return;
    const bool was_active = (active_map_ && active_map_->Id() == map_id);
    maps_.erase(it);
    if (was_active) {
        active_map_ = maps_.empty() ? CreateNewMapLocked() : maps_.rbegin()->second;
    }
}

void Atlas::ClearActiveMap() {
    std::shared_ptr<Map> current;
    {
        std::shared_lock lock(mutex_);
        current = active_map_;
    }
    if (current) current->Clear();
}

void Atlas::ClearAll() {
    std::unique_lock lock(mutex_);
    maps_.clear();
    active_map_.reset();
    next_init_kf_id_ = 0;
    CreateNewMapLocked();
}

std::vector<std::shared_ptr<Map>> Atlas::GetAllMaps() const {
    std::shared_lock lock(mutex_);
    std::vector<std::shared_ptr<Map>> out;
    out.reserve(maps_.size());
    for (const auto& [id, m] : maps_) out.push_back(m);
    return out;
}

std::size_t Atlas::NumMaps() const {
    std::shared_lock lock(mutex_);
    return maps_.size();
}

std::size_t Atlas::TotalKeyFrames() const {
    auto all = GetAllMaps();
    std::size_t total = 0;
    for (const auto& m : all) total += m->NumKeyFrames();
    return total;
}

std::size_t Atlas::TotalMapPoints() const {
    auto all = GetAllMaps();
    std::size_t total = 0;
    for (const auto& m : all) total += m->NumMapPoints();
    return total;
}

torch::Tensor Atlas::ExportAllPointCloudsTensor(torch::Device device) const {
    torch::NoGradGuard no_grad;
    const auto all_maps = GetAllMaps();

    std::vector<torch::Tensor> clouds;
    clouds.reserve(all_maps.size());
    for (const auto& m : all_maps) {
        torch::Tensor pts = m->ExportPointCloudTensor(device);
        if (pts.size(0) > 0) {
            clouds.push_back(std::move(pts));
        }
    }

    if (clouds.empty()) {
        return torch::empty({0, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    }
    return clouds.size() == 1 ? clouds.front() : torch::cat(clouds, /*dim=*/0);
}

void Atlas::SaveKeyFrameTrajectoryTUM(const std::filesystem::path& path) const {
    std::shared_ptr<Map> current;
    {
        std::shared_lock lock(mutex_);
        current = active_map_;
    }
    if (!current) return;

    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open keyframe trajectory file: " + path.string());
    }

    // Map::GetAllKeyFrames() 已按 kf_id 严格升序，无需二次排序
    ofs << std::fixed;
    for (const auto& kf : current->GetAllKeyFrames()) {
        if (!kf || kf->IsBad()) continue;
        const Sophus::SE3f T_wc = kf->GetPoseInverse();
        const Eigen::Vector3f t = T_wc.translation();
        const Eigen::Quaternionf q = T_wc.unit_quaternion();
        ofs << std::setprecision(6) << kf->Timestamp() << ' '
            << std::setprecision(9) << t.x() << ' ' << t.y() << ' ' << t.z() << ' '
            << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
    }
}

} // namespace ray_gate_slam