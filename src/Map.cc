#include "Map.h"

#include "KeyFrame.h"
#include "MapPoint.h"

namespace ray_gate_slam {

std::atomic<std::uint64_t> Map::next_id_{0};

Map::Map(std::uint64_t init_kf_id)
    : id_(next_id_.fetch_add(1, std::memory_order_relaxed)),
      init_kf_id_(init_kf_id),
      max_kf_id_(init_kf_id) {}

void Map::AddKeyFrame(std::shared_ptr<KeyFrame> kf) {
    if (!kf) return;
    std::unique_lock lock(data_mutex_);
    const std::uint64_t kf_id = kf->Id();
    if (keyframes_.empty()) {
        init_kf_id_ = kf_id;
        origin_kf_  = kf;
    }
    keyframes_[kf_id] = std::move(kf);
    if (kf_id > max_kf_id_) max_kf_id_ = kf_id;
}

void Map::AddMapPoint(std::shared_ptr<MapPoint> mp) {
    if (!mp) return;
    std::unique_lock lock(data_mutex_);
    map_points_[mp->Id()] = std::move(mp);
}

Map::DualUpdateLocks Map::AcquireDualUpdateLocks(Map& a, Map& b) {
    if (&a == &b || a.Id() == b.Id()) {
        return {a.AcquireUpdateLock(), std::unique_lock<std::mutex>{}};
    }
    if (a.Id() < b.Id()) {
        auto lock_a = a.AcquireUpdateLock();
        auto lock_b = b.AcquireUpdateLock();
        return {std::move(lock_a), std::move(lock_b)};
    }
    auto lock_b = b.AcquireUpdateLock();
    auto lock_a = a.AcquireUpdateLock();
    return {std::move(lock_a), std::move(lock_b)};
}

void Map::Absorb(Map& src, const Sophus::SE3f& T_dst_src) {
    if (this == &src || id_ == src.id_) return;

    // 1. 在 src.data_mutex_ 下快速抽出所有元素并清空 src，避免持容器锁执行几何变换
    std::map<std::uint64_t, std::shared_ptr<KeyFrame>> moved_kfs;
    std::map<std::uint64_t, std::shared_ptr<MapPoint>> moved_mps;
    {
        std::unique_lock src_lock(src.data_mutex_);
        moved_kfs.swap(src.keyframes_);
        moved_mps.swap(src.map_points_);
        src.ref_map_points_.clear();
        src.origin_kf_.reset();
        src.max_kf_id_ = src.init_kf_id_;
    }

    // 2. 统一变换位姿、三维点坐标及 Map 归属
    const Sophus::SE3f T_src_dst = T_dst_src.inverse();
    auto dst_self = shared_from_this();

    for (auto& [kf_id, kf] : moved_kfs) {
        if (!kf || kf->IsBad()) continue;
        kf->SetPose(kf->GetPose() * T_src_dst);
        kf->UpdateMap(dst_self);
    }

    for (auto& [mp_id, mp] : moved_mps) {
        if (!mp || mp->IsBad()) continue;
        mp->SetWorldPos(T_dst_src * mp->GetWorldPos());
        mp->UpdateMap(dst_self);
    }

    // 必须在所有 KF 位姿更新后再刷新观测法向量（依赖 kf->GetCameraCenter()）
    for (auto& [mp_id, mp] : moved_mps) {
        if (!mp || mp->IsBad()) continue;
        mp->UpdateNormalAndDepth();
    }

    // 3. 在 dst.data_mutex_ 下并入当前 Map
    {
        std::unique_lock dst_lock(data_mutex_);
        for (auto& [kf_id, kf] : moved_kfs) {
            if (!kf || kf->IsBad()) continue;
            if (keyframes_.empty()) {
                init_kf_id_ = kf_id;
                origin_kf_  = kf;
            }
            keyframes_[kf_id] = std::move(kf);
            if (kf_id > max_kf_id_) max_kf_id_ = kf_id;
        }
        for (auto& [mp_id, mp] : moved_mps) {
            if (!mp || mp->IsBad()) continue;
            map_points_[mp_id] = std::move(mp);
        }
    }

    InformBigChange();
    src.InformBigChange();
}

void Map::EraseKeyFrame(std::uint64_t kf_id) {
    std::unique_lock lock(data_mutex_);
    keyframes_.erase(kf_id);
}

void Map::EraseMapPoint(std::uint64_t mp_id) {
    std::unique_lock lock(data_mutex_);
    map_points_.erase(mp_id);
}

void Map::Clear() {
    std::unique_lock lock(data_mutex_);
    map_points_.clear();
    keyframes_.clear();
    ref_map_points_.clear();
    origin_kf_.reset();
    max_kf_id_ = init_kf_id_;
}

std::vector<std::shared_ptr<KeyFrame>> Map::GetAllKeyFrames() const {
    std::shared_lock lock(data_mutex_);
    std::vector<std::shared_ptr<KeyFrame>> out;
    out.reserve(keyframes_.size());
    for (const auto& [id, kf] : keyframes_) out.push_back(kf);
    return out;
}

std::vector<std::shared_ptr<MapPoint>> Map::GetAllMapPoints() const {
    std::shared_lock lock(data_mutex_);
    std::vector<std::shared_ptr<MapPoint>> out;
    out.reserve(map_points_.size());
    for (const auto& [id, mp] : map_points_) out.push_back(mp);
    return out;
}

std::vector<std::shared_ptr<MapPoint>> Map::GetReferenceMapPoints() const {
    std::shared_lock lock(data_mutex_);
    return ref_map_points_;
}

void Map::SetReferenceMapPoints(std::vector<std::shared_ptr<MapPoint>> ref_mps) {
    std::unique_lock lock(data_mutex_);
    ref_map_points_ = std::move(ref_mps);
}

torch::Tensor Map::ExportPointCloudTensor(torch::Device device) const {
    torch::NoGradGuard no_grad;

    // 1. 在共享读锁下快速收集有效点坐标（避免在锁内做 GPU 拷贝）
    std::vector<Eigen::Vector3f> valid_pts;
    {
        std::shared_lock lock(data_mutex_);
        valid_pts.reserve(map_points_.size());
        for (const auto& [id, mp] : map_points_) {
            if (mp && !mp->IsBad()) {
                valid_pts.push_back(mp->GetWorldPos());
            }
        }
    }

    const auto n = static_cast<int64_t>(valid_pts.size());
    if (n == 0) {
        return torch::empty({0, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    }

    // 2. 官方 LibTorch 范式：先分配连续 CPU 张量并用 accessor 直接填充，再异步搬运至目标设备
    torch::Tensor cpu_pts = torch::empty({n, 3}, torch::kFloat32);
    auto acc = cpu_pts.accessor<float, 2>();
    for (int64_t i = 0; i < n; ++i) {
        acc[i][0] = valid_pts[i].x();
        acc[i][1] = valid_pts[i].y();
        acc[i][2] = valid_pts[i].z();
    }

    return device.is_cpu() ? cpu_pts : cpu_pts.to(device, /*non_blocking=*/true);
}

std::size_t Map::NumKeyFrames() const {
    std::shared_lock lock(data_mutex_);
    return keyframes_.size();
}

std::size_t Map::NumMapPoints() const {
    std::shared_lock lock(data_mutex_);
    return map_points_.size();
}

std::uint64_t Map::MaxKeyFrameId() const {
    std::shared_lock lock(data_mutex_);
    return max_kf_id_;
}

std::shared_ptr<KeyFrame> Map::OriginKeyFrame() const {
    std::shared_lock lock(data_mutex_);
    return origin_kf_;
}

} // namespace ray_gate_slam