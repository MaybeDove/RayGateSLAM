#include "KeyFrame.h"

#include "Map.h"

#include <algorithm>
#include <cmath>

namespace ray_gate_slam {

std::atomic<std::uint64_t> KeyFrame::next_id_{0};

KeyFrame::KeyFrame(KeyFrameData data, std::weak_ptr<Map> map)
    : id_(next_id_.fetch_add(1, std::memory_order_relaxed)),
      frame_id_(data.frame_id),
      timestamp_(data.timestamp),
      camera_(data.camera),
      orb_(data.orb),
      keypoints_(std::move(data.keypoints)),
      depths_(std::move(data.depths)),
      descriptors_(std::move(data.descriptors)),
      scale_factors_(std::move(data.scale_factors)),
      inv_level_sigma2_(std::move(data.inv_level_sigma2)),
      kp_local_inst_ids_(std::move(data.kp_local_inst_ids)),
      inst_metas_(std::move(data.inst_metas)),
      map_(std::move(map)),
      T_cw_(data.T_cw),
      T_wc_(data.T_cw.inverse()),
      map_points_(std::move(data.map_points)) {
    if (map_points_.size() != keypoints_.size()) {
        map_points_.resize(keypoints_.size());
    }
    BuildSpatialGrid();
}

void KeyFrame::BuildSpatialGrid() {
    grid_w_inv_ = static_cast<float>(kGridCols) / static_cast<float>(camera_.width);
    grid_h_inv_ = static_cast<float>(kGridRows) / static_cast<float>(camera_.height);
    for (std::size_t i = 0; i < keypoints_.size(); ++i) {
        const int gx = std::clamp(static_cast<int>(keypoints_[i].pt.x * grid_w_inv_), 0, kGridCols - 1);
        const int gy = std::clamp(static_cast<int>(keypoints_[i].pt.y * grid_h_inv_), 0, kGridRows - 1);
        grid_cells_[gx][gy].push_back(static_cast<int>(i));
    }
}

void KeyFrame::SetPose(const Sophus::SE3f& T_cw) {
    std::unique_lock lock(pose_mutex_);
    T_cw_ = T_cw;
    T_wc_ = T_cw.inverse();
}

Sophus::SE3f KeyFrame::GetPose() const {
    std::shared_lock lock(pose_mutex_);
    return T_cw_;
}

Sophus::SE3f KeyFrame::GetPoseInverse() const {
    std::shared_lock lock(pose_mutex_);
    return T_wc_;
}

Eigen::Vector3f KeyFrame::GetCameraCenter() const {
    std::shared_lock lock(pose_mutex_);
    return T_wc_.translation();
}

void KeyFrame::AddMapPoint(const std::shared_ptr<MapPoint>& mp, int kp_idx) {
    if (kp_idx < 0 || static_cast<std::size_t>(kp_idx) >= map_points_.size()) return;
    std::unique_lock lock(features_mutex_);
    map_points_[kp_idx] = mp;
}

void KeyFrame::EraseMapPointMatch(int kp_idx) {
    if (kp_idx < 0 || static_cast<std::size_t>(kp_idx) >= map_points_.size()) return;
    std::unique_lock lock(features_mutex_);
    map_points_[kp_idx].reset();
}

void KeyFrame::ReplaceMapPointMatch(int kp_idx, const std::shared_ptr<MapPoint>& mp) {
    if (kp_idx < 0 || static_cast<std::size_t>(kp_idx) >= map_points_.size()) return;
    std::unique_lock lock(features_mutex_);
    map_points_[kp_idx] = mp;
}

std::shared_ptr<MapPoint> KeyFrame::GetMapPoint(int kp_idx) const {
    if (kp_idx < 0 || static_cast<std::size_t>(kp_idx) >= map_points_.size()) return nullptr;
    std::shared_lock lock(features_mutex_);
    return map_points_[kp_idx];
}

std::vector<std::shared_ptr<MapPoint>> KeyFrame::GetMapPointMatches() const {
    std::shared_lock lock(features_mutex_);
    return map_points_;
}

std::size_t KeyFrame::TrackedMapPoints(std::size_t min_obs) const {
    std::shared_lock lock(features_mutex_);
    std::size_t count = 0;
    for (const auto& mp : map_points_) {
        if (mp && !mp->IsBad() && mp->NumObservations() >= min_obs) {
            ++count;
        }
    }
    return count;
}

std::shared_ptr<Map> KeyFrame::GetMap() const {
    std::shared_lock lock(conn_mutex_);
    return map_.lock();
}

void KeyFrame::UpdateMap(const std::shared_ptr<Map>& new_map) {
    std::unique_lock lock(conn_mutex_);
    map_ = new_map;
}

void KeyFrame::SetBadFlag() {
    if (is_bad_.exchange(true, std::memory_order_acq_rel)) return;

    std::map<std::uint64_t, CovisEdge> conns;
    std::vector<std::shared_ptr<MapPoint>> mps;
    std::shared_ptr<Map> owner_map;
    std::shared_ptr<KeyFrame> parent;
    {
        std::unique_lock lock1(conn_mutex_);
        std::unique_lock lock2(features_mutex_);
        parent = parent_.lock();
        conns.swap(connected_kfs_);
        ordered_covisibles_.clear();
        mps.swap(map_points_);
        owner_map = map_.lock();
    }

    // 向上跳过已失效的中间父节点，直接相对最近的存活祖先冻结位姿（避免 MapMerge/BA 双重变换）
    int hops = 0;
    while (parent && parent->IsBad() && hops++ < 100) {
        std::shared_lock lock(parent->conn_mutex_);
        auto next = parent->bad_parent_ ? parent->bad_parent_ : parent->parent_.lock();
        if (!next) break;
        parent = std::move(next);
    }

    if (parent && !parent->IsBad()) {
        const Sophus::SE3f T_rp = GetPose() * parent->GetPoseInverse();
        {
            std::unique_lock lock(pose_mutex_);
            T_kf_parent_ = T_rp;
        }
        {
            std::unique_lock lock(conn_mutex_);
            bad_parent_ = std::move(parent);
        }
    }

    for (const auto& [kf_id, edge] : conns) {
        if (auto kf = edge.kf.lock()) kf->EraseConnection(id_);
    }
    for (const auto& mp : mps) {
        if (mp) mp->EraseObservation(id_);
    }
    if (owner_map) {
        owner_map->EraseKeyFrame(id_);
    }
}

void KeyFrame::UpdateBestCovisiblesLocked() {
    struct Entry {
        std::uint64_t id;
        int weight;
        std::weak_ptr<KeyFrame> kf;
    };
    std::vector<Entry> entries;
    entries.reserve(connected_kfs_.size());
    for (const auto& [kf_id, edge] : connected_kfs_) {
        if (auto kf = edge.kf.lock(); kf && !kf->IsBad()) {
            entries.push_back({kf_id, edge.weight, edge.kf});
        }
    }
    // 严格全序：weight 降序，平局按 kf_id 升序（天然确定性）
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return a.weight != b.weight ? a.weight > b.weight : a.id < b.id;
    });

    ordered_covisibles_.clear();
    ordered_covisibles_.reserve(entries.size());
    for (const auto& e : entries) {
        ordered_covisibles_.emplace_back(e.kf, e.weight);
    }
}

void KeyFrame::AddConnection(const std::shared_ptr<KeyFrame>& kf, int weight) {
    if (!kf || kf->Id() == id_) return;
    std::unique_lock lock(conn_mutex_);
    auto& edge = connected_kfs_[kf->Id()];
    if (edge.weight == weight && !edge.kf.expired()) return;
    edge.kf     = kf;
    edge.weight = weight;
    UpdateBestCovisiblesLocked();
}

void KeyFrame::EraseConnection(std::uint64_t kf_id) {
    std::unique_lock lock(conn_mutex_);
    if (connected_kfs_.erase(kf_id) > 0) {
        UpdateBestCovisiblesLocked();
    }
}

void KeyFrame::UpdateConnections() {
    auto mps = GetMapPointMatches();
    std::map<std::uint64_t, CovisEdge> counter;

    for (const auto& mp : mps) {
        if (!mp || mp->IsBad()) continue;
        for (const auto& [obs_kf_id, obs] : mp->GetObservations()) {
            if (obs_kf_id == id_) continue;
            auto kf = obs.kf.lock();
            if (!kf || kf->IsBad()) continue;
            auto& entry = counter[obs_kf_id];
            entry.kf = kf;
            entry.weight += 1;
        }
    }
    if (counter.empty()) return;

    constexpr int kMinCovisWeight = 15;
    std::map<std::uint64_t, CovisEdge> filtered;
    std::uint64_t best_id = 0;
    int best_w = -1;
    std::shared_ptr<KeyFrame> best_kf;

    auto self = shared_from_this();
    for (const auto& [kf_id, edge] : counter) {
        auto kf = edge.kf.lock();
        if (!kf) continue;
        if (edge.weight > best_w || (edge.weight == best_w && kf_id < best_id)) {
            best_w  = edge.weight;
            best_id = kf_id;
            best_kf = kf;
        }
        if (edge.weight >= kMinCovisWeight) {
            filtered[kf_id] = edge;
            kf->AddConnection(self, edge.weight);
        }
    }
    if (filtered.empty() && best_kf) {
        filtered[best_id] = CovisEdge{best_kf, best_w};
        best_kf->AddConnection(self, best_w);
    }

    std::unique_lock lock(conn_mutex_);
    connected_kfs_ = std::move(filtered);
    UpdateBestCovisiblesLocked();

    if (first_connection_ && !ordered_covisibles_.empty()) {
        if (auto p = ordered_covisibles_.front().first.lock()) {
            parent_ = p;
            std::unique_lock p_lock(p->conn_mutex_);
            p->children_[id_] = self;
            first_connection_ = false;
        }
    }
}

std::vector<std::shared_ptr<KeyFrame>> KeyFrame::GetBestCovisibilityKeyFrames(std::size_t n) const {
    std::shared_lock lock(conn_mutex_);
    std::vector<std::shared_ptr<KeyFrame>> out;
    out.reserve(std::min(n, ordered_covisibles_.size()));
    for (const auto& [wkf, w] : ordered_covisibles_) {
        if (auto kf = wkf.lock(); kf && !kf->IsBad()) {
            out.push_back(std::move(kf));
            if (out.size() >= n) break;
        }
    }
    return out;
}

std::vector<std::shared_ptr<KeyFrame>> KeyFrame::GetCovisiblesByWeight(int min_weight) const {
    std::shared_lock lock(conn_mutex_);
    std::vector<std::shared_ptr<KeyFrame>> out;
    for (const auto& [wkf, w] : ordered_covisibles_) {
        if (w < min_weight) break;
        if (auto kf = wkf.lock(); kf && !kf->IsBad()) {
            out.push_back(std::move(kf));
        }
    }
    return out;
}

int KeyFrame::GetWeight(std::uint64_t kf_id) const {
    std::shared_lock lock(conn_mutex_);
    auto it = connected_kfs_.find(kf_id);
    return it != connected_kfs_.end() ? it->second.weight : 0;
}

Sophus::SE3f KeyFrame::GetResolvedPose() const {
    if (!IsBad()) return GetPose();

    Sophus::SE3f T_rel;
    std::shared_ptr<const KeyFrame> curr;
    {
        std::shared_lock lock(pose_mutex_);
        T_rel = T_kf_parent_;
    }
    {
        std::shared_lock lock(conn_mutex_);
        curr = bad_parent_ ? bad_parent_ : parent_.lock();
    }
    if (!curr) return GetPose();

    int hops = 0;
    while (curr && curr->IsBad() && hops++ < 100) {
        Sophus::SE3f step_rel;
        std::shared_ptr<const KeyFrame> next;
        {
            std::shared_lock lock(curr->pose_mutex_);
            step_rel = curr->T_kf_parent_;
        }
        {
            std::shared_lock lock(curr->conn_mutex_);
            next = curr->bad_parent_ ? curr->bad_parent_ : curr->parent_.lock();
        }
        if (!next) break;
        T_rel = T_rel * step_rel;
        curr = std::move(next);
    }
    return curr ? (T_rel * curr->GetPose()) : GetPose();
}

std::shared_ptr<KeyFrame> KeyFrame::GetParent() const {
    std::shared_lock lock(conn_mutex_);
    return parent_.lock();
}

std::vector<int> KeyFrame::GetFeaturesInArea(float x, float y, float radius) const {
    std::vector<int> indices;
    const int min_x = std::max(0, static_cast<int>(std::floor((x - radius) * grid_w_inv_)));
    const int max_x = std::min(kGridCols - 1, static_cast<int>(std::ceil((x + radius) * grid_w_inv_)));
    const int min_y = std::max(0, static_cast<int>(std::floor((y - radius) * grid_h_inv_)));
    const int max_y = std::min(kGridRows - 1, static_cast<int>(std::ceil((y + radius) * grid_h_inv_)));
    if (min_x > max_x || min_y > max_y) return indices;

    for (int gx = min_x; gx <= max_x; ++gx) {
        for (int gy = min_y; gy <= max_y; ++gy) {
            const auto& cell = grid_cells_[gx][gy];  // 修复原版按值拷贝
            for (int idx : cell) {
                if (std::abs(keypoints_[idx].pt.x - x) < radius &&
                    std::abs(keypoints_[idx].pt.y - y) < radius) {
                    indices.push_back(idx);
                }
            }
        }
    }
    return indices;
}

bool KeyFrame::UnprojectPoint(int kp_idx, Eigen::Vector3f& world_pt) const {
    if (kp_idx < 0 || static_cast<std::size_t>(kp_idx) >= depths_.size()) return false;
    const float z = depths_[kp_idx];
    if (!(z > 0.0f)) return false;
    const float x = (keypoints_[kp_idx].pt.x - static_cast<float>(camera_.cx)) * z / static_cast<float>(camera_.fx);
    const float y = (keypoints_[kp_idx].pt.y - static_cast<float>(camera_.cy)) * z / static_cast<float>(camera_.fy);
    world_pt = GetPoseInverse() * Eigen::Vector3f(x, y, z);
    return true;
}

torch::Tensor KeyFrame::GetDescriptorsTensor(torch::Device device) const {
    torch::NoGradGuard no_grad;
    const auto n = static_cast<int64_t>(descriptors_.size());
    if (n == 0) {
        return torch::empty({0, 32}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    }
    // 官方 LibTorch 零拷贝包装（只读视图，拷贝到目标设备时才分配新内存）
    auto cpu_view = torch::from_blob(
        const_cast<std::uint8_t*>(descriptors_.data()->data()),
        {n, 32},
        torch::TensorOptions().dtype(torch::kUInt8));
    return device.is_cpu() ? cpu_view.clone() : cpu_view.to(device, /*non_blocking=*/true);
}

} // namespace ray_gate_slam