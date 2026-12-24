#include "MapPoint.h"

#include "KeyFrame.h"
#include "Map.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace ray_gate_slam {

std::atomic<std::uint64_t> MapPoint::next_id_{0};

MapPoint::MapPoint(const Eigen::Vector3f& world_pos,
                   const OrbDescriptor& descriptor,
                   std::shared_ptr<KeyFrame> ref_kf,
                   std::weak_ptr<Map> map)
    : id_(next_id_.fetch_add(1, std::memory_order_relaxed)),
      first_kf_id_(ref_kf ? ref_kf->Id() : 0),
      map_(std::move(map)),
      world_pos_(world_pos),
      ref_kf_(ref_kf),
      descriptor_(descriptor) {}

int MapPoint::HammingDistance(const OrbDescriptor& a, const OrbDescriptor& b) noexcept {
    // 256-bit = 4 x uint64_t，直接走硬件 POPCNT 指令
    std::uint64_t wa[4], wb[4];
    std::memcpy(wa, a.data(), 32);
    std::memcpy(wb, b.data(), 32);
    int dist = 0;
    for (int i = 0; i < 4; ++i) {
        dist += __builtin_popcountll(wa[i] ^ wb[i]);
    }
    return dist;
}

void MapPoint::SetWorldPos(const Eigen::Vector3f& pos) {
    std::unique_lock lock(geom_mutex_);
    world_pos_ = pos;
}

Eigen::Vector3f MapPoint::GetWorldPos() const {
    std::shared_lock lock(geom_mutex_);
    return world_pos_;
}

Eigen::Vector3f MapPoint::GetNormal() const {
    std::shared_lock lock(geom_mutex_);
    return normal_vector_;
}

void MapPoint::AddObservation(const std::shared_ptr<KeyFrame>& kf, int kp_idx) {
    if (!kf || kp_idx < 0) return;
    std::unique_lock lock(obs_mutex_);
    if (is_bad_.load(std::memory_order_relaxed)) return;
    observations_[kf->Id()] = Observation{kf, kp_idx};
    if (ref_kf_.expired()) ref_kf_ = kf;
}

void MapPoint::EraseObservation(std::uint64_t kf_id) {
    bool become_bad = false;
    {
        std::unique_lock lock(obs_mutex_);
        auto it = observations_.find(kf_id);
        if (it == observations_.end()) return;
        observations_.erase(it);

        auto ref = ref_kf_.lock();
        if (!ref || ref->Id() == kf_id) {
            // 修复原版空 map 解引用 Bug：有序 map 首元素即为最小 kf_id
            if (!observations_.empty()) {
                ref_kf_ = observations_.begin()->second.kf;
            } else {
                ref_kf_.reset();
            }
        }
        if (observations_.size() <= 1) {
            become_bad = true;
        }
    }
    if (become_bad) SetBadFlag();
}

int MapPoint::GetIndexInKeyFrame(std::uint64_t kf_id) const {
    std::shared_lock lock(obs_mutex_);
    auto it = observations_.find(kf_id);
    return it != observations_.end() ? it->second.kp_idx : -1;
}

bool MapPoint::IsInKeyFrame(std::uint64_t kf_id) const {
    std::shared_lock lock(obs_mutex_);
    return observations_.find(kf_id) != observations_.end();
}

std::map<std::uint64_t, MapPoint::Observation> MapPoint::GetObservations() const {
    std::shared_lock lock(obs_mutex_);
    return observations_;
}

std::size_t MapPoint::NumObservations() const {
    std::shared_lock lock(obs_mutex_);
    return observations_.size();
}

std::shared_ptr<KeyFrame> MapPoint::GetReferenceKeyFrame() const {
    std::shared_lock lock(obs_mutex_);
    return ref_kf_.lock();
}

std::shared_ptr<MapPoint> MapPoint::GetReplaced() const {
    std::shared_lock lock(obs_mutex_);
    return replaced_;
}

std::shared_ptr<Map> MapPoint::GetMap() const {
    std::shared_lock lock(obs_mutex_);
    return map_.lock();
}

void MapPoint::UpdateMap(const std::shared_ptr<Map>& new_map) {
    std::unique_lock lock(obs_mutex_);
    map_ = new_map;
}

void MapPoint::SetBadFlag() {
    if (is_bad_.exchange(true, std::memory_order_acq_rel)) return;

    std::map<std::uint64_t, Observation> obs_copy;
    std::shared_ptr<Map> owner_map;
    {
        std::unique_lock lock(obs_mutex_);
        obs_copy.swap(observations_);
        owner_map = map_.lock();
    }
    for (const auto& [kf_id, obs] : obs_copy) {
        if (auto kf = obs.kf.lock()) {
            kf->EraseMapPointMatch(obs.kp_idx);
        }
    }
    if (owner_map) {
        owner_map->EraseMapPoint(id_);
    }
}

void MapPoint::Replace(const std::shared_ptr<MapPoint>& replacement) {
    if (!replacement || replacement->Id() == id_) return;
    if (is_bad_.exchange(true, std::memory_order_acq_rel)) return;

    std::map<std::uint64_t, Observation> obs_copy;
    std::shared_ptr<Map> owner_map;
    {
        std::unique_lock lock(obs_mutex_);
        obs_copy.swap(observations_);
        replaced_ = replacement;
        owner_map = map_.lock();
    }

    for (const auto& [kf_id, obs] : obs_copy) {
        auto kf = obs.kf.lock();
        if (!kf) continue;
        if (!replacement->IsInKeyFrame(kf_id)) {
            kf->ReplaceMapPointMatch(obs.kp_idx, replacement);
            replacement->AddObservation(kf, obs.kp_idx);
        } else {
            kf->EraseMapPointMatch(obs.kp_idx);
        }
    }

    replacement->IncreaseFound(found_cnt_.load(std::memory_order_relaxed));
    replacement->IncreaseVisible(visible_cnt_.load(std::memory_order_relaxed));
    replacement->ComputeDistinctiveDescriptor();

    std::unordered_map<int, float> cls_copy;
    std::unordered_map<std::uint64_t, int> inst_copy;
    {
        std::unique_lock lock(sem_mutex_);
        cls_copy.swap(class_votes_);
        inst_copy.swap(inst_votes_);
        cached_sem_ = {};
    }
    if (!cls_copy.empty() || !inst_copy.empty()) {
        std::unique_lock rep_lock(replacement->sem_mutex_);
        for (const auto& [c, s] : cls_copy)  replacement->class_votes_[c] += s;
        for (const auto& [id, n] : inst_copy) replacement->inst_votes_[id] += n;
        replacement->RecomputeCachedSemanticLocked();
    }

    if (owner_map) {
        owner_map->EraseMapPoint(id_);
    }
}

float MapPoint::GetFoundRatio() const noexcept {
    const int vis = visible_cnt_.load(std::memory_order_relaxed);
    return vis > 0 ? static_cast<float>(found_cnt_.load(std::memory_order_relaxed)) / vis : 0.0f;
}

void MapPoint::ComputeDistinctiveDescriptor() {
    if (IsBad()) return;

    std::map<std::uint64_t, Observation> obs_copy;
    {
        std::shared_lock lock(obs_mutex_);
        obs_copy = observations_;
    }
    if (obs_copy.empty()) return;

    std::vector<OrbDescriptor> descs;
    descs.reserve(obs_copy.size());
    for (const auto& [kf_id, obs] : obs_copy) {
        auto kf = obs.kf.lock();
        if (kf && !kf->IsBad()) {
            descs.push_back(kf->GetDescriptor(obs.kp_idx));
        }
    }
    if (descs.empty()) return;

    // 替代原版非法 VLA：使用连续 std::vector 矩阵 + 硬件 POPCNT
    const std::size_t n = descs.size();
    std::vector<int> dists(n * n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const int d = HammingDistance(descs[i], descs[j]);
            dists[i * n + j] = d;
            dists[j * n + i] = d;
        }
    }

    int best_median = std::numeric_limits<int>::max();
    std::size_t best_idx = 0;
    std::vector<int> row(n);
    const std::size_t mid = (n - 1) / 2;
    for (std::size_t i = 0; i < n; ++i) {
        std::copy_n(dists.data() + i * n, n, row.begin());
        std::nth_element(row.begin(), row.begin() + mid, row.end());
        if (row[mid] < best_median) {
            best_median = row[mid];
            best_idx = i;
        }
    }

    std::unique_lock lock(obs_mutex_);
    descriptor_ = descs[best_idx];
}

OrbDescriptor MapPoint::GetDescriptor() const {
    std::shared_lock lock(obs_mutex_);
    return descriptor_;
}

void MapPoint::UpdateNormalAndDepth() {
    if (IsBad()) return;

    std::map<std::uint64_t, Observation> obs_copy;
    std::shared_ptr<KeyFrame> ref_kf;
    {
        std::shared_lock lock(obs_mutex_);
        obs_copy = observations_;
        ref_kf = ref_kf_.lock();
    }
    if (obs_copy.empty() || !ref_kf) return;

    const Eigen::Vector3f pos = GetWorldPos();
    Eigen::Vector3f normal = Eigen::Vector3f::Zero();
    int valid_cnt = 0;
    for (const auto& [kf_id, obs] : obs_copy) {
        auto kf = obs.kf.lock();
        if (!kf || kf->IsBad()) continue;
        Eigen::Vector3f dir = pos - kf->GetCameraCenter();
        const float norm = dir.norm();
        if (norm > 1e-6f) {
            normal += dir / norm;
            ++valid_cnt;
        }
    }
    if (valid_cnt == 0) return;

    const auto it_ref = obs_copy.find(ref_kf->Id());
    if (it_ref == obs_copy.end()) return;

    const float dist = (pos - ref_kf->GetCameraCenter()).norm();
    const float level_scale = ref_kf->GetKeyPointScaleFactor(it_ref->second.kp_idx);
    const float max_scale   = ref_kf->GetMaxScaleFactor();

    std::unique_lock lock(geom_mutex_);
    max_distance_  = dist * level_scale;
    min_distance_  = max_distance_ / max_scale;
    normal_vector_ = (normal / static_cast<float>(valid_cnt)).normalized();
}

float MapPoint::GetMinDistanceInvariance() const {
    std::shared_lock lock(geom_mutex_);
    return 0.8f * min_distance_;
}

float MapPoint::GetMaxDistanceInvariance() const {
    std::shared_lock lock(geom_mutex_);
    return 1.2f * max_distance_;
}

int MapPoint::PredictScale(float current_dist, float log_scale_factor, int n_levels) const {
    return GetGeometrySnapshot().PredictScale(current_dist, log_scale_factor, n_levels);
}

void MapPoint::RecomputeCachedSemanticLocked() {
    // 1. 计算主导类别与置信度占比（平局按 cls_id 升序确定性打破）
    int best_cls = -1;
    float best_score = 0.0f;
    float total_score = 0.0f;

    for (const auto& [cls_id, sc] : class_votes_) {
        total_score += sc;
        if (sc > best_score || (sc == best_score && cls_id < best_cls)) {
            best_score = sc;
            best_cls = cls_id;
        }
    }

    cached_sem_.semantic_class   = best_cls;
    cached_sem_.class_confidence = (total_score > 1e-6f) ? (best_score / total_score) : 0.0f;

    // 若背景占主导，清零对外暴露的实例归属
    if (best_cls < 0) {
        cached_sem_.instance_id = 0;
        return;
    }

    // 2. 计算主导全局 3D 实例 ID（平局按 inst_id 升序确定性打破）
    std::uint64_t best_inst = 0;
    int best_votes = 0;
    for (const auto& [inst_id, cnt] : inst_votes_) {
        if (inst_id == 0) continue;
        if (cnt > best_votes || (cnt == best_votes && (best_inst == 0 || inst_id < best_inst))) {
            best_votes = cnt;
            best_inst = inst_id;
        }
    }
    cached_sem_.instance_id = best_inst;
}

void MapPoint::AddSemanticVote(int cls_id, float score, std::uint64_t global_inst_id) {
    if (IsBad()) return;
    std::unique_lock lock(sem_mutex_);
    if (score > 0.0f) {
        class_votes_[cls_id] += score;
    }
    if (global_inst_id != 0) {
        inst_votes_[global_inst_id] += 1;
    }
    RecomputeCachedSemanticLocked();
}

void MapPoint::ReplaceInstanceId(std::uint64_t old_id, std::uint64_t new_id) {
    if (old_id == 0 || new_id == 0 || old_id == new_id) return;
    std::unique_lock lock(sem_mutex_);
    auto it = inst_votes_.find(old_id);
    if (it == inst_votes_.end()) return;

    inst_votes_[new_id] += it->second;
    inst_votes_.erase(it);
    RecomputeCachedSemanticLocked();
}

MapPointSemanticState MapPoint::GetSemanticState() const {
    std::shared_lock lock(sem_mutex_);
    return cached_sem_;
}

MapPointGeometrySnapshot MapPoint::GetGeometrySnapshot() const {
    std::shared_lock lock(geom_mutex_);
    return {world_pos_, normal_vector_, min_distance_, max_distance_};
}

} // namespace ray_gate_slam