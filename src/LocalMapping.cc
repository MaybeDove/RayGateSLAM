#include "LocalMapping.h"
#include "ORBmatcher.h"
#include "KeyFrame.h"
#include "LoopClosing.h"
#include "Map.h"
#include "MapMerger.h"
#include "MapPoint.h"
#include "Optimizer.h"
#include "InstanceAssociator.h"

#include <chrono>
#include <thread>
#include <unordered_set>

namespace ray_gate_slam {

LocalMapping::LocalMapping(const SystemConfig& config)
    : config_(config) {}

LocalMapping::~LocalMapping() {
    RequestFinish();
}

void LocalMapping::InsertKeyFrame(std::shared_ptr<KeyFrame> kf) {
    if (!kf) return;
    if (config_.mapping.synchronous_local_mapping) {
        ProcessOneKeyFrame(kf);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        new_kf_queue_.push_back(std::move(kf));
    }
    abort_ba_.store(true, std::memory_order_release);
    queue_cv_.notify_one();
}

void LocalMapping::Run() {
    finished_.store(false, std::memory_order_release);

    while (!finish_requested_.load(std::memory_order_acquire)) {
        std::shared_ptr<KeyFrame> current_kf;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            accept_kfs_.store(true, std::memory_order_release);

            queue_cv_.wait(lock, [this]() {
                return !new_kf_queue_.empty() ||
                       stop_requested_.load(std::memory_order_acquire) ||
                       finish_requested_.load(std::memory_order_acquire);
            });

            if (finish_requested_.load(std::memory_order_acquire)) break;

            if (stop_requested_.load(std::memory_order_acquire)) {
                stopped_.store(true, std::memory_order_release);
                queue_cv_.wait(lock, [this]() {
                    return !stop_requested_.load(std::memory_order_acquire) ||
                           finish_requested_.load(std::memory_order_acquire);
                });
                stopped_.store(false, std::memory_order_release);
                continue;
            }

            current_kf = std::move(new_kf_queue_.front());
            new_kf_queue_.pop_front();
            accept_kfs_.store(false, std::memory_order_release);
        }

        if (current_kf) {
            ProcessOneKeyFrame(current_kf);
        }
    }

    finished_.store(true, std::memory_order_release);
}

void LocalMapping::ProcessOneKeyFrame(const std::shared_ptr<KeyFrame>& kf) {
    auto curr_map = kf->GetMap();
    if (!curr_map) return;

    AssociateAndInsertKeyFrame(kf);
    if (instance_associator_) {
        instance_associator_->AssociateKeyFrame(kf);
    }
    CullRecentMapPoints(kf->Id());

    abort_ba_.store(false, std::memory_order_release);
    auto has_pending = [this]() {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        return !new_kf_queue_.empty();
    };

    if (!has_pending()) {
        SearchInNeighbors(kf);
    }

    if (!has_pending() && !stop_requested_.load(std::memory_order_acquire)) {
        if (curr_map->NumKeyFrames() > 2) {
            Optimizer::LocalBundleAdjustment(kf, &abort_ba_, curr_map);
        }
        if (!has_pending()) {
            CullRedundantKeyFrames(kf);
        }
    }

    // 此时不持有任何 Map::update_mutex_，满足 MapMerger / LoopClosing seam 契约
    if (map_merger_) {
        map_merger_->InsertKeyFrame(kf);
    }
    if (loop_closer_) {
        loop_closer_->InsertKeyFrame(kf);
    }
}

void LocalMapping::AssociateAndInsertKeyFrame(const std::shared_ptr<KeyFrame>& kf) {
    const auto matches = kf->GetMapPointMatches();
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const auto& mp = matches[i];
        if (!mp || mp->IsBad()) continue;
        if (!mp->IsInKeyFrame(kf->Id())) {
            mp->AddObservation(kf, static_cast<int>(i));
            mp->UpdateNormalAndDepth();
            mp->ComputeDistinctiveDescriptor();
        } else {
            recent_map_points_.push_back(mp);
        }
    }
    kf->UpdateConnections();
}

void LocalMapping::CullRecentMapPoints(std::uint64_t current_kf_id) {
    constexpr std::size_t kMinObs = 1;
    std::vector<std::weak_ptr<MapPoint>> survivors;
    survivors.reserve(recent_map_points_.size());

    for (const auto& wmp : recent_map_points_) {
        auto mp = wmp.lock();
        if (!mp || mp->IsBad()) continue;

        const std::int64_t age =
            static_cast<std::int64_t>(current_kf_id) - static_cast<std::int64_t>(mp->FirstKeyFrameId());
        if (mp->GetFoundRatio() < 0.25f || (age >= 2 && mp->NumObservations() <= kMinObs)) {
            mp->SetBadFlag();
        } else if (age < 3) {
            survivors.push_back(wmp);
        }
    }
    recent_map_points_ = std::move(survivors);
}

void LocalMapping::SearchInNeighbors(const std::shared_ptr<KeyFrame>& kf) {
    std::unordered_set<std::uint64_t> visited_kfs{kf->Id()};
    std::vector<std::shared_ptr<KeyFrame>> target_kfs;

    for (const auto& neigh : kf->GetBestCovisibilityKeyFrames(10)) {
        if (neigh && !neigh->IsBad() && visited_kfs.insert(neigh->Id()).second) {
            target_kfs.push_back(neigh);
        }
    }
    const std::size_t first_ring = target_kfs.size();
    for (std::size_t i = 0; i < first_ring && !abort_ba_.load(std::memory_order_acquire); ++i) {
        for (const auto& second : target_kfs[i]->GetBestCovisibilityKeyFrames(20)) {
            if (second && !second->IsBad() && visited_kfs.insert(second->Id()).second) {
                target_kfs.push_back(second);
            }
        }
    }

    if (target_kfs.empty()) return;

    ORBmatcher matcher;
    const auto kf_mps = kf->GetMapPointMatches();

    // 1. 正向融合：将当前 KF 的地图点投影融合进邻域共视关键帧
    for (const auto& target_kf : target_kfs) {
        if (abort_ba_.load(std::memory_order_acquire)) break;
        matcher.Fuse(target_kf, kf_mps);
    }

    // 2. 反向融合：收集邻域关键帧的唯一有效地图点，投影融合回当前 KF
    if (!abort_ba_.load(std::memory_order_acquire)) {
        std::unordered_set<std::uint64_t> visited_mps;
        std::vector<std::shared_ptr<MapPoint>> neigh_mps;
        for (const auto& mp : kf_mps) {
            if (mp && !mp->IsBad()) visited_mps.insert(mp->Id());
        }
        for (const auto& target_kf : target_kfs) {
            for (const auto& mp : target_kf->GetMapPointMatches()) {
                if (mp && !mp->IsBad() && visited_mps.insert(mp->Id()).second) {
                    neigh_mps.push_back(mp);
                }
            }
        }
        if (!neigh_mps.empty()) {
            matcher.Fuse(kf, neigh_mps);
        }
    }

    // 3. 刷新融合后当前 KF 关联地图点的代表性描述子、观测法向量与共视图
    const auto updated_mps = kf->GetMapPointMatches();
    for (const auto& mp : updated_mps) {
        if (mp && !mp->IsBad()) {
            mp->ComputeDistinctiveDescriptor();
            mp->UpdateNormalAndDepth();
        }
    }
    kf->UpdateConnections();
}

void LocalMapping::CullRedundantKeyFrames(const std::shared_ptr<KeyFrame>& kf) {
    auto curr_map = kf->GetMap();
    const auto origin = curr_map ? curr_map->OriginKeyFrame() : nullptr;
    const std::uint64_t origin_id = origin ? origin->Id() : 0;
    const float th_depth = static_cast<float>(config_.camera.th_depth_m());

    int checked = 0;
    for (const auto& local_kf : kf->GetBestCovisibilityKeyFrames(100)) {
        if (++checked > 20 && abort_ba_.load(std::memory_order_acquire)) break;
        if (local_kf->Id() == origin_id || local_kf->IsBad()) continue;

        const auto mps = local_kf->GetMapPointMatches();
        const auto& depths = local_kf->Depths();
        const auto& kps = local_kf->KeyPoints();
        int valid_mps = 0;
        int redundant_obs = 0;

        for (std::size_t i = 0; i < mps.size(); ++i) {
            const auto& mp = mps[i];
            if (!mp || mp->IsBad()) continue;
            if (depths[i] <= 0.0f || depths[i] > th_depth) continue;

            ++valid_mps;
            if (mp->NumObservations() <= 3) continue;

            const int scale_level = kps[i].octave;
            int finer_obs = 0;
            for (const auto& [obs_kf_id, obs] : mp->GetObservations()) {
                if (obs_kf_id == local_kf->Id()) continue;
                auto other_kf = obs.kf.lock();
                if (!other_kf || other_kf->IsBad()) continue;
                if (other_kf->KeyPoints()[obs.kp_idx].octave <= scale_level + 1) {
                    if (++finer_obs > 3) break;
                }
            }
            if (finer_obs > 3) ++redundant_obs;
        }

        if (valid_mps > 0 && redundant_obs > 0.9f * valid_mps) {
            local_kf->SetBadFlag();
        }
    }
}

void LocalMapping::RequestStop() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        ++stop_count_;
        stop_requested_.store(true, std::memory_order_release);
    }
    abort_ba_.store(true, std::memory_order_release);
    queue_cv_.notify_all();
}

void LocalMapping::Release() {
    bool should_notify = false;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stop_count_ > 0) --stop_count_;
        if (stop_count_ == 0) {
            stop_requested_.store(false, std::memory_order_release);
            should_notify = true;
        }
    }
    if (should_notify) {
        queue_cv_.notify_all();
    }
}

void LocalMapping::RequestFinish() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        finish_requested_.store(true, std::memory_order_release);
    }
    abort_ba_.store(true, std::memory_order_release);
    queue_cv_.notify_all();
}

void LocalMapping::Reset() {
    RequestStop();
    while (!IsStopped() && !IsFinished()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        new_kf_queue_.clear();
        recent_map_points_.clear();
    }
    Release();
}

} // namespace ray_gate_slam