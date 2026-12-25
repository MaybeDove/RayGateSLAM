#include "MapMerger.h"

#include "Atlas.h"
#include "KeyFrame.h"
#include "LocalMapping.h"
#include "Map.h"
#include "MapPoint.h"
#include "Optimizer.h"
#include "PlaceRecognizer.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
#include <unordered_set>

namespace ray_gate_slam {

MapMerger::MapMerger(std::shared_ptr<Atlas> atlas,
                     std::shared_ptr<PlaceRecognizer> recognizer,
                     LocalMapping* local_mapper,
                     bool synchronous_mode,
                     OnMergedCallback on_merged,
                     MapMergerConfig cfg)
    : atlas_(std::move(atlas)),
      recognizer_(std::move(recognizer)),
      local_mapper_(local_mapper),
      synchronous_mode_(synchronous_mode),
      on_merged_(std::move(on_merged)),
      cfg_(cfg) {}

void MapMerger::InsertKeyFrame(std::shared_ptr<KeyFrame> kf) {
    if (!kf || kf->IsBad()) return;
    if (synchronous_mode_) {
        ProcessOneKeyFrame(kf);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        kf_queue_.push_back(std::move(kf));
    }
    queue_cv_.notify_one();
}

void MapMerger::Run() {
    finished_.store(false, std::memory_order_release);

    while (!finish_requested_.load(std::memory_order_acquire)) {
        std::shared_ptr<KeyFrame> curr_kf;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]() {
                return !kf_queue_.empty() || finish_requested_.load(std::memory_order_acquire);
            });
            if (finish_requested_.load(std::memory_order_acquire)) break;
            curr_kf = std::move(kf_queue_.front());
            kf_queue_.pop_front();
        }
        if (curr_kf) {
            ProcessOneKeyFrame(curr_kf);
        }
    }

    finished_.store(true, std::memory_order_release);
}

void MapMerger::RequestFinish() {
    finish_requested_.store(true, std::memory_order_release);
    queue_cv_.notify_all();
}

void MapMerger::ProcessOneKeyFrame(const std::shared_ptr<KeyFrame>& curr_kf) {
    if (!curr_kf || curr_kf->IsBad() || !atlas_ || !recognizer_) return;

    recognizer_->AddKeyFrame(curr_kf);

    if (atlas_->NumMaps() <= 1) {
        pending_.reset();
        return;
    }

    auto src_map = curr_kf->GetMap();
    auto active_map = atlas_->ActiveMap();
    if (!src_map || !active_map || src_map->Id() != active_map->Id()) {
        return;
    }

    const auto cands = recognizer_->FindMergeCandidates(curr_kf, cfg_.max_place_candidates);
    for (const auto& cand : cands) {
        if (!cand.kf || cand.kf->IsBad() || cand.score < cfg_.min_place_score) continue;

        auto dst_map = cand.kf->GetMap();
        if (!dst_map || dst_map->Id() == src_map->Id()) continue;

        const MergeEstimateResult est = EstimateMergeSE3(*curr_kf, *cand.kf, cfg_.reg_cfg);
        if (!est.valid) continue;

        if (!PassTemporalConsistency(src_map->Id(), dst_map->Id(), curr_kf->Id(), est)) {
            continue;
        }

        if (ExecuteAtomicMerge(dst_map, src_map, curr_kf, cand.kf, est)) {
            pending_.reset();
            return;
        }
    }
}

bool MapMerger::PassTemporalConsistency(std::uint64_t src_map_id,
                                        std::uint64_t dst_map_id,
                                        std::uint64_t curr_kf_id,
                                        const MergeEstimateResult& est) {
    if (est.inliers >= cfg_.fast_accept_inliers && est.rmse_m <= cfg_.fast_accept_rmse_m) {
        return true;
    }

    if (pending_ &&
        pending_->src_map_id == src_map_id &&
        pending_->dst_map_id == dst_map_id &&
        curr_kf_id > pending_->last_curr_kf_id &&
        (curr_kf_id - pending_->last_curr_kf_id) <= cfg_.max_consistency_kf_gap) {
        const Sophus::SE3f delta = pending_->T_dst_src.inverse() * est.T_dst_src;
        const float trans_err = delta.translation().norm();
        const float rot_err_deg = delta.so3().log().norm() * 180.0f / static_cast<float>(M_PI);
        if (trans_err <= cfg_.consistency_trans_tol_m && rot_err_deg <= cfg_.consistency_rot_tol_deg) {
            return true;
        }
    }

    pending_ = PendingCandidate{src_map_id, dst_map_id, curr_kf_id, est.T_dst_src};
    return false;
}

void MapMerger::WeldSeamPointsAndConnections(
    const std::shared_ptr<KeyFrame>& curr_kf,
    const std::shared_ptr<KeyFrame>& match_kf,
    const std::vector<std::pair<int, int>>& inlier_matches) const {
    for (const auto& [curr_idx, match_idx] : inlier_matches) {
        auto mp_curr  = curr_kf->GetMapPoint(curr_idx);
        auto mp_match = match_kf->GetMapPoint(match_idx);

        if (mp_match && !mp_match->IsBad()) {
            if (mp_curr && !mp_curr->IsBad() && mp_curr->Id() != mp_match->Id()) {
                mp_curr->Replace(mp_match);
            } else if (!mp_curr && !mp_match->IsInKeyFrame(curr_kf->Id())) {
                curr_kf->AddMapPoint(mp_match, curr_idx);
                mp_match->AddObservation(curr_kf, curr_idx);
            }
        } else if (mp_curr && !mp_curr->IsBad() && !mp_curr->IsInKeyFrame(match_kf->Id())) {
            match_kf->AddMapPoint(mp_curr, match_idx);
            mp_curr->AddObservation(match_kf, match_idx);
        }
    }

    std::unordered_set<std::uint64_t> seen;
    std::vector<std::shared_ptr<KeyFrame>> weld_kfs;
    auto push_kf = [&](const std::shared_ptr<KeyFrame>& kf) {
        if (kf && !kf->IsBad() && seen.insert(kf->Id()).second) {
            weld_kfs.push_back(kf);
        }
    };

    push_kf(curr_kf);
    for (const auto& cov : curr_kf->GetBestCovisibilityKeyFrames(5)) push_kf(cov);
    push_kf(match_kf);
    for (const auto& cov : match_kf->GetBestCovisibilityKeyFrames(5)) push_kf(cov);

    for (const auto& kf : weld_kfs) {
        kf->UpdateConnections();
    }
}

bool MapMerger::ExecuteAtomicMerge(const std::shared_ptr<Map>& dst_map,
                                   const std::shared_ptr<Map>& src_map,
                                   const std::shared_ptr<KeyFrame>& curr_kf,
                                   const std::shared_ptr<KeyFrame>& match_kf,
                                   const MergeEstimateResult& est) {
    if (!dst_map || !src_map || dst_map->Id() == src_map->Id()) return false;

    bool paused_lm = false;
    if (!synchronous_mode_ && local_mapper_) {
        local_mapper_->RequestStop();
        while (!local_mapper_->IsStopped()) {
            if (finish_requested_.load(std::memory_order_acquire)) {
                local_mapper_->Release();
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        paused_lm = true;
    }

    const std::uint64_t dst_id = dst_map->Id();
    const std::uint64_t src_id = src_map->Id();
    bool committed = false;

    {
        auto dual_locks = Map::AcquireDualUpdateLocks(*dst_map, *src_map);

        if (src_map->NumKeyFrames() > 0 && dst_map->NumKeyFrames() > 0) {
            dst_map->Absorb(*src_map, est.T_dst_src);

            WeldSeamPointsAndConnections(curr_kf, match_kf, est.inlier_matches);

            committed = atlas_->CommitMapMerge(dst_id, src_id);

            if (committed && on_merged_) {
                on_merged_(MergeEvent{dst_id, src_id, est.T_dst_src});
            }
        }
    }

    if (committed && cfg_.enable_welding_ba && dst_map->NumKeyFrames() > 2) {
        std::atomic<bool> dummy_abort{false};
        Optimizer::LocalBundleAdjustment(curr_kf, &dummy_abort, dst_map);
    }

    if (paused_lm) {
        local_mapper_->Release();
    }

    if (committed) {
        std::cout << "[MAP-MERGE] Merged map " << src_id << " -> map " << dst_id
                  << " | inliers=" << est.inliers
                  << " rmse=" << est.rmse_m << "m"
                  << " | total_kfs=" << dst_map->NumKeyFrames() << "\n";
    }
    return committed;
}

} // namespace ray_gate_slam