// src/InstanceAssociator.cc
#include "InstanceAssociator.h"

#include "KeyFrame.h"
#include "MapPoint.h"

#include <algorithm>
#include <limits>
#include <unordered_set>

namespace ray_gate_slam {

std::uint64_t InstanceAssociator::SpawnObjectLocked(int cls_id) {
    const std::uint64_t new_id = next_object_id_.fetch_add(1, std::memory_order_relaxed);
    Object3D obj;
    obj.id = new_id;
    obj.cls_id = cls_id;
    objects_.emplace(new_id, std::move(obj));
    return new_id;
}

void InstanceAssociator::MergeObjectsLocked(std::uint64_t keep_id, std::uint64_t drop_id) {
    if (keep_id == drop_id) return;
    auto it_keep = objects_.find(keep_id);
    auto it_drop = objects_.find(drop_id);
    if (it_keep == objects_.end() || it_drop == objects_.end()) return;

    auto& keep_obj = it_keep->second;
    auto& drop_obj = it_drop->second;

    keep_obj.obs_frames += drop_obj.obs_frames;
    keep_obj.map_points.reserve(keep_obj.map_points.size() + drop_obj.map_points.size());

    for (auto& wmp : drop_obj.map_points) {
        if (auto mp = wmp.lock(); mp && !mp->IsBad()) {
            mp->ReplaceInstanceId(drop_id, keep_id);
            keep_obj.map_points.push_back(wmp);
        }
    }
    objects_.erase(it_drop);
}

void InstanceAssociator::AssociateKeyFrame(const std::shared_ptr<KeyFrame>& kf) {
    if (!kf || kf->IsBad()) return;

    const auto& local_ids = kf->KeyPointLocalInstIds();
    const auto& metas     = kf->InstanceMetas();
    const auto  mps       = kf->GetMapPointMatches();
    if (local_ids.size() != mps.size() || metas.empty()) return;

    // 1. 按当前帧 2D local_id 聚合有效地图点；背景点记轻量背景票
    std::unordered_map<std::uint16_t, std::vector<std::shared_ptr<MapPoint>>> groups;
    for (std::size_t i = 0; i < mps.size(); ++i) {
        const auto& mp = mps[i];
        if (!mp || mp->IsBad()) continue;

        const std::uint16_t lid = local_ids[i];
        if (lid == 0) {
            mp->AddSemanticVote(/*cls_id=*/-1, /*score=*/0.2f, /*global_inst_id=*/0);
            continue;
        }
        groups[lid].push_back(mp);
    }
    if (groups.empty()) return;

    std::unique_lock lock(mutex_);

    for (const auto& [lid, group_mps] : groups) {
        auto meta_it = metas.find(lid);
        if (meta_it == metas.end()) continue;
        const int   cls_id = meta_it->second.cls_id;
        const float score  = meta_it->second.score;

        // 2. 统计组内已归属地图点对全局 3D 实例的投票（仅统计同类别实例）
        std::unordered_map<std::uint64_t, int> votes;
        int total_assigned = 0;
        for (const auto& mp : group_mps) {
            const MapPointSemanticState st = mp->GetSemanticState();
            if (st.instance_id == 0) continue;
            auto obj_it = objects_.find(st.instance_id);
            if (obj_it == objects_.end() || obj_it->second.cls_id != cls_id) continue;
            votes[st.instance_id] += 1;
            total_assigned += 1;
        }

        std::uint64_t best_id = 0, second_id = 0;
        int best_votes = 0, second_votes = 0;
        for (const auto& [gid, cnt] : votes) {
            const bool better_than_best =
                (cnt > best_votes) ||
                (cnt == best_votes && (best_id == 0 || gid < best_id));
            if (better_than_best) {
                second_id = best_id;
                second_votes = best_votes;
                best_id = gid;
                best_votes = cnt;
            } else if ((cnt > second_votes) ||
                       (cnt == second_votes && (second_id == 0 || gid < second_id))) {
                second_id = gid;
                second_votes = cnt;
            }
        }

        // 3. 三分支决策：命中已有 / 合并碎片 / 新建全局实例
        std::uint64_t target_gid = 0;
        const bool matched_existing =
            (best_id != 0) &&
            (best_votes >= cfg_.min_vote_points) &&
            (total_assigned > 0) &&
            (static_cast<float>(best_votes) / static_cast<float>(total_assigned) >= cfg_.min_vote_ratio);

        if (matched_existing) {
            target_gid = best_id;
            if (second_id != 0 && second_votes >= cfg_.min_merge_votes) {
                const std::uint64_t keep_id = std::min(best_id, second_id);
                const std::uint64_t drop_id = std::max(best_id, second_id);
                MergeObjectsLocked(keep_id, drop_id);
                target_gid = keep_id;
            }
        } else if (static_cast<int>(group_mps.size()) >= cfg_.min_spawn_points) {
            target_gid = SpawnObjectLocked(cls_id);
        }

        if (target_gid == 0) continue;

        // 4. 反向写回投票并登记地图点
        auto& obj = objects_[target_gid];
        obj.obs_frames += 1;
        for (const auto& mp : group_mps) {
            mp->AddSemanticVote(cls_id, score, target_gid);
            obj.map_points.push_back(mp);
        }
    }
}

std::vector<Object3D> InstanceAssociator::GetActiveObjects(int min_points) const {
    std::shared_lock lock(mutex_);
    std::vector<Object3D> result;
    result.reserve(objects_.size());

    for (const auto& [gid, obj] : objects_) {
        Eigen::Vector3f bmin(std::numeric_limits<float>::max(),
                             std::numeric_limits<float>::max(),
                             std::numeric_limits<float>::max());
        Eigen::Vector3f bmax(std::numeric_limits<float>::lowest(),
                             std::numeric_limits<float>::lowest(),
                             std::numeric_limits<float>::lowest());

        std::unordered_set<std::uint64_t> seen_mp_ids;
        std::vector<std::weak_ptr<MapPoint>> valid_mps;
        valid_mps.reserve(obj.map_points.size());

        for (const auto& wmp : obj.map_points) {
            auto mp = wmp.lock();
            if (!mp || mp->IsBad()) continue;
            if (mp->GetSemanticState().instance_id != gid) continue;
            if (!seen_mp_ids.insert(mp->Id()).second) continue;

            const Eigen::Vector3f p = mp->GetWorldPos();
            bmin = bmin.cwiseMin(p);
            bmax = bmax.cwiseMax(p);
            valid_mps.push_back(wmp);
        }

        if (static_cast<int>(valid_mps.size()) < min_points) continue;

        Object3D out;
        out.id         = obj.id;
        out.cls_id     = obj.cls_id;
        out.obs_frames = obj.obs_frames;
        out.bbox_min   = bmin;
        out.bbox_max   = bmax;
        out.map_points = std::move(valid_mps);
        result.push_back(std::move(out));
    }
    return result;
}

} // namespace ray_gate_slam