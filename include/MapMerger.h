#pragma once

#include "MergeRegistration.h"

#include <sophus/se3.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>

namespace ray_gate_slam {

class Atlas;
class KeyFrame;
class LocalMapping;
class Map;
class PlaceRecognizer;

struct MergeEvent {
    std::uint64_t dst_map_id = 0;
    std::uint64_t src_map_id = 0;
    Sophus::SE3f T_dst_src;  // P_dst = T_dst_src * P_src
};

struct MapMergerConfig {
    float min_place_score = 0.35f;            // PlaceRecognizer 最低召回分数
    std::size_t max_place_candidates = 5;     // 每帧最多验证的跨图候选数
    int fast_accept_inliers = 45;             // 单帧直接通过的强内点门槛
    float fast_accept_rmse_m = 0.04f;         // 单帧直通最大 3D RMSE
    float consistency_trans_tol_m = 0.15f;    // 双帧一致性平移误差上限
    float consistency_rot_tol_deg = 10.0f;    // 双帧一致性旋转误差上限
    std::uint64_t max_consistency_kf_gap = 5; // 双帧一致性最大关键帧 ID 间隔
    bool enable_welding_ba = true;            // 融合后是否执行接缝局部 BA
    MergeRegistrationConfig reg_cfg{};
};

class MapMerger {
public:
    using OnMergedCallback = std::function<void(const MergeEvent&)>;

    MapMerger(std::shared_ptr<Atlas> atlas,
              std::shared_ptr<PlaceRecognizer> recognizer,
              LocalMapping* local_mapper,
              bool synchronous_mode,
              OnMergedCallback on_merged = {},
              MapMergerConfig cfg = {});

    ~MapMerger() = default;
    MapMerger(const MapMerger&) = delete;
    MapMerger& operator=(const MapMerger&) = delete;

    // Seam 契约：调用方不得持有任何 Map::update_mutex_
    void InsertKeyFrame(std::shared_ptr<KeyFrame> kf);

    void Run();
    void RequestFinish();
    bool IsFinished() const noexcept { return finished_.load(std::memory_order_acquire); }

private:
    struct PendingCandidate {
        std::uint64_t src_map_id = 0;
        std::uint64_t dst_map_id = 0;
        std::uint64_t last_curr_kf_id = 0;
        Sophus::SE3f T_dst_src;
    };

    void ProcessOneKeyFrame(const std::shared_ptr<KeyFrame>& curr_kf);

    bool PassTemporalConsistency(std::uint64_t src_map_id,
                                 std::uint64_t dst_map_id,
                                 std::uint64_t curr_kf_id,
                                 const MergeEstimateResult& est);

    bool ExecuteAtomicMerge(const std::shared_ptr<Map>& dst_map,
                            const std::shared_ptr<Map>& src_map,
                            const std::shared_ptr<KeyFrame>& curr_kf,
                            const std::shared_ptr<KeyFrame>& match_kf,
                            const MergeEstimateResult& est);

    void WeldSeamPointsAndConnections(const std::shared_ptr<KeyFrame>& curr_kf,
                                      const std::shared_ptr<KeyFrame>& match_kf,
                                      const std::vector<std::pair<int, int>>& inlier_matches) const;

    std::shared_ptr<Atlas> atlas_;
    std::shared_ptr<PlaceRecognizer> recognizer_;
    LocalMapping* local_mapper_ = nullptr;
    const bool synchronous_mode_ = false;
    OnMergedCallback on_merged_;
    MapMergerConfig cfg_;

    std::optional<PendingCandidate> pending_;

    std::deque<std::shared_ptr<KeyFrame>> kf_queue_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::atomic<bool> finish_requested_{false};
    std::atomic<bool> finished_{true};
};

} // namespace ray_gate_slam