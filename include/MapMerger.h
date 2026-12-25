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
    Sophus::SE3f T_dst_src;
};

struct MapMergerConfig {
    float min_place_score = 0.35f;
    std::size_t max_place_candidates = 5;
    int fast_accept_inliers = 45;
    float fast_accept_rmse_m = 0.04f;
    float consistency_trans_tol_m = 0.15f;
    float consistency_rot_tol_deg = 10.0f;
    std::uint64_t max_consistency_kf_gap = 5;
    bool enable_welding_ba = true;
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