#pragma once

#include "PlaceRecognizer.h"
#include "SystemConfig.h"

#include <sophus/se3.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace ray_gate_slam {

class KeyFrame;
class LocalMapping;

class LoopClosing {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    LoopClosing(std::shared_ptr<LocalMapping> local_mapper,
                std::shared_ptr<PlaceRecognizer> place_recognizer,
                const SystemConfig& config);
    ~LoopClosing();

    LoopClosing(const LoopClosing&) = delete;
    LoopClosing& operator=(const LoopClosing&) = delete;

    void Run();
    void InsertKeyFrame(std::shared_ptr<KeyFrame> kf);
    void Reset();
    void RequestFinish();
    bool IsFinished() const noexcept { return finished_.load(std::memory_order_acquire); }

    // 显式 DCS 尺度因子 s in [0, 1]（信息矩阵缩放为 s^2）；err 为 Sophus::SE3d::log() ([rho, phi])
    static double ComputeDcsScale(const Sophus::SE3d::Tangent& err, const LoopClosingConfig& cfg) noexcept;

private:
    void ProcessKeyFrame(const std::shared_ptr<KeyFrame>& current_kf);
    
    struct LoopCandidateMatch {
        std::shared_ptr<KeyFrame> matched_kf;
        Sophus::SE3f T_cur_match;
        int inliers = 0;
    };

    struct PersistentLoopEdge {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        std::uint64_t match_kf_id = 0;
        std::uint64_t cur_kf_id   = 0;
        Sophus::SE3d T_cur_match;
    };

    bool DetectLoop(const std::shared_ptr<KeyFrame>& current_kf, LoopCandidateMatch& out_match) const;
    void ApplyLoopCorrection(const std::shared_ptr<KeyFrame>& current_kf,
                             const LoopCandidateMatch& loop_match);

    std::shared_ptr<LocalMapping> local_mapper_;
    std::shared_ptr<PlaceRecognizer> place_recognizer_;
    SystemConfig config_;

    std::deque<std::shared_ptr<KeyFrame>> queue_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;

    std::uint64_t last_loop_kf_id_ = 0;
    std::vector<PersistentLoopEdge> loop_edges_;
    std::atomic<bool> finish_requested_{false};
    std::atomic<bool> finished_{true};
};

} // namespace ray_gate_slam