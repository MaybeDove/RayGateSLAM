// include/Tracking.h
#pragma once

#include "DynamicHygiene.h"
#include "Frame.h"
#include "MapMerger.h"
#include "PoseSolver.h"
#include "SemanticFrontend.h"
#include "SystemConfig.h"

#include <opencv2/core/mat.hpp>
#include <sophus/se3.hpp>

#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <vector>

namespace ray_gate_slam {

class Atlas;
class KeyFrame;
class LocalMapping;
class MapPoint;
class ORBextractor;

enum class TrackingState : std::uint8_t {
    NoImagesYet = 0,
    NotInitialized,
    Ok,
    RecentlyLost,
    Lost
};

class Tracking {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Tracking(std::shared_ptr<Atlas> atlas,
             std::shared_ptr<LocalMapping> local_mapper,
             const SystemConfig& config,
             std::unique_ptr<IPoseSolver> pose_solver = nullptr);
    ~Tracking();

    Tracking(const Tracking&) = delete;
    Tracking& operator=(const Tracking&) = delete;

    // 主入口：直接接收 SemanticFrontend 产出（零额外 H2D 拷贝）
    Sophus::SE3f GrabImageRGBD(const cv::Mat& rgb,
                               const cv::Mat& depth,
                               const cv::Mat& prior_dynamic_mask,
                               double timestamp,
                               const cv::Mat& instance_mask = {},
                               const std::vector<SemanticInstance>& semantic_objects = {});

    void InformOnlyTracking(bool enabled) noexcept { only_tracking_ = enabled; }
    void Reset();
    void SaveTrajectoryTUM(const std::filesystem::path& path) const;

    TrackingState State() const noexcept { return state_; }
    int LastInliers() const noexcept { return matches_inliers_; }

    // 线程安全接口：供 MapMerger 的 OnMergedCallback 调用（绝不阻塞）
    void EnqueueMapMerge(const MergeEvent& ev);

private:
    struct TrajectoryRecord {
        double timestamp = 0.0;
        Sophus::SE3f T_cr;
        std::shared_ptr<KeyFrame> ref_kf;
        bool lost = false;
    };

    void Track(const cv::Mat& depth_m,
               const cv::Mat& prior_dynamic_mask,
               const cv::Mat& instance_mask,
               const std::vector<SemanticInstance>& semantic_objects);

    std::shared_ptr<KeyFrame> InitializeRGBD(const cv::Mat& depth_m,
                                             const cv::Mat& prior_dynamic_mask,
                                             const cv::Mat& instance_mask,
                                             const std::vector<SemanticInstance>& semantic_objects);

    bool TrackWithMotionModel();
    bool TrackReferenceKeyFrame();
    void UpdateLocalMap();
    void UpdateLocalKeyFrames();
    void UpdateLocalPoints();
    bool NeedNewKeyFrame() const;
    bool RelocalizeRecentKeyFrames();

    std::shared_ptr<KeyFrame> CreateNewKeyFrame(
        const cv::Mat& depth_m,
        const cv::Mat& prior_dynamic_mask,
        const cv::Mat& freespace_mask,
        const cv::Mat& instance_mask,
        const std::vector<SemanticInstance>& semantic_objects);

    void PopulateKeyFrameSemantics(KeyFrameData& kf_data,
                                   const cv::Mat& instance_mask,
                                   const std::vector<SemanticInstance>& semantic_objects) const;

    void CheckReplacedInLastFrame();
    void ApplyPendingMergesLocked();

    bool TrackLocalMap(const cv::Mat& depth_m, cv::Mat& freespace_conflict_mask);
    void SearchLocalPoints(const cv::Mat& depth_m, cv::Mat& freespace_conflict_mask);

    bool SolveAndFilterPose(int min_inliers = 10);

    std::mutex merge_events_mutex_;
    std::deque<MergeEvent> pending_merges_;

    SystemConfig config_;
    std::shared_ptr<Atlas> atlas_;
    std::shared_ptr<LocalMapping> local_mapper_;
    std::unique_ptr<IPoseSolver> pose_solver_;
    std::unique_ptr<ORBextractor> orb_extractor_;
    DynamicHygiene hygiene_;

    TrackingState state_ = TrackingState::NoImagesYet;
    bool only_tracking_  = false;
    bool has_velocity_   = false;
    Sophus::SE3f velocity_;

    Frame current_frame_;
    Frame last_frame_;
    std::shared_ptr<KeyFrame> ref_kf_;
    std::shared_ptr<KeyFrame> last_kf_;
    std::uint64_t last_kf_frame_id_ = 0;
    double lost_timestamp_ = 0.0;
    int matches_inliers_   = 0;
    int consecutive_vel_rejects_ = 0;

    std::vector<std::shared_ptr<KeyFrame>> local_kfs_;
    std::vector<std::shared_ptr<MapPoint>> local_mps_;
    std::vector<TrajectoryRecord> trajectory_;

    std::vector<cv::KeyPoint> debug_raw_kps_;
    cv::Mat debug_prior_mask_;
};

} // namespace ray_gate_slam