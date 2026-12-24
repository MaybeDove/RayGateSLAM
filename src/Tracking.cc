// src/Tracking.cc
#include "Tracking.h"

#include "Atlas.h"
#include "KeyFrame.h"
#include "LocalMapping.h"
#include "Map.h"
#include "MapPoint.h"
#include "ORBextractor.h"
#include "ORBmatcher.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <unordered_set>

namespace {

inline std::uint16_t SampleInstanceId(const cv::Mat& inst_mask, float x, float y) {
    if (inst_mask.empty()) return 0;
    const int u = static_cast<int>(std::lround(x));
    const int v = static_cast<int>(std::lround(y));
    if (u < 0 || u >= inst_mask.cols || v < 0 || v >= inst_mask.rows) return 0;

    switch (inst_mask.type()) {
        case CV_8UC1:  return static_cast<std::uint16_t>(inst_mask.at<std::uint8_t>(v, u));
        case CV_16UC1: return inst_mask.at<std::uint16_t>(v, u);
        case CV_32SC1: return static_cast<std::uint16_t>(std::max(0, inst_mask.at<int32_t>(v, u)));
        default:       return 0;
    }
}

} // namespace

namespace ray_gate_slam {

Tracking::Tracking(std::shared_ptr<Atlas> atlas,
                   std::shared_ptr<LocalMapping> local_mapper,
                   const SystemConfig& config,
                   std::unique_ptr<IPoseSolver> pose_solver)
    : config_(config),
      atlas_(std::move(atlas)),
      local_mapper_(std::move(local_mapper)),
      pose_solver_(pose_solver ? std::move(pose_solver)
                               : CreatePoseSolver(config.pose_optimizer)),
      orb_extractor_(std::make_unique<ORBextractor>(config.orb)),
      hygiene_(config.hygiene) {}

Tracking::~Tracking() = default;

Sophus::SE3f Tracking::GrabImageRGBD(const cv::Mat& rgb,
                                     const cv::Mat& depth,
                                     const cv::Mat& prior_dynamic_mask,
                                     double timestamp,
                                     const cv::Mat& instance_mask,
                                     const std::vector<SemanticInstance>& semantic_objects) {
    // 1. 灰度转换与深度归一化（统一为 CV_32F 米）
    cv::Mat gray;
    if (rgb.channels() == 3) {
        cv::cvtColor(rgb, gray, config_.camera.is_rgb ? cv::COLOR_RGB2GRAY : cv::COLOR_BGR2GRAY);
    } else if (rgb.channels() == 4) {
        cv::cvtColor(rgb, gray, config_.camera.is_rgb ? cv::COLOR_RGBA2GRAY : cv::COLOR_BGRA2GRAY);
    } else {
        gray = rgb;
    }

    cv::Mat depth_m;
    const double inv_scale = 1.0 / config_.camera.depth_map_factor;
    if (depth.type() != CV_32F || std::abs(inv_scale - 1.0) > 1e-6) {
        depth.convertTo(depth_m, CV_32F, inv_scale);
    } else {
        depth_m = depth;
    }

    // 2. ORB 提取 + DynamicHygiene 距离场特征过滤
    auto ext = orb_extractor_->Extract(gray);
    if (std::getenv("RAYGATE_DUMP_DIR")) {
        debug_raw_kps_    = ext.keypoints;
        debug_prior_mask_ = prior_dynamic_mask.clone();
    }
    hygiene_.FilterKeyPoints(prior_dynamic_mask, orb_extractor_->ScaleFactors(),
                             ext.keypoints, ext.descriptors);

    current_frame_ = Frame(timestamp, config_.camera, config_.orb,
                           std::move(ext.keypoints), std::move(ext.descriptors), depth_m,
                           orb_extractor_->ScaleFactors(),
                           orb_extractor_->InvLevelSigma2());

    // 3. 主跟踪流程
    Track(depth_m, prior_dynamic_mask, instance_mask, semantic_objects);
    return current_frame_.Pose();
}

void Tracking::PopulateKeyFrameSemantics(
    KeyFrameData& kf_data,
    const cv::Mat& instance_mask,
    const std::vector<SemanticInstance>& semantic_objects) const {
    if (instance_mask.empty() || semantic_objects.empty()) return;

    kf_data.kp_local_inst_ids.resize(kf_data.keypoints.size(), 0);
    for (std::size_t i = 0; i < kf_data.keypoints.size(); ++i) {
        kf_data.kp_local_inst_ids[i] =
            SampleInstanceId(instance_mask, kf_data.keypoints[i].pt.x, kf_data.keypoints[i].pt.y);
    }
    for (const auto& obj : semantic_objects) {
        if (obj.cls_id == 0) continue;  // 先验动态类（person）不进入 3D 静态实例地图
        kf_data.inst_metas[obj.id] = {obj.id, obj.cls_id, obj.score};
    }
}

void Tracking::Track(const cv::Mat& depth_m,
                     const cv::Mat& prior_dynamic_mask,
                     const cv::Mat& instance_mask,
                     const std::vector<SemanticInstance>& semantic_objects) {
    auto active_map = atlas_->ActiveMap();
    if (state_ == TrackingState::NoImagesYet) {
        state_ = TrackingState::NotInitialized;
    }

    auto map_lock = active_map->AcquireUpdateLock();
    ApplyPendingMergesLocked();

    if (state_ == TrackingState::NotInitialized) {
        auto init_kf = InitializeRGBD(depth_m, prior_dynamic_mask, instance_mask, semantic_objects);
        last_frame_ = current_frame_;
        map_lock.unlock();
        if (init_kf) {
            local_mapper_->InsertKeyFrame(std::move(init_kf));
        }
        return;
    }

    bool ok = false;
    if (state_ == TrackingState::Ok) {
        CheckReplacedInLastFrame();
        if (has_velocity_) {
            ok = TrackWithMotionModel();
            if (!ok) ok = TrackReferenceKeyFrame();
        } else {
            ok = TrackReferenceKeyFrame();
        }
    } else if (state_ == TrackingState::RecentlyLost) {
        ok = RelocalizeRecentKeyFrames();
        if (!ok && (current_frame_.Timestamp() - lost_timestamp_) > 3.0) {
            state_ = TrackingState::Lost;
        }
    }

    cv::Mat freespace_conflict_mask;
    if (ok) {
        ok = TrackLocalMap(depth_m, freespace_conflict_mask);
    }

    // 物理速度门控
    bool vel_gate_rejected = false;
    if (ok && last_frame_.HasPose() && current_frame_.HasPose()) {
        const double dt = current_frame_.Timestamp() - last_frame_.Timestamp();
        if (dt > 0.0 && dt < 0.5) {
            const Sophus::SE3f delta = current_frame_.Pose() * last_frame_.PoseInverse();
            const float trans_jump = delta.translation().norm();
            const float rot_jump_deg = delta.so3().log().norm() * 180.0f / static_cast<float>(M_PI);
            const float max_trans = std::max(0.20f, static_cast<float>(2.5 * dt));
            const float max_rot   = std::max(15.0f, static_cast<float>(180.0 * dt));
            if (trans_jump > max_trans || rot_jump_deg > max_rot) {
                ok = false;
                vel_gate_rejected = true;
            }
        }
    }

    if (ok) {
        consecutive_vel_rejects_ = 0;
        state_ = TrackingState::Ok;
    } else if (state_ == TrackingState::Ok) {
        if (vel_gate_rejected && ++consecutive_vel_rejects_ < 3) {
            has_velocity_ = false;
        } else {
            consecutive_vel_rejects_ = 0;
            state_ = TrackingState::RecentlyLost;
            lost_timestamp_ = current_frame_.Timestamp();
        }
    }

    std::shared_ptr<KeyFrame> kf_to_insert;
    if (ok) {
        if (last_frame_.HasPose() && current_frame_.HasPose()) {
            velocity_ = current_frame_.Pose() * last_frame_.PoseInverse();
            has_velocity_ = true;
        } else {
            has_velocity_ = false;
        }

        if (NeedNewKeyFrame()) {
            kf_to_insert = CreateNewKeyFrame(depth_m, prior_dynamic_mask,
                                             freespace_conflict_mask, instance_mask, semantic_objects);
        }

        auto& mps = current_frame_.MapPoints();
        const auto& outs = current_frame_.Outliers();
        for (std::size_t i = 0; i < mps.size(); ++i) {
            if (mps[i] && outs[i]) mps[i].reset();
        }
    } else if (state_ == TrackingState::Lost) {
        consecutive_vel_rejects_ = 0;
        map_lock.unlock();
        if (active_map->NumKeyFrames() <= 10) {
            atlas_->ClearActiveMap();
        } else {
            atlas_->CreateNewMap();
        }
        state_ = TrackingState::NoImagesYet;
        has_velocity_ = false;
        ref_kf_.reset();
        last_kf_.reset();
        return;
    }

    if (ok && current_frame_.HasPose() && ref_kf_) {
        trajectory_.push_back({current_frame_.Timestamp(),
                               current_frame_.Pose() * ref_kf_->GetPoseInverse(),
                               ref_kf_,
                               false});
        last_frame_ = current_frame_;
    }

    if (map_lock.owns_lock()) {
        map_lock.unlock();
    }
    if (kf_to_insert) {
        local_mapper_->InsertKeyFrame(std::move(kf_to_insert));
    }
}

bool Tracking::SolveAndFilterPose(int min_inliers) {
    const PoseSolveOutput out = pose_solver_->Solve(current_frame_);
    auto& mps  = current_frame_.MapPoints();
    auto& outs = current_frame_.Outliers();
    int valid_map_matches = 0;
    for (std::size_t i = 0; i < mps.size(); ++i) {
        if (!mps[i]) continue;
        if (outs[i]) {
            mps[i].reset();
            outs[i] = 0;
        } else if (mps[i]->NumObservations() > 0) {
            ++valid_map_matches;
        }
    }
    return out.inliers >= min_inliers && valid_map_matches >= min_inliers;
}

std::shared_ptr<KeyFrame> Tracking::InitializeRGBD(
    const cv::Mat& depth_m,
    const cv::Mat& prior_dynamic_mask,
    const cv::Mat& instance_mask,
    const std::vector<SemanticInstance>& semantic_objects) {
    if (current_frame_.NumKeyPoints() <= 100) return nullptr;

    current_frame_.SetPose(Sophus::SE3f());
    auto active_map = atlas_->ActiveMap();

    KeyFrameData kf_data = current_frame_.ToKeyFrameData();
    PopulateKeyFrameSemantics(kf_data, instance_mask, semantic_objects);
    auto init_kf = std::make_shared<KeyFrame>(std::move(kf_data), active_map);
    active_map->AddKeyFrame(init_kf);

    const auto birth_gate = hygiene_.MakeBirthGate(depth_m, prior_dynamic_mask);

    const auto& kps    = current_frame_.KeyPoints();
    const auto& depths = current_frame_.Depths();
    const auto& descs  = current_frame_.Descriptors();
    auto& frame_mps    = current_frame_.MapPoints();

    for (std::size_t i = 0; i < current_frame_.NumKeyPoints(); ++i) {
        if (!(depths[i] > 0.0f) || !birth_gate.Allows(kps[i].pt)) continue;

        Eigen::Vector3f x3d;
        if (!current_frame_.UnprojectPoint(static_cast<int>(i), x3d)) continue;

        auto mp = std::make_shared<MapPoint>(x3d, descs[i], init_kf, active_map);
        mp->AddObservation(init_kf, static_cast<int>(i));
        init_kf->AddMapPoint(mp, static_cast<int>(i));
        mp->UpdateNormalAndDepth();
        active_map->AddMapPoint(mp);
        frame_mps[i] = std::move(mp);
    }

    last_kf_          = init_kf;
    ref_kf_           = init_kf;
    last_kf_frame_id_ = current_frame_.Id();
    local_kfs_        = {init_kf};
    local_mps_        = active_map->GetAllMapPoints();
    active_map->SetReferenceMapPoints(local_mps_);
    state_ = TrackingState::Ok;
    return init_kf;
}

void Tracking::CheckReplacedInLastFrame() {
    auto& mps = last_frame_.MapPoints();
    for (auto& mp : mps) {
        if (!mp) continue;
        if (auto rep = mp->GetReplaced()) mp = std::move(rep);
    }
}

bool Tracking::TrackWithMotionModel() {
    current_frame_.SetPose(velocity_ * last_frame_.Pose());
    std::fill(current_frame_.MapPoints().begin(), current_frame_.MapPoints().end(), nullptr);

    ORBmatcher matcher(0.9f, true);
    int n_matches = matcher.SearchByProjection(current_frame_, last_frame_, 15.0f);
    if (n_matches < 20) {
        std::fill(current_frame_.MapPoints().begin(), current_frame_.MapPoints().end(), nullptr);
        n_matches = matcher.SearchByProjection(current_frame_, last_frame_, 30.0f);
    }
    if (n_matches < 20) return false;

    return SolveAndFilterPose(10);
}

bool Tracking::TrackReferenceKeyFrame() {
    if (!ref_kf_) return false;
    ORBmatcher matcher(0.7f, true);
    std::vector<std::shared_ptr<MapPoint>> matches;
    if (matcher.SearchByReference(ref_kf_, current_frame_, matches) < 15) return false;

    current_frame_.MapPoints() = std::move(matches);
    current_frame_.SetPose(last_frame_.Pose());

    return SolveAndFilterPose(10);
}

bool Tracking::RelocalizeRecentKeyFrames() {
    auto active_map = atlas_->ActiveMap();
    if (!active_map) return false;

    auto all_kfs = active_map->GetAllKeyFrames();
    if (all_kfs.empty()) return false;

    std::sort(all_kfs.begin(), all_kfs.end(),
              [](const auto& a, const auto& b) { return a->Id() > b->Id(); });

    ORBmatcher matcher(0.85f, true);
    const std::size_t max_try = std::min<std::size_t>(all_kfs.size(), 20);

    const auto& cam = current_frame_.Camera();
    const cv::Mat K = (cv::Mat_<double>(3, 3) <<
        cam.fx, 0.0, cam.cx,
        0.0, cam.fy, cam.cy,
        0.0, 0.0, 1.0);
    const cv::Mat dist_coeffs = cv::Mat::zeros(4, 1, CV_64F);

    for (std::size_t k = 0; k < max_try; ++k) {
        const auto& kf = all_kfs[k];
        if (!kf || kf->IsBad()) continue;

        std::vector<std::shared_ptr<MapPoint>> matches;
        if (matcher.SearchByReference(kf, current_frame_, matches) < 12) continue;

        std::vector<cv::Point3f> obj_pts;
        std::vector<cv::Point2f> img_pts;
        obj_pts.reserve(matches.size());
        img_pts.reserve(matches.size());

        const auto& kps = current_frame_.KeyPoints();
        for (std::size_t i = 0; i < matches.size(); ++i) {
            if (!matches[i] || matches[i]->IsBad()) continue;
            const Eigen::Vector3f p = matches[i]->GetWorldPos();
            obj_pts.emplace_back(p.x(), p.y(), p.z());
            img_pts.push_back(kps[i].pt);
        }
        if (obj_pts.size() < 12) continue;

        cv::Mat rvec, tvec, inliers_idx;
        const bool pnp_ok = cv::solvePnPRansac(
            obj_pts, img_pts, K, dist_coeffs, rvec, tvec,
            false, 100, 8.0f, 0.99, inliers_idx, cv::SOLVEPNP_EPNP);
        if (!pnp_ok || inliers_idx.rows < 10) continue;

        cv::Mat R_cv;
        cv::Rodrigues(rvec, R_cv);
        Eigen::Matrix3f R_eig;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R_eig(r, c) = static_cast<float>(R_cv.at<double>(r, c));
            }
        }
        Eigen::Vector3f t_eig(
            static_cast<float>(tvec.at<double>(0)),
            static_cast<float>(tvec.at<double>(1)),
            static_cast<float>(tvec.at<double>(2)));

        current_frame_.MapPoints() = std::move(matches);
        current_frame_.SetPose(Sophus::SE3f(Sophus::SO3f::fitToSO3(R_eig), t_eig));

        if (SolveAndFilterPose(10)) {
            ref_kf_ = kf;
            return true;
        }
    }
    return false;
}

bool Tracking::TrackLocalMap(const cv::Mat& depth_m, cv::Mat& freespace_conflict_mask) {
    UpdateLocalMap();
    SearchLocalPoints(depth_m, freespace_conflict_mask);

    const PoseSolveOutput out = pose_solver_->Solve(current_frame_);
    matches_inliers_ = 0;

    const auto& mps  = current_frame_.MapPoints();
    const auto& outs = current_frame_.Outliers();
    for (std::size_t i = 0; i < mps.size(); ++i) {
        if (mps[i] && !outs[i]) {
            mps[i]->IncreaseFound();
            if (mps[i]->NumObservations() > 0) ++matches_inliers_;
        }
    }

    if (state_ == TrackingState::RecentlyLost && matches_inliers_ > 10) return true;
    return out.inliers >= 20 && matches_inliers_ >= 20;
}

void Tracking::SearchLocalPoints(const cv::Mat& depth_m, cv::Mat& freespace_conflict_mask) {
    // 1. 记录当前帧已匹配的地图点，避免重复投影
    std::unordered_set<std::uint64_t> already_matched;
    already_matched.reserve(current_frame_.MapPoints().size());
    for (auto& mp : current_frame_.MapPoints()) {
        if (!mp) continue;
        if (mp->IsBad()) { mp.reset(); continue; }
        mp->IncreaseVisible();
        already_matched.insert(mp->Id());
    }

    if (local_mps_.empty() || !current_frame_.HasPose()) return;

    // 2. 单遍 Eigen 视锥投影 + Free-Space 深度冲突门控（零张量分配、零重复投影）
    std::vector<FreeSpaceConflict> close_conflicts;
    close_conflicts.reserve(64);

    std::vector<std::pair<std::shared_ptr<MapPoint>, FrustumProjection>> visible_cands;
    visible_cands.reserve(local_mps_.size());

    for (const auto& mp : local_mps_) {
        if (!mp || mp->IsBad() || already_matched.count(mp->Id())) continue;

        auto proj = current_frame_.ProjectToFrustum(*mp, 0.5f);
        if (!proj) continue;

        if (hygiene_.CheckFreeSpaceConflict(proj->u, proj->v, proj->depth, depth_m, close_conflicts)) {
            continue;
        }

        mp->IncreaseVisible();
        visible_cands.emplace_back(mp, *proj);
    }

    freespace_conflict_mask = hygiene_.BuildFreeSpaceMask(
        close_conflicts, depth_m.size(), static_cast<float>(current_frame_.Camera().fx));

    if (const char* dump_dir = std::getenv("RAYGATE_DUMP_DIR")) {
        const char* target_str = std::getenv("RAYGATE_DUMP_FRAME");
        const std::uint64_t target_id = target_str ? std::stoull(target_str) : 0;
        const bool has_fs = !freespace_conflict_mask.empty() && cv::countNonZero(freespace_conflict_mask) > 0;

        if ((target_id != 0 && current_frame_.Id() == target_id) || (target_id == 0 && has_fs)) {
            namespace fs = std::filesystem;
            const fs::path dir = fs::path(dump_dir) / ("frame_" + std::to_string(current_frame_.Id()));
            fs::create_directories(dir);

            if (!debug_prior_mask_.empty())
                cv::imwrite((dir / "prior_mask.png").string(), debug_prior_mask_ * 255);
            if (!freespace_conflict_mask.empty())
                cv::imwrite((dir / "fs_mask.png").string(), freespace_conflict_mask * 255);

            auto save_kps = [](const fs::path& p, const std::vector<cv::KeyPoint>& kps) {
                std::ofstream f(p);
                f << "x,y,octave\n";
                for (const auto& kp : kps) f << kp.pt.x << ',' << kp.pt.y << ',' << kp.octave << '\n';
            };
            save_kps(dir / "kps_raw.csv", debug_raw_kps_);
            save_kps(dir / "kps_kept.csv", current_frame_.KeyPoints());

            std::ofstream f_fs(dir / "fs_conflicts.csv");
            f_fs << "u,v,z_obs\n";
            for (const auto& c : close_conflicts) f_fs << c.u << ',' << c.v << ',' << c.z_obs << '\n';

            std::ofstream f_meta(dir / "meta.json");
            f_meta << "{\"frame_id\":" << current_frame_.Id()
                  << ",\"timestamp\":" << std::fixed << std::setprecision(6) << current_frame_.Timestamp()
                  << ",\"n_conflicts\":" << close_conflicts.size() << "}\n";
        }
    }

    if (!visible_cands.empty()) {
        ORBmatcher matcher(0.8f);
        float radius_factor = 5.0f;
        if (state_ == TrackingState::RecentlyLost) {
            radius_factor = 15.0f;
        } else if (!has_velocity_ || consecutive_vel_rejects_ > 0) {
            radius_factor = 8.0f;
        }
        matcher.SearchByProjection(current_frame_, visible_cands, radius_factor);
    }
}

void Tracking::UpdateLocalMap() {
    UpdateLocalKeyFrames();
    UpdateLocalPoints();
    atlas_->ActiveMap()->SetReferenceMapPoints(local_mps_);
}

void Tracking::UpdateLocalKeyFrames() {
    std::map<std::uint64_t, std::pair<std::shared_ptr<KeyFrame>, int>> votes;
    for (auto& mp : current_frame_.MapPoints()) {
        if (!mp) continue;
        if (mp->IsBad()) { mp.reset(); continue; }
        for (const auto& [kf_id, obs] : mp->GetObservations()) {
            if (auto kf = obs.kf.lock(); kf && !kf->IsBad()) {
                auto& v = votes[kf_id];
                v.first = kf;
                v.second += 1;
            }
        }
    }

    local_kfs_.clear();
    std::unordered_set<std::uint64_t> seen_kfs;
    std::shared_ptr<KeyFrame> best_kf;
    int best_votes = -1;

    for (const auto& [kf_id, entry] : votes) {
        if (entry.second > best_votes) {
            best_votes = entry.second;
            best_kf    = entry.first;
        }
        if (seen_kfs.insert(kf_id).second) {
            local_kfs_.push_back(entry.first);
        }
    }

    const std::size_t base_size = local_kfs_.size();
    for (std::size_t i = 0; i < base_size && local_kfs_.size() < 80; ++i) {
        for (const auto& neigh : local_kfs_[i]->GetBestCovisibilityKeyFrames(10)) {
            if (seen_kfs.insert(neigh->Id()).second) {
                local_kfs_.push_back(neigh);
                break;
            }
        }
        if (auto parent = local_kfs_[i]->GetParent(); parent && !parent->IsBad()) {
            if (seen_kfs.insert(parent->Id()).second) {
                local_kfs_.push_back(parent);
            }
        }
    }

    if (best_kf) ref_kf_ = best_kf;
}

void Tracking::UpdateLocalPoints() {
    local_mps_.clear();
    std::unordered_set<std::uint64_t> seen_mps;

    for (auto it = local_kfs_.rbegin(); it != local_kfs_.rend(); ++it) {
        for (const auto& mp : (*it)->GetMapPointMatches()) {
            if (!mp || mp->IsBad()) continue;
            if (seen_mps.insert(mp->Id()).second) {
                local_mps_.push_back(mp);
            }
        }
    }
}

bool Tracking::NeedNewKeyFrame() const {
    if (only_tracking_ || !ref_kf_) return false;
    if (local_mapper_->IsStopped()) return false;

    const std::size_t n_kfs = atlas_->ActiveMap()->NumKeyFrames();
    const std::size_t min_obs = (n_kfs <= 2) ? 2 : 3;
    const std::size_t ref_matches = ref_kf_->TrackedMapPoints(min_obs);

    const float th_depth = static_cast<float>(config_.camera.th_depth_m());
    int tracked_close = 0, untracked_close = 0;
    const auto& depths = current_frame_.Depths();
    const auto& mps    = current_frame_.MapPoints();
    const auto& outs   = current_frame_.Outliers();

    for (std::size_t i = 0; i < depths.size(); ++i) {
        if (depths[i] > 0.0f && depths[i] < th_depth) {
            if (mps[i] && !outs[i]) ++tracked_close;
            else ++untracked_close;
        }
    }

    const bool need_close = (tracked_close < 100) && (untracked_close > 70);
    const float ref_ratio = (n_kfs < 2) ? 0.4f : 0.75f;
    const bool idle = local_mapper_->AcceptKeyFrames() || config_.mapping.synchronous_local_mapping;
    const auto max_frames = static_cast<std::uint64_t>(std::max(1.0f, config_.camera.fps));

    const bool c1a = current_frame_.Id() >= last_kf_frame_id_ + max_frames;
    const bool c1b = idle;
    const bool c1c = (matches_inliers_ < static_cast<int>(ref_matches * 0.25f)) || need_close;
    const bool c2  = ((matches_inliers_ < static_cast<int>(ref_matches * ref_ratio)) || need_close)
                     && (matches_inliers_ > 15);

    if ((c1a || c1b || c1c) && c2) {
        if (!idle) local_mapper_->InterruptBA();
        return true;
    }
    return false;
}

std::shared_ptr<KeyFrame> Tracking::CreateNewKeyFrame(
    const cv::Mat& depth_m,
    const cv::Mat& prior_dynamic_mask,
    const cv::Mat& freespace_mask,
    const cv::Mat& instance_mask,
    const std::vector<SemanticInstance>& semantic_objects) {
    auto active_map = atlas_->ActiveMap();

    KeyFrameData kf_data = current_frame_.ToKeyFrameData();
    PopulateKeyFrameSemantics(kf_data, instance_mask, semantic_objects);
    auto new_kf = std::make_shared<KeyFrame>(std::move(kf_data), active_map);
    ref_kf_ = new_kf;

    const auto birth_gate = hygiene_.MakeBirthGate(depth_m, prior_dynamic_mask, freespace_mask);

    const auto& depths = current_frame_.Depths();
    std::vector<std::pair<float, int>> depth_idx;
    depth_idx.reserve(depths.size());
    for (std::size_t i = 0; i < depths.size(); ++i) {
        if (depths[i] > 0.0f) depth_idx.emplace_back(depths[i], static_cast<int>(i));
    }
    std::sort(depth_idx.begin(), depth_idx.end());

    const float th_depth = static_cast<float>(config_.camera.th_depth_m());
    const auto& kps   = current_frame_.KeyPoints();
    const auto& descs = current_frame_.Descriptors();
    auto& frame_mps   = current_frame_.MapPoints();

    int created_or_kept = 0;
    for (const auto& [z, idx] : depth_idx) {
        const auto& existing = frame_mps[idx];
        const bool need_create = !existing || existing->NumObservations() == 0;
        if (need_create) {
            if (!birth_gate.Allows(kps[idx].pt)) continue;

            Eigen::Vector3f x3d;
            if (!current_frame_.UnprojectPoint(idx, x3d)) continue;

            auto mp = std::make_shared<MapPoint>(x3d, descs[idx], new_kf, active_map);
            mp->AddObservation(new_kf, idx);
            new_kf->AddMapPoint(mp, idx);
            mp->UpdateNormalAndDepth();
            active_map->AddMapPoint(mp);
            frame_mps[idx] = std::move(mp);
        }
        if (++created_or_kept > 100 && z > th_depth) break;
    }

    const auto kf_mps = new_kf->GetMapPointMatches();
    for (std::size_t i = 0; i < kf_mps.size(); ++i) {
        const auto& mp = kf_mps[i];
        if (!mp || mp->IsBad()) continue;
        if (!mp->IsInKeyFrame(new_kf->Id())) {
            mp->AddObservation(new_kf, static_cast<int>(i));
            mp->UpdateNormalAndDepth();
            mp->ComputeDistinctiveDescriptor();
        }
    }
    new_kf->UpdateConnections();
    active_map->AddKeyFrame(new_kf);

    last_kf_          = new_kf;
    last_kf_frame_id_ = current_frame_.Id();
    return new_kf;
}

void Tracking::EnqueueMapMerge(const MergeEvent& ev) {
    std::lock_guard<std::mutex> lock(merge_events_mutex_);
    pending_merges_.push_back(ev);
}

void Tracking::ApplyPendingMergesLocked() {
    std::deque<MergeEvent> events;
    {
        std::lock_guard<std::mutex> lock(merge_events_mutex_);
        events.swap(pending_merges_);
    }
    for (const auto& ev : events) {
        if (last_frame_.HasPose()) {
            last_frame_.SetPose(last_frame_.Pose() * ev.T_dst_src.inverse());
        }
    }
}

void Tracking::Reset() {
    local_mapper_->Reset();
    atlas_->ClearAll();
    state_        = TrackingState::NoImagesYet;
    has_velocity_ = false;
    ref_kf_.reset();
    last_kf_.reset();
    local_kfs_.clear();
    local_mps_.clear();
    trajectory_.clear();
}

void Tracking::SaveTrajectoryTUM(const std::filesystem::path& path) const {
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open trajectory file: " + path.string());
    }

    const auto origin = atlas_->ActiveMap()->OriginKeyFrame();
    const Sophus::SE3f T_wo = origin ? origin->GetPoseInverse() : Sophus::SE3f();

    ofs << std::fixed;
    for (const auto& rec : trajectory_) {
        if (rec.lost || !rec.ref_kf) continue;

        const Sophus::SE3f T_cw = rec.T_cr * rec.ref_kf->GetResolvedPose() * T_wo;
        const Sophus::SE3f T_wc = T_cw.inverse();
        const Eigen::Vector3f t = T_wc.translation();
        const Eigen::Quaternionf q = T_wc.unit_quaternion();

        ofs << std::setprecision(6) << rec.timestamp << ' '
            << std::setprecision(9) << t.x() << ' ' << t.y() << ' ' << t.z() << ' '
            << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
    }
}

} // namespace ray_gate_slam