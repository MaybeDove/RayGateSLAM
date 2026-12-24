#include "LoopClosing.h"
#include "Map.h"
#include "KeyFrame.h"
#include "LocalMapping.h"
#include "MapPoint.h"
#include "MergeRegistration.h"

#include <Eigen/Geometry>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <unordered_map>

namespace ray_gate_slam {
namespace {

constexpr int kMinMapKeyFramesForLoop = 15;
constexpr std::uint64_t kMinLoopKfGap = 25;

struct PoseGraphEdge {
    int i;                  // 源关键帧索引
    int j;                  // 目标关键帧索引
    Sophus::SE3d Z_ji;      // 相对位姿观测：T_j * T_i^{-1}
    double weight;          // 边权重（里程计 / 共视 / 闭环）
    bool is_loop = false;   // 是否为闭环边（启用 DCS 鲁棒核）
};

// 纯 Eigen Sparse + Sophus SE(3) 左扰动高斯-牛顿 / LM 位姿图优化（闭环边启用显式 DCS）
bool OptimizePoseGraph(std::vector<Sophus::SE3d>& poses,
                       const std::vector<PoseGraphEdge>& edges,
                       int fixed_idx,
                       const LoopClosingConfig& lc_cfg,
                       int max_iters = 12) {
    const int n = static_cast<int>(poses.size());
    if (n < 2 || edges.empty()) return false;

    const int dim = 6 * n;
    using Mat6d = Eigen::Matrix<double, 6, 6>;
    using Vec6d = Eigen::Matrix<double, 6, 1>;

    double lambda = 1e-4;
    for (int iter = 0; iter < max_iters; ++iter) {
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(edges.size() * 4 * 36 + dim);
        Eigen::VectorXd b = Eigen::VectorXd::Zero(dim);

        auto add_block = [&](int r_idx, int c_idx, const Mat6d& M) {
            const int r0 = 6 * r_idx;
            const int c0 = 6 * c_idx;
            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 6; ++c) {
                    triplets.emplace_back(r0 + r, c0 + c, M(r, c));
                }
            }
        };

        for (const auto& edge : edges) {
            const Sophus::SE3d E = edge.Z_ji.inverse() * poses[edge.j] * poses[edge.i].inverse();
            const Vec6d err = E.log();
            if (!err.allFinite()) continue;

            // 左扰动雅可比：e(dx) ~= e + Ad(Z_ji^{-1}) * dx_j - Ad(E) * dx_i
            const Mat6d J_i = -E.Adj();
            const Mat6d J_j = edge.Z_ji.inverse().Adj();

            double w = edge.weight;
            if (edge.is_loop) {
                const double s = LoopClosing::ComputeDcsScale(err, lc_cfg);
                w *= (s * s);
            }
            if (!(w > 0.0)) continue;

            add_block(edge.i, edge.i, w * J_i.transpose() * J_i);
            add_block(edge.j, edge.j, w * J_j.transpose() * J_j);
            add_block(edge.i, edge.j, w * J_i.transpose() * J_j);
            add_block(edge.j, edge.i, w * J_j.transpose() * J_i);

            b.segment<6>(6 * edge.i) += w * J_i.transpose() * err;
            b.segment<6>(6 * edge.j) += w * J_j.transpose() * err;
        }

        // 固定锚点关键帧（强先验）+ LM 阻尼
        for (int k = 0; k < dim; ++k) {
            triplets.emplace_back(k, k, lambda);
        }
        for (int d = 0; d < 6; ++d) {
            triplets.emplace_back(6 * fixed_idx + d, 6 * fixed_idx + d, 1e9);
        }

        Eigen::SparseMatrix<double> H(dim, dim);
        H.setFromTriplets(triplets.begin(), triplets.end());

        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solver.compute(H);
        if (solver.info() != Eigen::Success) {
            lambda *= 10.0;
            continue;
        }

        const Eigen::VectorXd dx = solver.solve(-b);
        if (solver.info() != Eigen::Success || !dx.allFinite()) {
            lambda *= 10.0;
            continue;
        }

        for (int k = 0; k < n; ++k) {
            if (k == fixed_idx) continue;
            poses[k] = Sophus::SE3d::exp(dx.segment<6>(6 * k)) * poses[k];
        }

        if (dx.norm() < 1e-5) break;
    }
    return true;
}

} // namespace

double LoopClosing::ComputeDcsScale(const Sophus::SE3d::Tangent& err, const LoopClosingConfig& cfg) noexcept {
    if (!cfg.use_dcs) return 1.0;
    if (!err.allFinite() || !(cfg.dcs_phi > 0.0)) return 0.0;

    // Sophus::SE3d::log() 布局：[0..2] = rho (平移切向量), [3..5] = phi (旋转切向量)
    const double e2 = cfg.dcs_scale_rotation
        ? (err.head<3>().squaredNorm() +
           (cfg.dcs_rot_scale_m * cfg.dcs_rot_scale_m) * err.tail<3>().squaredNorm())
        : err.squaredNorm();

    if (!std::isfinite(e2)) return 0.0;
    if (e2 <= cfg.dcs_phi) return 1.0;
    return (2.0 * cfg.dcs_phi) / (cfg.dcs_phi + e2);
}

LoopClosing::LoopClosing(std::shared_ptr<LocalMapping> local_mapper,
                         std::shared_ptr<PlaceRecognizer> place_recognizer,
                         const SystemConfig& config)
    : local_mapper_(std::move(local_mapper)),
      place_recognizer_(std::move(place_recognizer)),
      config_(config) {}

LoopClosing::~LoopClosing() {
    RequestFinish();
}

void LoopClosing::InsertKeyFrame(std::shared_ptr<KeyFrame> kf) {
    if (!kf || kf->IsBad()) return;

    // 同步模式：直接在调用线程内执行回环检测与矫正，消除与 Tracking 的线程竞态
    if (config_.mapping.synchronous_local_mapping) {  // 以 SystemConfig 中 Mapping.Synchronous 对应字段为准
        ProcessKeyFrame(kf);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        queue_.push_back(std::move(kf));
    }
    queue_cv_.notify_one();
}

void LoopClosing::ProcessKeyFrame(const std::shared_ptr<KeyFrame>& current_kf) {
    if (!current_kf || current_kf->IsBad()) return;

    auto kf_map = current_kf->GetMap();
    if (config_.loop_closing.enabled && kf_map &&
        kf_map->NumKeyFrames() >= static_cast<std::size_t>(kMinMapKeyFramesForLoop) &&
        (current_kf->Id() > last_loop_kf_id_ + kMinLoopKfGap)) {
        LoopCandidateMatch match;
        if (DetectLoop(current_kf, match)) {
            ApplyLoopCorrection(current_kf, match);
            last_loop_kf_id_ = current_kf->Id();
        }
    }
}

void LoopClosing::Reset() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    queue_.clear();
    loop_edges_.clear();
    last_loop_kf_id_ = 0;
    if (place_recognizer_) place_recognizer_->Clear();
}

void LoopClosing::RequestFinish() {
    finish_requested_.store(true, std::memory_order_release);
    queue_cv_.notify_all();
}

void LoopClosing::Run() {
    finished_.store(false, std::memory_order_release);

    while (!finish_requested_.load(std::memory_order_acquire)) {
        std::shared_ptr<KeyFrame> current_kf;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]() {
                return !queue_.empty() || finish_requested_.load(std::memory_order_acquire);
            });
            if (finish_requested_.load(std::memory_order_acquire)) break;
            current_kf = std::move(queue_.front());
            queue_.pop_front();
        }

        ProcessKeyFrame(current_kf);
    }

    finished_.store(true, std::memory_order_release);
}

bool LoopClosing::DetectLoop(const std::shared_ptr<KeyFrame>& current_kf,
                             LoopCandidateMatch& out_match) const {
    if (!place_recognizer_ || !current_kf) return false;
    auto cur_map = current_kf->GetMap();
    if (!cur_map) return false;

    const auto candidates = place_recognizer_->FindLoopCandidates(current_kf, /*max_candidates=*/5);
    if (candidates.empty()) return false;

    MergeRegistrationConfig reg_cfg;
    reg_cfg.min_inliers = 35;
    reg_cfg.max_rmse_m  = 0.035f;

    for (const auto& cand : candidates) {
        if (!cand.kf || cand.kf->IsBad()) continue;
        // 严格同图隔离 + 强制时间间隔（避免近邻帧伪回环与跨图串扰）
        if (cand.kf->GetMap() != cur_map) continue;
        if (current_kf->Id() <= cand.kf->Id() + kMinLoopKfGap) continue;

        const MergeEstimateResult reg = EstimateMergeSE3(*current_kf, *cand.kf, reg_cfg);
        if (!reg.valid) continue;

        // T_dst_src 满足 p_w_match = T_dst_src * p_w_cur
        // 转换为相机系相对观测：T_cur_match = T_cw_cur * T_dst_src^{-1} * T_cw_match^{-1}
        const Sophus::SE3f T_cur_match =
            current_kf->GetPose() * reg.T_dst_src.inverse() * cand.kf->GetPose().inverse();
        out_match = {cand.kf, T_cur_match, reg.inliers};
        return true;
    }
    return false;
}

void LoopClosing::ApplyLoopCorrection(const std::shared_ptr<KeyFrame>& current_kf,
                                      const LoopCandidateMatch& loop_match) {
    // RAII 暂停守卫：确保任何返回/异常路径都精确配对 Release()
    struct ScopedLocalMapperStop {
        LocalMapping* lm = nullptr;
        explicit ScopedLocalMapperStop(LocalMapping* mapper) : lm(mapper) {
            if (lm) lm->RequestStop();
        }
        ~ScopedLocalMapperStop() {
            if (lm) lm->Release();
        }
        ScopedLocalMapperStop(const ScopedLocalMapperStop&) = delete;
        ScopedLocalMapperStop& operator=(const ScopedLocalMapperStop&) = delete;
    };

    const bool sync_mode = config_.mapping.synchronous_local_mapping;
    ScopedLocalMapperStop lm_guard(sync_mode ? nullptr : local_mapper_.get());

    // 1. 仅异步模式下等待 LocalMapping 后台线程进入暂停态
    if (!sync_mode && local_mapper_) {
        while (!local_mapper_->IsStopped() && !local_mapper_->IsFinished()) {
            if (finish_requested_.load(std::memory_order_acquire)) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    auto active_map = current_kf->GetMap();
    if (!active_map) return;

    // 2. 收集当前地图全部有效关键帧并按 ID 排序
    std::vector<std::shared_ptr<KeyFrame>> all_kfs;
    for (const auto& kf : active_map->GetAllKeyFrames()) {
        if (kf && !kf->IsBad()) all_kfs.push_back(kf);
    }
    std::sort(all_kfs.begin(), all_kfs.end(),
              [](const auto& a, const auto& b) { return a->Id() < b->Id(); });

    std::unordered_map<std::uint64_t, int> kf_to_idx;
    kf_to_idx.reserve(all_kfs.size());
    std::vector<Sophus::SE3d> orig_poses;
    std::vector<Sophus::SE3d> opt_poses;
    orig_poses.reserve(all_kfs.size());
    opt_poses.reserve(all_kfs.size());

    for (std::size_t idx = 0; idx < all_kfs.size(); ++idx) {
        kf_to_idx[all_kfs[idx]->Id()] = static_cast<int>(idx);
        const Sophus::SE3d T_cw = all_kfs[idx]->GetPose().cast<double>();
        orig_poses.push_back(T_cw);
        opt_poses.push_back(T_cw);
    }

    auto it_cur = kf_to_idx.find(current_kf->Id());
    auto it_match = kf_to_idx.find(loop_match.matched_kf->Id());
    if (it_cur == kf_to_idx.end() || it_match == kf_to_idx.end()) return;

    // 3. 构建 Essential Graph 边集：顺序边 + 强共视边 + 历史/当前闭环边
    const PersistentLoopEdge new_loop_edge{
        loop_match.matched_kf->Id(),
        current_kf->Id(),
        loop_match.T_cur_match.cast<double>()};

    std::vector<PersistentLoopEdge> persisted_snapshot;
    if (config_.loop_closing.persistent_loops) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        persisted_snapshot = loop_edges_;
    }

    std::vector<PoseGraphEdge> edges;
    edges.reserve(all_kfs.size() * 4 + persisted_snapshot.size() + 1);

    for (int i = 1; i < static_cast<int>(all_kfs.size()); ++i) {
        const Sophus::SE3d Z_ji = orig_poses[i] * orig_poses[i - 1].inverse();
        edges.push_back({i - 1, i, Z_ji, 1.0, false});
    }

    for (int i = 0; i < static_cast<int>(all_kfs.size()); ++i) {
        for (const auto& cov_kf : all_kfs[i]->GetBestCovisibilityKeyFrames(3)) {
            if (!cov_kf || cov_kf->IsBad()) continue;
            auto it_cov = kf_to_idx.find(cov_kf->Id());
            if (it_cov == kf_to_idx.end() || it_cov->second <= i) continue;
            const int j = it_cov->second;
            const Sophus::SE3d Z_ji = orig_poses[j] * orig_poses[i].inverse();
            edges.push_back({i, j, Z_ji, 0.5, false});
        }
    }

    for (const auto& le : persisted_snapshot) {
        auto it_m = kf_to_idx.find(le.match_kf_id);
        auto it_c = kf_to_idx.find(le.cur_kf_id);
        if (it_m != kf_to_idx.end() && it_c != kf_to_idx.end()) {
            edges.push_back({it_m->second, it_c->second, le.T_cur_match, 2.0, true});
        }
    }
    edges.push_back({it_match->second, it_cur->second, new_loop_edge.T_cur_match, 2.0, true});

    // 4. 执行全局 6-DoF 位姿图优化（固定地图原点关键帧 0，保持多轮闭环坐标系稳定）
    if (!OptimizePoseGraph(opt_poses, edges, /*fixed_idx=*/0, config_.loop_closing, /*max_iters=*/12)) {
        return;
    }

    // 仅在位姿图优化成功后才持久化新闭环边（避免失败边污染后续闭环）
    if (config_.loop_closing.persistent_loops) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        loop_edges_.push_back(new_loop_edge);
    }

    // 5. 原子更新全部关键帧位姿，并按参考关键帧同步更新全部地图点
    auto map_lock = active_map->AcquireUpdateLock();
    for (std::size_t idx = 0; idx < all_kfs.size(); ++idx) {
        all_kfs[idx]->SetPose(opt_poses[idx].cast<float>());
    }

    for (const auto& mp : active_map->GetAllMapPoints()) {
        if (!mp || mp->IsBad()) continue;
        const auto ref_kf = mp->GetReferenceKeyFrame();
        if (!ref_kf || ref_kf->IsBad()) continue;
        auto it_ref = kf_to_idx.find(ref_kf->Id());
        if (it_ref == kf_to_idx.end()) continue;

        const int idx = it_ref->second;
        const Eigen::Vector3d p_c = orig_poses[idx] * mp->GetWorldPos().cast<double>();
        const Eigen::Vector3d p_w_new = opt_poses[idx].inverse() * p_c;
        mp->SetWorldPos(p_w_new.cast<float>());
        mp->UpdateNormalAndDepth();
    }

    active_map->InformBigChange();
    map_lock.unlock();

    for (const auto& kf : all_kfs) {
        kf->UpdateConnections();
    }
}

} // namespace ray_gate_slam