#include "Optimizer.h"

#include "Frame.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"

#include "g2o/core/block_solver.h"
#include "g2o/core/hyper_graph_action.h"
#include "g2o/core/optimization_algorithm_levenberg.h"
#include "g2o/core/robust_kernel_impl.h"
#include "g2o/solvers/linear_solver_dense.h"
#include "g2o/solvers/linear_solver_eigen.h"
#include "g2o/types/types_six_dof_expmap.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace ray_gate_slam {
namespace {

constexpr double kChi2Mono   = 5.991;
constexpr double kChi2Stereo = 7.815;

inline g2o::SE3Quat ToG2oSe3(const Sophus::SE3f& T) {
    return g2o::SE3Quat(T.unit_quaternion().cast<double>(), T.translation().cast<double>());
}

inline Sophus::SE3f FromG2oSe3(const g2o::SE3Quat& q) {
    return Sophus::SE3f(q.rotation().cast<float>(), q.translation().cast<float>());
}

// 官方 g2o HyperGraphAction：安全桥接 std::atomic<bool> 到 g2o 的 bool* 停止标志
class AtomicStopAction final : public g2o::HyperGraphAction {
public:
    AtomicStopAction(const std::atomic<bool>* abort_flag, bool* force_stop)
        : abort_flag_(abort_flag), force_stop_(force_stop) {}

    HyperGraphAction* operator()(const g2o::HyperGraph*, Parameters*) override {
        if (abort_flag_ && abort_flag_->load(std::memory_order_acquire)) {
            *force_stop_ = true;
        }
        return this;
    }

private:
    const std::atomic<bool>* abort_flag_;
    bool* force_stop_;
};

} // namespace

int Optimizer::PoseOptimization(Frame& frame) {
    g2o::SparseOptimizer optimizer;
    auto* linear_solver = new g2o::LinearSolverDense<g2o::BlockSolver_6_3::PoseMatrixType>();
    auto* block_solver  = new g2o::BlockSolver_6_3(linear_solver);
    auto* algorithm     = new g2o::OptimizationAlgorithmLevenberg(block_solver);
    optimizer.setAlgorithm(algorithm);

    auto* v_se3 = new g2o::VertexSE3Expmap();
    v_se3->setEstimate(ToG2oSe3(frame.Pose()));
    v_se3->setId(0);
    v_se3->setFixed(false);
    optimizer.addVertex(v_se3);

    const auto& mps     = frame.MapPoints();
    const auto& kps     = frame.KeyPoints();
    const auto& depths  = frame.Depths();
    const auto& inv_s2  = frame.InvLevelSigma2();
    const auto& cam     = frame.Camera();
    auto& outliers      = frame.Outliers();

    const double delta_mono   = std::sqrt(kChi2Mono);
    const double delta_stereo = std::sqrt(kChi2Stereo);
    const double bf           = cam.bf();

    std::vector<std::pair<g2o::EdgeSE3ProjectXYZOnlyPose*, std::size_t>> mono_edges;
    std::vector<std::pair<g2o::EdgeStereoSE3ProjectXYZOnlyPose*, std::size_t>> stereo_edges;
    mono_edges.reserve(mps.size());
    stereo_edges.reserve(mps.size());

    int initial_corrs = 0;
    for (std::size_t i = 0; i < mps.size(); ++i) {
        const auto& mp = mps[i];
        if (!mp || mp->IsBad()) continue;

        ++initial_corrs;
        outliers[i] = 0;

        const double inv_sigma2 = inv_s2[kps[i].octave];
        const Eigen::Vector3d xw = mp->GetWorldPos().cast<double>();
        const float z = depths[i];

        if (z > 0.0f) {
            auto* e = new g2o::EdgeStereoSE3ProjectXYZOnlyPose();
            e->setVertex(0, v_se3);
            const double u = kps[i].pt.x;
            const double v = kps[i].pt.y;
            e->setMeasurement(Eigen::Vector3d(u, v, u - bf / static_cast<double>(z)));
            e->setInformation(Eigen::Matrix3d::Identity() * inv_sigma2);
            auto* rk = new g2o::RobustKernelHuber();
            rk->setDelta(delta_stereo);
            e->setRobustKernel(rk);
            e->fx = cam.fx; e->fy = cam.fy; e->cx = cam.cx; e->cy = cam.cy; e->bf = bf;
            e->Xw = xw;
            optimizer.addEdge(e);
            stereo_edges.emplace_back(e, i);
        } else {
            auto* e = new g2o::EdgeSE3ProjectXYZOnlyPose();
            e->setVertex(0, v_se3);
            e->setMeasurement(Eigen::Vector2d(kps[i].pt.x, kps[i].pt.y));
            e->setInformation(Eigen::Matrix2d::Identity() * inv_sigma2);
            auto* rk = new g2o::RobustKernelHuber();
            rk->setDelta(delta_mono);
            e->setRobustKernel(rk);
            e->fx = cam.fx; e->fy = cam.fy; e->cx = cam.cx; e->cy = cam.cy;
            e->Xw = xw;
            optimizer.addEdge(e);
            mono_edges.emplace_back(e, i);
        }
    }

    if (initial_corrs < 3) return 0;

    int bad_count = 0;
    for (int iter = 0; iter < 4; ++iter) {
        v_se3->setEstimate(ToG2oSe3(frame.Pose()));
        optimizer.initializeOptimization(0);
        optimizer.optimize(10);

        bad_count = 0;
        for (auto& [e, idx] : mono_edges) {
            if (outliers[idx]) e->computeError();
            if (e->chi2() > kChi2Mono || !e->isDepthPositive()) {
                outliers[idx] = 1;
                e->setLevel(1);
                ++bad_count;
            } else {
                outliers[idx] = 0;
                e->setLevel(0);
            }
            if (iter == 2) e->setRobustKernel(nullptr);
        }
        for (auto& [e, idx] : stereo_edges) {
            if (outliers[idx]) e->computeError();
            if (e->chi2() > kChi2Stereo || !e->isDepthPositive()) {
                outliers[idx] = 1;
                e->setLevel(1);
                ++bad_count;
            } else {
                outliers[idx] = 0;
                e->setLevel(0);
            }
            if (iter == 2) e->setRobustKernel(nullptr);
        }
        if (initial_corrs - bad_count < 10) break;
    }

    frame.SetPose(FromG2oSe3(v_se3->estimate()));

    const int inliers = initial_corrs - bad_count;
    if (inliers > 0) {
        frame.SetPose(FromG2oSe3(v_se3->estimate()));
    }
    return inliers;
}

void Optimizer::LocalBundleAdjustment(const std::shared_ptr<KeyFrame>& center_kf,
                                      const std::atomic<bool>* abort_flag,
                                      const std::shared_ptr<Map>& map) {
    if (!center_kf || !map) return;

    const auto origin_kf = map->OriginKeyFrame();
    const std::uint64_t origin_id = origin_kf ? origin_kf->Id() : 0;

    // 1. 局部有序收集（按 ID 升序，天然确定性且零污染外部对象字段）
    std::map<std::uint64_t, std::shared_ptr<KeyFrame>> local_kfs;
    local_kfs[center_kf->Id()] = center_kf;
    for (const auto& neigh : center_kf->GetCovisiblesByWeight(1)) {
        if (neigh && !neigh->IsBad()) local_kfs[neigh->Id()] = neigh;
    }

    std::map<std::uint64_t, std::shared_ptr<MapPoint>> local_mps;
    bool has_origin_fixed = false;
    for (const auto& [kf_id, kf] : local_kfs) {
        if (kf_id == origin_id) has_origin_fixed = true;
        for (const auto& mp : kf->GetMapPointMatches()) {
            if (mp && !mp->IsBad()) local_mps[mp->Id()] = mp;
        }
    }

    std::map<std::uint64_t, std::shared_ptr<KeyFrame>> fixed_kfs;
    for (const auto& [mp_id, mp] : local_mps) {
        for (const auto& [obs_kf_id, obs] : mp->GetObservations()) {
            if (local_kfs.count(obs_kf_id) || fixed_kfs.count(obs_kf_id)) continue;
            if (auto kf = obs.kf.lock(); kf && !kf->IsBad()) {
                fixed_kfs[obs_kf_id] = std::move(kf);
            }
        }
    }

    if (fixed_kfs.empty() && !has_origin_fixed) return;

    // 2. 构建 g2o 优化器并绑定原子中断桥接器
    g2o::SparseOptimizer optimizer;
    auto* linear_solver = new g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>();
    auto* block_solver  = new g2o::BlockSolver_6_3(linear_solver);
    auto* algorithm     = new g2o::OptimizationAlgorithmLevenberg(block_solver);
    optimizer.setAlgorithm(algorithm);
    optimizer.setVerbose(false);

    bool force_stop = abort_flag && abort_flag->load(std::memory_order_acquire);
    AtomicStopAction stop_action(abort_flag, &force_stop);
    optimizer.setForceStopFlag(&force_stop);
    optimizer.addPostIterationAction(&stop_action);

    // 用紧凑整数 ID 映射顶点，避免 64-bit ID 截断或冲突
    std::map<std::uint64_t, int> kf_vid;
    int next_vid = 0;

    auto addKfVertex = [&](const std::shared_ptr<KeyFrame>& kf, bool fixed) {
        auto* v = new g2o::VertexSE3Expmap();
        v->setEstimate(ToG2oSe3(kf->GetPose()));
        v->setId(next_vid);
        v->setFixed(fixed);
        optimizer.addVertex(v);
        kf_vid[kf->Id()] = next_vid++;
    };

    for (const auto& [kf_id, kf] : local_kfs) {
        addKfVertex(kf, kf_id == origin_id);
    }
    for (const auto& [kf_id, kf] : fixed_kfs) {
        addKfVertex(kf, true);
    }

    struct MonoEdgeEntry {
        g2o::EdgeSE3ProjectXYZ* edge;
        std::shared_ptr<KeyFrame> kf;
        std::shared_ptr<MapPoint> mp;
        int kp_idx;
    };
    struct StereoEdgeEntry {
        g2o::EdgeStereoSE3ProjectXYZ* edge;
        std::shared_ptr<KeyFrame> kf;
        std::shared_ptr<MapPoint> mp;
        int kp_idx;
    };

    std::vector<MonoEdgeEntry> mono_edges;
    std::vector<StereoEdgeEntry> stereo_edges;
    std::map<std::uint64_t, int> mp_vid;
    const double delta_mono   = std::sqrt(kChi2Mono);
    const double delta_stereo = std::sqrt(kChi2Stereo);

    for (const auto& [mp_id, mp] : local_mps) {
        auto* v_pt = new g2o::VertexSBAPointXYZ();
        v_pt->setEstimate(mp->GetWorldPos().cast<double>());
        const int vid = next_vid++;
        v_pt->setId(vid);
        v_pt->setMarginalized(true);
        optimizer.addVertex(v_pt);
        mp_vid[mp_id] = vid;

        for (const auto& [obs_kf_id, obs] : mp->GetObservations()) {
            auto it_vid = kf_vid.find(obs_kf_id);
            if (it_vid == kf_vid.end()) continue;
            auto kf = obs.kf.lock();
            if (!kf || kf->IsBad()) continue;

            const int kp_idx = obs.kp_idx;
            const auto& kp   = kf->KeyPoints()[kp_idx];
            const auto& cam  = kf->Camera();
            const double inv_s2 = kf->InvLevelSigma2()[kp.octave];
            const float z = kf->Depths()[kp_idx];

            auto* v_kf = optimizer.vertex(it_vid->second);
            if (z > 0.0f) {
                auto* e = new g2o::EdgeStereoSE3ProjectXYZ();
                e->setVertex(0, v_pt);
                e->setVertex(1, v_kf);
                const double u = kp.pt.x;
                const double bf = cam.bf();
                e->setMeasurement(Eigen::Vector3d(u, kp.pt.y, u - bf / static_cast<double>(z)));
                e->setInformation(Eigen::Matrix3d::Identity() * inv_s2);
                auto* rk = new g2o::RobustKernelHuber();
                rk->setDelta(delta_stereo);
                e->setRobustKernel(rk);
                e->fx = cam.fx; e->fy = cam.fy; e->cx = cam.cx; e->cy = cam.cy; e->bf = bf;
                optimizer.addEdge(e);
                stereo_edges.push_back({e, kf, mp, kp_idx});
            } else {
                auto* e = new g2o::EdgeSE3ProjectXYZ();
                e->setVertex(0, v_pt);
                e->setVertex(1, v_kf);
                e->setMeasurement(Eigen::Vector2d(kp.pt.x, kp.pt.y));
                e->setInformation(Eigen::Matrix2d::Identity() * inv_s2);
                auto* rk = new g2o::RobustKernelHuber();
                rk->setDelta(delta_mono);
                e->setRobustKernel(rk);
                e->fx = cam.fx; e->fy = cam.fy; e->cx = cam.cx; e->cy = cam.cy;
                optimizer.addEdge(e);
                mono_edges.push_back({e, kf, mp, kp_idx});
            }
        }
    }

    if (force_stop) return;

    // 3. 两阶段优化：先鲁棒核 5 轮，剔除大残差边后再无核精修 10 轮
    optimizer.initializeOptimization();
    if (!optimizer.activeVertices().empty()) {
        optimizer.optimize(5);
    }

    if (!force_stop) {
        for (auto& entry : mono_edges) {
            if (entry.mp->IsBad()) continue;
            if (entry.edge->chi2() > kChi2Mono || !entry.edge->isDepthPositive()) {
                entry.edge->setLevel(1);
            }
            entry.edge->setRobustKernel(nullptr);
        }
        for (auto& entry : stereo_edges) {
            if (entry.mp->IsBad()) continue;
            if (entry.edge->chi2() > kChi2Stereo || !entry.edge->isDepthPositive()) {
                entry.edge->setLevel(1);
            }
            entry.edge->setRobustKernel(nullptr);
        }
        optimizer.initializeOptimization(0);
        if (!optimizer.activeVertices().empty()) {
            optimizer.optimize(10);
        }
    }

    // 4. 收集外点观测并在地图更新锁下原子写回
    struct OutlierObs {
        std::shared_ptr<KeyFrame> kf;
        std::shared_ptr<MapPoint> mp;
        int kp_idx;
    };
    std::vector<OutlierObs> to_erase;
    for (const auto& entry : mono_edges) {
        if (!entry.mp->IsBad() && (entry.edge->chi2() > kChi2Mono || !entry.edge->isDepthPositive())) {
            to_erase.push_back({entry.kf, entry.mp, entry.kp_idx});
        }
    }
    for (const auto& entry : stereo_edges) {
        if (!entry.mp->IsBad() && (entry.edge->chi2() > kChi2Stereo || !entry.edge->isDepthPositive())) {
            to_erase.push_back({entry.kf, entry.mp, entry.kp_idx});
        }
    }

    auto map_lock = map->AcquireUpdateLock();
    for (const auto& obs : to_erase) {
        obs.kf->EraseMapPointMatch(obs.kp_idx);
        obs.mp->EraseObservation(obs.kf->Id());
    }

    // 统计每个局部关键帧在 BA 后剩余的有效内点边数
    std::map<std::uint64_t, int> kf_inlier_edges;
    auto count_inliers = [&](const auto& edges, double chi2_th) {
        for (const auto& entry : edges) {
            if (!entry.mp->IsBad() && entry.edge->level() == 0 &&
                entry.edge->chi2() <= chi2_th && entry.edge->isDepthPositive()) {
                kf_inlier_edges[entry.kf->Id()] += 1;
            }
        }
    };
    count_inliers(mono_edges, kChi2Mono);
    count_inliers(stereo_edges, kChi2Stereo);

    // 记录所有可信关键帧（固定帧 + 原点帧 + 通过门控的局部关键帧）
    std::unordered_set<std::uint64_t> accepted_kfs;
    if (has_origin_fixed) accepted_kfs.insert(origin_id);
    for (const auto& [kf_id, kf] : fixed_kfs) {
        accepted_kfs.insert(kf_id);
    }

    // 写回关键帧位姿（欠约束与防发散门控）
    for (const auto& [kf_id, kf] : local_kfs) {
        if (kf->IsBad() || kf_id == origin_id) continue;
        if (kf_inlier_edges[kf_id] < 15) continue;

        auto* v = static_cast<g2o::VertexSE3Expmap*>(optimizer.vertex(kf_vid[kf_id]));
        const Sophus::SE3f new_pose = FromG2oSe3(v->estimate());
        const Sophus::SE3f delta = new_pose * kf->GetPoseInverse();
        const float trans_diff = delta.translation().norm();
        const float rot_diff_deg = delta.so3().log().norm() * 180.0f / static_cast<float>(M_PI);

        if (trans_diff < 0.30f && rot_diff_deg < 20.0f) {
            kf->SetPose(new_pose);
            accepted_kfs.insert(kf_id);
        }
    }

    // 统计每个地图点在可信/拒收关键帧上的有效内点观测数
    std::unordered_map<std::uint64_t, int> mp_accepted_obs;
    std::unordered_map<std::uint64_t, int> mp_rejected_obs;
    auto classify_mp_obs = [&](const auto& edges, double chi2_th) {
        for (const auto& entry : edges) {
            if (entry.mp->IsBad() || entry.edge->level() != 0 ||
                entry.edge->chi2() > chi2_th || !entry.edge->isDepthPositive()) {
                continue;
            }
            if (accepted_kfs.count(entry.kf->Id())) {
                mp_accepted_obs[entry.mp->Id()] += 1;
            } else {
                mp_rejected_obs[entry.mp->Id()] += 1;
            }
        }
    };
    classify_mp_obs(mono_edges, kChi2Mono);
    classify_mp_obs(stereo_edges, kChi2Stereo);

    // 仅写回由可信关键帧支撑且未发散的地图点
    for (const auto& [mp_id, mp] : local_mps) {
        if (mp->IsBad()) continue;
        if (mp_accepted_obs[mp_id] == 0 || mp_accepted_obs[mp_id] < mp_rejected_obs[mp_id]) continue;

        auto* v = static_cast<g2o::VertexSBAPointXYZ*>(optimizer.vertex(mp_vid[mp_id]));
        const Eigen::Vector3f new_pos = v->estimate().cast<float>();
        if ((new_pos - mp->GetWorldPos()).norm() < 0.50f) {
            mp->SetWorldPos(new_pos);
            mp->UpdateNormalAndDepth();
        }
    }
    map->InformBigChange();
}

} // namespace ray_gate_slam