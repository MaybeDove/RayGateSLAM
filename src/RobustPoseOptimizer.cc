#include "RobustPoseOptimizer.h"

#include <Eigen/Cholesky>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>

namespace ray_gate_slam {
namespace {

constexpr double kMinDecayRatio = 1e-8;
constexpr double kPi = 3.14159265358979323846;

using Matrix36 = Eigen::Matrix<double, 3, 6>;
using Matrix6  = Eigen::Matrix<double, 6, 6>;
using Vector6  = Eigen::Matrix<double, 6, 1>;

struct PrecomputedNoise {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d ray_dir = Eigen::Vector3d::UnitZ();  // 轴对齐时退化为 (0,0,1)
    double inv_sigma_xy2    = 1.0;
    double inv_sigma_z2     = 1.0;
    Eigen::Matrix3d omega   = Eigen::Matrix3d::Identity();
    double isotropic_scale  = 1.0;

    // 正交分解计算马氏残差平方：无减法相消、严格非负；ray_dir=UnitZ 时与对角版完全等价
    double MahalanobisSq(const Eigen::Vector3d& err) const noexcept {
        const double e_par = ray_dir.dot(err);
        const Eigen::Vector3d e_perp = err - e_par * ray_dir;
        return inv_sigma_xy2 * e_perp.squaredNorm() + inv_sigma_z2 * (e_par * e_par);
    }
};
using NoiseVector = std::vector<PrecomputedNoise, Eigen::aligned_allocator<PrecomputedNoise>>;

NoiseVector precomputeNoise(const RobustPoseOptimizer::Correspondences& pairs,
                            const RobustPoseConfig& cfg) {
    NoiseVector out(pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const Eigen::Vector3d& pc = pairs[i].point_camera;
        const double z     = pc.z();
        const double focal = std::max(pairs[i].focal_px, 1e-6);
        const double sxy   = std::max(std::sqrt(std::max(0.0, pairs[i].pixel_sigma2)) * z / focal,
                                      cfg.min_lateral_sigma_m);
        const double sz    = std::max(cfg.depth_noise_coeff * z * z, cfg.min_lateral_sigma_m);
        const double sxy2  = sxy * sxy;
        const double sz2   = sz * sz;

        auto& item = out[i];
        item.inv_sigma_xy2   = 1.0 / sxy2;
        item.inv_sigma_z2    = 1.0 / sz2;
        item.isotropic_scale = 3.0 / (2.0 * sxy2 + sz2);  // tr(Sigma) 在正交旋转下不变

        const double r = pc.norm();
        if (cfg.ray_aligned_omega && r > 1e-6) {
            item.ray_dir = pc / r;
        } else {
            item.ray_dir = Eigen::Vector3d::UnitZ();
        }

        // 闭式秩-1 SPD 信息矩阵（零矩阵求逆；ray_dir=UnitZ 时精确退化为对角阵）
        item.omega = item.inv_sigma_xy2 * Eigen::Matrix3d::Identity() +
                     (item.inv_sigma_z2 - item.inv_sigma_xy2) *
                         (item.ray_dir * item.ray_dir.transpose());
    }
    return out;
}

double accumulateAnisoGn(const RobustPoseOptimizer::Correspondences& pairs,
                         const NoiseVector& noise,
                         const std::vector<double>& weights,
                         const Sophus::SE3d& pose_wc,
                         Matrix6* H,
                         Vector6* g) {
    double cost = 0.0;
    if (H) H->setZero();
    if (g) g->setZero();

    const Sophus::SE3d T_cw = pose_wc.inverse();
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const double wi = weights[i];
        if (!(wi > 0.0)) continue;

        const Eigen::Vector3d pred = T_cw * pairs[i].point_world;
        const Eigen::Vector3d err  = pairs[i].point_camera - pred;
        cost += wi * noise[i].MahalanobisSq(err);

        if (H || g) {
            const Matrix36 J  = RobustPoseOptimizer::computePointJacobian(pred);
            const Matrix36 OJ = noise[i].omega * J;
            if (H) H->noalias() += wi * (J.transpose() * OJ);
            if (g) g->noalias() += wi * (OJ.transpose() * err);
        }
    }
    return cost;
}

inline double quantileInPlace(std::vector<double>& values, double zeta) {
    if (values.empty()) return 1.0;
    const double bounded = std::clamp(zeta, 0.0, 1.0);
    const std::size_t idx = std::min(
        values.size() - 1,
        static_cast<std::size_t>(std::floor(bounded * static_cast<double>(values.size() - 1))));
    std::nth_element(values.begin(), values.begin() + idx, values.end());
    return values[idx];
}

bool weightedHorn(const RobustPoseOptimizer::Correspondences& pairs,
                  const std::vector<double>& weights,
                  Sophus::SE3d& T_wc) {
    double total = 0.0;
    std::size_t active = 0;
    Eigen::Vector3d mean_cam = Eigen::Vector3d::Zero();
    Eigen::Vector3d mean_w   = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const double w = weights[i];
        if (!(w > 0.0) || !std::isfinite(w)) continue;
        mean_cam.noalias() += w * pairs[i].point_camera;
        mean_w.noalias()   += w * pairs[i].point_world;
        total += w;
        ++active;
    }
    if (active < 3 || total <= 1e-10) return false;
    mean_cam /= total;
    mean_w   /= total;

    Eigen::Matrix3d cross = Eigen::Matrix3d::Zero();
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const double w = weights[i];
        if (!(w > 0.0) || !std::isfinite(w)) continue;
        cross.noalias() += w * (pairs[i].point_camera - mean_cam) *
                               (pairs[i].point_world - mean_w).transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(cross, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (!svd.singularValues().allFinite() || !svd.matrixU().allFinite() || !svd.matrixV().allFinite())
        return false;

    Eigen::Matrix3d corr = Eigen::Matrix3d::Identity();
    corr(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0.0 ? -1.0 : 1.0;
    const Eigen::Matrix3d R = svd.matrixV() * corr * svd.matrixU().transpose();
    const Eigen::Vector3d t = mean_w - R * mean_cam;
    if (!R.allFinite() || !t.allFinite()) return false;
    T_wc = Sophus::SE3d(R, t);
    return true;
}

bool anisoGnStep(const RobustPoseOptimizer::Correspondences& pairs,
                 const NoiseVector& noise,
                 const std::vector<double>& weights,
                 const RobustPoseConfig& cfg,
                 const Sophus::SE3d& T_init,
                 Sophus::SE3d& T_out) {
    Sophus::SE3d pose = T_init;
    for (int iter = 0; iter < cfg.gn_iters; ++iter) {
        Matrix6 H;
        Vector6 g;
        const double cost = accumulateAnisoGn(pairs, noise, weights, pose, &H, &g);
        if (!std::isfinite(cost) || !H.allFinite()) return false;

        double lambda = 1e-6 * H.trace() / 6.0;
        bool accepted = false;
        for (int retry = 0; retry < cfg.gn_max_lm_retries && !accepted; ++retry, lambda *= 10.0) {
            const Vector6 xi = (H + lambda * Matrix6::Identity()).ldlt().solve(g);
            if (!xi.allFinite()) continue;
            const Sophus::SE3d trial = pose * Sophus::SE3d::exp(-xi);
            const double trial_cost = accumulateAnisoGn(pairs, noise, weights, trial, nullptr, nullptr);
            if (std::isfinite(trial_cost) && trial_cost < cost) {
                pose = trial;
                accepted = true;
            }
        }
        if (!accepted) break;
    }
    if (!pose.matrix().allFinite()) return false;
    T_out = pose;
    return true;
}

} // namespace

RobustPoseOptimizer::RobustPoseOptimizer(const RobustPoseConfig& config) {
    configure(config);
}

void RobustPoseOptimizer::configure(const RobustPoseConfig& config) {
    config_ = config;
    config_.annealing_steps       = std::max(1, config_.annealing_steps);
    config_.annealing_decay_ratio = std::clamp(config_.annealing_decay_ratio, kMinDecayRatio, 1.0);
    config_.zeta_point            = std::clamp(config_.zeta_point, 0.0, 1.0);
}

Eigen::Matrix<double, 3, 6> RobustPoseOptimizer::computePointJacobian(
    const Eigen::Vector3d& pred_cam) {
    Matrix36 J;
    J.leftCols<3>().setIdentity();
    J.rightCols<3>() = -Sophus::SO3d::hat(pred_cam);
    return J;
}

AnisoGnLinearization RobustPoseOptimizer::evaluateAnisoGnSystem(
    const Correspondences& correspondences,
    const std::vector<double>& weights,
    const RobustPoseConfig& cfg,
    const Sophus::SE3d& T_wc) {
    AnisoGnLinearization out;
    if (correspondences.size() != weights.size() || correspondences.empty()) {
        return out;
    }
    const NoiseVector noise = precomputeNoise(correspondences, cfg);
    out.cost = accumulateAnisoGn(correspondences, noise, weights, T_wc, &out.H, &out.g);
    return out;
}

Sophus::SE3d RobustPoseOptimizer::projectTrustRegion(const Sophus::SE3d& T_init,
                                                     const Sophus::SE3d& T_candidate,
                                                     double max_dt_m,
                                                     double max_drot_deg) {
    const Sophus::SE3d delta = T_init.inverse() * T_candidate;
    const Eigen::Vector3d trans = delta.translation();
    const Eigen::Vector3d phi   = delta.so3().log();
    if (!trans.allFinite() || !phi.allFinite()) return T_init;

    const double trans_norm = trans.norm();
    const double phi_norm   = phi.norm();
    const double max_rot    = max_drot_deg * kPi / 180.0;
    const double scale_t    = (max_dt_m > 0.0 && trans_norm > std::max(max_dt_m, 1e-12))
                                  ? (max_dt_m / trans_norm) : 1.0;
    const double scale_r    = (max_drot_deg > 0.0 && phi_norm > std::max(max_rot, 1e-12))
                                  ? (max_rot / phi_norm) : 1.0;
    if (scale_t < 1.0 || scale_r < 1.0) {
        return T_init * Sophus::SE3d(Sophus::SO3d::exp(scale_r * phi), scale_t * trans);
    }
    return T_candidate;
}

bool RobustPoseOptimizer::acceptHybrid(const Sophus::SE3f& T_gnc,
                                       const Sophus::SE3f& T_ref,
                                       int n_inliers,
                                       const RobustPoseConfig& cfg) {
    if (n_inliers < cfg.min_inliers) return false;
    const double jump = (T_ref.inverse().translation() - T_gnc.inverse().translation())
                            .cast<double>().norm();
    const double rot_deg = (T_ref.so3() * T_gnc.so3().inverse())
                               .log().cast<double>().norm() * 180.0 / kPi;
    if (!std::isfinite(jump) || !std::isfinite(rot_deg)) return false;
    return jump <= cfg.hybrid_max_jump_m && rot_deg <= cfg.hybrid_max_rot_deg;
}

RobustPoseResult RobustPoseOptimizer::optimize(const Correspondences& correspondences,
                                               const Sophus::SE3f& initial_T_cw) const {
    RobustPoseResult res;
    res.T_cw = initial_T_cw;
    const std::size_t n = correspondences.size();
    if (n < 4) {
        res.fallback = RobustFallbackReason::FewPoints;
        return res;
    }

    const NoiseVector noise = precomputeNoise(correspondences, config_);
    const Sophus::SE3d T_wc_init = initial_T_cw.cast<double>().inverse();
    Sophus::SE3d T_wc = T_wc_init;

    std::vector<double> r2(n, 0.0), r2_scratch(n, 0.0);
    std::vector<double> w(n, 0.0), w_horn(n, 0.0);

    auto evalResiduals = [&]() {
        const Sophus::SE3d T_cw = T_wc.inverse();
        for (std::size_t j = 0; j < n; ++j) {
            const Eigen::Vector3d ec = T_cw * correspondences[j].point_world - correspondences[j].point_camera;
            const double val = noise[j].MahalanobisSq(ec);
            r2[j] = std::isfinite(val) ? val : std::numeric_limits<double>::max();
        }
    };

    evalResiduals();
    const double tau_floor = std::max(config_.chi2_min, 1e-6);
    double tau_w           = config_.chi2_max;
    const int steps        = config_.annealing_steps;
    const double gamma     = config_.annealing_decay_ratio;

    for (int t = 0; t < steps; ++t) {
        const double frac     = (steps > 1) ? static_cast<double>(t) / (steps - 1) : 1.0;
        const double decay_t  = std::pow(gamma, frac);
        const double lambda_t = config_.alpha_min + (1.0 - config_.alpha_min) * decay_t;

        r2_scratch = r2;
        const double q_raw = quantileInPlace(r2_scratch, config_.zeta_point);
        tau_w = std::clamp(q_raw * lambda_t, tau_floor, config_.chi2_max);

        double sum_wh = 0.0, max_wh = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            const double wj = std::exp(-r2[j] / tau_w);
            w[j] = std::isfinite(wj) ? wj : 0.0;
            w_horn[j] = w[j] * noise[j].isotropic_scale;
            sum_wh += w_horn[j];
            max_wh = std::max(max_wh, w_horn[j]);
        }

        std::size_t active = 0;
        for (std::size_t j = 0; j < n; ++j) {
            if (w_horn[j] > 1e-3 * max_wh) ++active;
        }
        if (sum_wh < 1e-9 || active < 3) {
            res.fallback = RobustFallbackReason::Degenerate;
            break;
        }

        Sophus::SE3d T_new = T_wc;
        if (!weightedHorn(correspondences, w_horn, T_new)) {
            res.fallback = RobustFallbackReason::Degenerate;
            break;
        }
        Sophus::SE3d T_aniso;
        if (anisoGnStep(correspondences, noise, w, config_, T_new, T_aniso)) {
            T_new = T_aniso;
        }
        T_new = projectTrustRegion(T_wc, T_new, config_.trust_max_trans_m, config_.trust_max_rot_deg);

        const double dxi_norm = (T_new * T_wc.inverse()).log().norm();
        T_wc = T_new;
        ++res.steps_used;
        evalResiduals();

        if (dxi_norm < config_.convergence_tol && t >= 1) {
            res.converged = true;
            break;
        }
    }

    if (res.steps_used == 0) {
        res.success = false;
        return res;
    }

    res.fallback = RobustFallbackReason::None;
    res.point_weights.assign(n, 0.0);
    res.outliers.assign(n, 1);
    res.inliers = 0;
    res.weighted_cost = 0.0;

    for (std::size_t j = 0; j < n; ++j) {
        const double wj = std::exp(-r2[j] / tau_w);
        const bool is_inlier = (r2[j] <= tau_w);
        res.point_weights[j] = std::isfinite(wj) ? wj : 0.0;
        res.outliers[j] = is_inlier ? 0 : 1;
        if (is_inlier) ++res.inliers;
        res.weighted_cost += res.point_weights[j] * r2[j];
    }

    const double jump = (T_wc.translation() - T_wc_init.translation()).norm();
    if (res.inliers < static_cast<std::size_t>(std::max(0, config_.min_inliers))) {
        res.fallback = RobustFallbackReason::LowInliers;
    } else if (jump > config_.max_pose_jump_m) {
        res.fallback = RobustFallbackReason::PoseJump;
    } else if (!T_wc.matrix().allFinite() || !std::isfinite(jump)) {
        res.fallback = RobustFallbackReason::Degenerate;
    }

    if (res.fallback != RobustFallbackReason::None) {
        res.success = false;
        return res;
    }

    res.T_cw = T_wc.inverse().cast<float>();
    res.success = true;
    return res;
}

} // namespace ray_gate_slam