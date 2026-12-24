#include "ORBmatcher.h"
#include "TorchDescriptorAdapter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ray_gate_slam {
namespace {

constexpr int kHistoLength = 30;

// 收口原版 6 处重复粘贴的旋转一致性直方图过滤逻辑
class RotationHistogram {
public:
    void Insert(float angle_diff_deg, int match_idx) {
        float rot = angle_diff_deg;
        if (rot < 0.0f) rot += 360.0f;
        int bin = static_cast<int>(std::lround(rot * (static_cast<float>(kHistoLength) / 360.0f)));
        if (bin >= kHistoLength || bin < 0) bin = 0;
        bins_[bin].push_back(match_idx);
    }

    template <typename RejectFn>
    void FilterOutliers(RejectFn&& reject_fn) const {
        int ind1 = -1, ind2 = -1, ind3 = -1;
        int max1 = 0, max2 = 0, max3 = 0;
        for (int i = 0; i < kHistoLength; ++i) {
            const int s = static_cast<int>(bins_[i].size());
            if (s > max1) {
                max3 = max2; max2 = max1; max1 = s;
                ind3 = ind2; ind2 = ind1; ind1 = i;
            } else if (s > max2) {
                max3 = max2; max2 = s;
                ind3 = ind2; ind2 = i;
            } else if (s > max3) {
                max3 = s;
                ind3 = i;
            }
        }
        if (max2 < static_cast<int>(0.1f * max1)) { ind2 = -1; ind3 = -1; }
        else if (max3 < static_cast<int>(0.1f * max1)) { ind3 = -1; }

        for (int i = 0; i < kHistoLength; ++i) {
            if (i == ind1 || i == ind2 || i == ind3) continue;
            for (int idx : bins_[i]) reject_fn(idx);
        }
    }

private:
    std::array<std::vector<int>, kHistoLength> bins_;
};

// 将 [K, 32] uint8 描述子展开为 [K, 256] 双极化张量 {-1.0, +1.0}
torch::Tensor UnpackBipolar(const torch::Tensor& desc_u8, torch::ScalarType dtype) {
    const auto device = desc_u8.device();
    auto shifts = torch::arange(8, torch::TensorOptions().dtype(torch::kUInt8).device(device))
                      .view({1, 1, 8});
    auto bits = torch::bitwise_and(torch::bitwise_right_shift(desc_u8.unsqueeze(-1), shifts), 1)
                    .view({desc_u8.size(0), 256})
                    .to(dtype);
    return bits.mul_(2.0f).sub_(1.0f);
}

} // namespace

ORBmatcher::ORBmatcher(float nn_ratio, bool check_orientation)
    : nn_ratio_(nn_ratio), check_orientation_(check_orientation) {}

int ORBmatcher::DescriptorDistance(const OrbDescriptor& a, const OrbDescriptor& b) noexcept {
    std::uint64_t wa[4], wb[4];
    std::memcpy(wa, a.data(), 32);
    std::memcpy(wb, b.data(), 32);
    int dist = 0;
    for (int i = 0; i < 4; ++i) {
        dist += __builtin_popcountll(wa[i] ^ wb[i]);
    }
    return dist;
}

torch::Tensor ORBmatcher::BatchHammingDistance(const torch::Tensor& desc1,
                                               const torch::Tensor& desc2) {
    torch::NoGradGuard no_grad;
    const auto device = desc1.device();
    if (desc1.size(0) == 0 || desc2.size(0) == 0) {
        return torch::empty({desc1.size(0), desc2.size(0)},
                            torch::TensorOptions().dtype(torch::kInt32).device(device));
    }

    // GPU 上使用 FP16 触发 cuBLAS TensorCore，CPU 上使用 FP32 走 AVX/MKL
    const auto compute_dtype = device.is_cuda() ? torch::kHalf : torch::kFloat32;
    auto b1 = UnpackBipolar(desc1, compute_dtype);
    auto b2 = UnpackBipolar(desc2.to(device), compute_dtype);

    // d_H = (256 - B1 @ B2^T) / 2
    auto dots = torch::matmul(b1, b2.t()).to(torch::kFloat32);
    return ((256.0f - dots) * 0.5f).round().to(torch::kInt32);
}

int ORBmatcher::SearchByProjection(Frame& current, const Frame& last, float radius_factor) const {
    int n_matches = 0;
    RotationHistogram rot_hist;

    const Sophus::SE3f T_cw = current.Pose();
    const Eigen::Vector3f t_wc = current.CameraCenter();
    const Eigen::Vector3f t_lc = last.Pose() * t_wc;

    const auto& cam = current.Camera();
    const bool forward  = t_lc.z() > static_cast<float>(cam.baseline_m);
    const bool backward = -t_lc.z() > static_cast<float>(cam.baseline_m);

    const auto& last_mps    = last.MapPoints();
    const auto& last_outs   = last.Outliers();
    const auto& last_kps    = last.KeyPoints();
    const auto& cur_kps     = current.KeyPoints();
    const auto& cur_depths  = current.Depths();
    const auto& cur_descs   = current.Descriptors();
    const auto& cur_scales  = current.ScaleFactors();
    auto& cur_mps           = current.MapPoints();
    const float bf          = static_cast<float>(cam.bf());

    for (std::size_t i = 0; i < last_mps.size(); ++i) {
        const auto& mp = last_mps[i];
        if (!mp || mp->IsBad() || last_outs[i]) continue;

        const Eigen::Vector3f pc = T_cw * mp->GetWorldPos();
        if (pc.z() <= 0.0f) continue;

        const float inv_z = 1.0f / pc.z();
        const float u = static_cast<float>(cam.fx) * pc.x() * inv_z + static_cast<float>(cam.cx);
        const float v = static_cast<float>(cam.fy) * pc.y() * inv_z + static_cast<float>(cam.cy);
        if (u < 0.0f || u >= static_cast<float>(cam.width) ||
            v < 0.0f || v >= static_cast<float>(cam.height)) {
            continue;
        }

        const int last_oct = last_kps[i].octave;
        const float radius = radius_factor * cur_scales[last_oct];

        std::vector<int> indices;
        if (forward)       indices = current.GetFeaturesInArea(u, v, radius, last_oct, -1);
        else if (backward) indices = current.GetFeaturesInArea(u, v, radius, 0, last_oct);
        else               indices = current.GetFeaturesInArea(u, v, radius, last_oct - 1, last_oct + 1);
        if (indices.empty()) continue;

        const OrbDescriptor d_mp = mp->GetDescriptor();
        int best_dist = 256;
        int best_idx = -1;

        for (int i2 : indices) {
            if (cur_mps[i2] && cur_mps[i2]->NumObservations() > 0) continue;
            if (cur_depths[i2] > 0.0f) {
                const float ur_pred = u - bf * inv_z;
                const float ur_meas = cur_kps[i2].pt.x - bf / cur_depths[i2];
                if (std::abs(ur_pred - ur_meas) > radius) continue;
            }
            const int dist = DescriptorDistance(d_mp, cur_descs[i2]);
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = i2;
            }
        }

        if (best_dist <= kThHigh && best_idx >= 0) {
            cur_mps[best_idx] = mp;
            ++n_matches;
            if (check_orientation_) {
                rot_hist.Insert(last_kps[i].angle - cur_kps[best_idx].angle, best_idx);
            }
        }
    }

    if (check_orientation_) {
        rot_hist.FilterOutliers([&](int idx) {
            cur_mps[idx].reset();
            --n_matches;
        });
    }
    return n_matches;
}

int ORBmatcher::SearchByProjection(
    Frame& current,
    const std::vector<std::pair<std::shared_ptr<MapPoint>, FrustumProjection>>& visible_cands,
    float radius_factor) const {
    int n_matches = 0;
    const auto& cur_kps    = current.KeyPoints();
    const auto& cur_depths = current.Depths();
    const auto& cur_descs  = current.Descriptors();
    const auto& cur_scales = current.ScaleFactors();
    auto& cur_mps          = current.MapPoints();
    const float bf         = static_cast<float>(current.Camera().bf());

    for (const auto& [mp, proj] : visible_cands) {
        if (!mp || mp->IsBad()) continue;

        const int pred_level = proj.predicted_level;
        const float radius = RadiusByViewingCos(proj.view_cos) * radius_factor * cur_scales[pred_level];
        const auto indices = current.GetFeaturesInArea(proj.u, proj.v, radius, pred_level - 1, pred_level);
        if (indices.empty()) continue;

        const OrbDescriptor d_mp = mp->GetDescriptor();
        const float ur_pred = proj.u - bf / std::max(proj.depth, 1e-6f);

        int best_dist = 256, best_dist2 = 256;
        int best_lvl = -1, best_lvl2 = -1;
        int best_idx = -1;

        for (int idx : indices) {
            if (cur_mps[idx] && cur_mps[idx]->NumObservations() > 0) continue;
            if (cur_depths[idx] > 0.0f) {
                const float ur_meas = cur_kps[idx].pt.x - bf / cur_depths[idx];
                if (std::abs(ur_pred - ur_meas) > radius) continue;
            }

            const int dist = DescriptorDistance(d_mp, cur_descs[idx]);
            if (dist < best_dist) {
                best_dist2 = best_dist; best_lvl2 = best_lvl;
                best_dist  = dist;      best_lvl  = cur_kps[idx].octave;
                best_idx   = idx;
            } else if (dist < best_dist2) {
                best_dist2 = dist;
                best_lvl2  = cur_kps[idx].octave;
            }
        }

        if (best_dist <= kThHigh && best_idx >= 0) {
            if (best_lvl == best_lvl2 && static_cast<float>(best_dist) > nn_ratio_ * best_dist2) {
                continue;
            }
            cur_mps[best_idx] = mp;
            ++n_matches;
        }
    }
    return n_matches;
}

int ORBmatcher::SearchByReference(const std::shared_ptr<KeyFrame>& ref_kf,
                                  Frame& current,
                                  std::vector<std::shared_ptr<MapPoint>>& out_matches) const {
    out_matches.assign(current.NumKeyPoints(), nullptr);
    if (!ref_kf || current.NumKeyPoints() < 2) return 0;

    // 1. 筛选参考关键帧中绑定了有效 MapPoint 的特征索引
    const auto ref_mps = ref_kf->GetMapPointMatches();
    std::vector<int64_t> valid_ref_idx;
    valid_ref_idx.reserve(ref_mps.size());
    for (std::size_t i = 0; i < ref_mps.size(); ++i) {
        if (ref_mps[i] && !ref_mps[i]->IsBad()) {
            valid_ref_idx.push_back(static_cast<int64_t>(i));
        }
    }
    if (valid_ref_idx.empty()) return 0;

    // 2. LibTorch GEMM 批量汉明距离矩阵 + topk(2) 一次完成最近邻与次近邻检索
    torch::NoGradGuard no_grad;
    const torch::Device dev = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;

    auto ref_all_desc = ref_kf->GetDescriptorsTensor(dev);
    auto idx_t = torch::from_blob(valid_ref_idx.data(),
                                  {static_cast<int64_t>(valid_ref_idx.size())},
                                  torch::kLong).to(dev, /*non_blocking=*/false);
    auto ref_desc = ref_all_desc.index_select(0, idx_t);
    auto cur_desc = DescriptorsToTensor(current.Descriptors(), dev);

    auto dist_mat = BatchHammingDistance(ref_desc, cur_desc);
    auto [top_vals, top_idx] = dist_mat.topk(2, /*dim=*/1, /*largest=*/false);

    auto vals_cpu = top_vals.cpu();
    auto idx_cpu  = top_idx.cpu();
    auto v_acc = vals_cpu.accessor<std::int32_t, 2>();
    auto i_acc = idx_cpu.accessor<int64_t, 2>();

    // 3. Lowe 比率检验 + 冲突消解 + 旋转一致性过滤
    const auto& ref_kps = ref_kf->KeyPoints();
    const auto& cur_kps = current.KeyPoints();
    std::vector<int> best_dist_for_cur(current.NumKeyPoints(), 256);
    RotationHistogram rot_hist;
    int n_matches = 0;

    for (std::size_t r = 0; r < valid_ref_idx.size(); ++r) {
        const int d1 = v_acc[r][0];
        const int d2 = v_acc[r][1];
        if (d1 > kThLow || static_cast<float>(d1) >= nn_ratio_ * static_cast<float>(d2)) {
            continue;
        }
        const int cur_i = static_cast<int>(i_acc[r][0]);
        if (d1 >= best_dist_for_cur[cur_i]) continue;

        if (!out_matches[cur_i]) ++n_matches;
        best_dist_for_cur[cur_i] = d1;
        out_matches[cur_i] = ref_mps[valid_ref_idx[r]];

        if (check_orientation_) {
            rot_hist.Insert(ref_kps[valid_ref_idx[r]].angle - cur_kps[cur_i].angle, cur_i);
        }
    }

    if (check_orientation_) {
        rot_hist.FilterOutliers([&](int idx) {
            if (out_matches[idx]) {
                out_matches[idx].reset();
                --n_matches;
            }
        });
    }
    return n_matches;
}

int ORBmatcher::Fuse(const std::shared_ptr<KeyFrame>& kf,
                     const std::vector<std::shared_ptr<MapPoint>>& candidates,
                     float radius_factor) const {
    if (!kf || kf->IsBad()) return 0;

    const Sophus::SE3f T_cw = kf->GetPose();
    const Eigen::Vector3f ow = kf->GetCameraCenter();
    const auto& cam    = kf->Camera();
    const auto& kps    = kf->KeyPoints();
    const auto& depths = kf->Depths();
    const auto& inv_s2 = kf->InvLevelSigma2();
    const float bf     = static_cast<float>(cam.bf());
    const float log_sf = std::log(1.2f);  // 与默认 ORB 尺度因子对齐
    int n_fused = 0;

    for (const auto& mp : candidates) {
        if (!mp || mp->IsBad() || mp->IsInKeyFrame(kf->Id())) continue;

        const Eigen::Vector3f pw = mp->GetWorldPos();
        const Eigen::Vector3f pc = T_cw * pw;
        if (pc.z() <= 0.0f) continue;

        const float inv_z = 1.0f / pc.z();
        const float u = static_cast<float>(cam.fx) * pc.x() * inv_z + static_cast<float>(cam.cx);
        const float v = static_cast<float>(cam.fy) * pc.y() * inv_z + static_cast<float>(cam.cy);
        if (u < 0.0f || u >= static_cast<float>(cam.width) ||
            v < 0.0f || v >= static_cast<float>(cam.height)) {
            continue;
        }

        const Eigen::Vector3f po = pw - ow;
        const float dist3d = po.norm();
        if (dist3d < mp->GetMinDistanceInvariance() || dist3d > mp->GetMaxDistanceInvariance()) continue;
        if (po.dot(mp->GetNormal()) < 0.5f * dist3d) continue;

        const int pred_lvl = mp->PredictScale(dist3d, log_sf, 8);
        const float radius = radius_factor * std::pow(1.2f, static_cast<float>(pred_lvl));
        const auto indices = kf->GetFeaturesInArea(u, v, radius);
        if (indices.empty()) continue;

        const OrbDescriptor d_mp = mp->GetDescriptor();
        const float ur = u - bf * inv_z;
        int best_dist = 256;
        int best_idx = -1;

        for (int idx : indices) {
            const int kp_lvl = kps[idx].octave;
            if (kp_lvl < pred_lvl - 1 || kp_lvl > pred_lvl) continue;

            const float ex = u - kps[idx].pt.x;
            const float ey = v - kps[idx].pt.y;
            if (depths[idx] > 0.0f) {
                const float er = ur - (kps[idx].pt.x - bf / depths[idx]);
                if ((ex * ex + ey * ey + er * er) * inv_s2[kp_lvl] > 7.815f) continue;
            } else {
                if ((ex * ex + ey * ey) * inv_s2[kp_lvl] > 5.991f) continue;
            }

            const int dist = DescriptorDistance(d_mp, kf->GetDescriptor(idx));
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = idx;
            }
        }

        if (best_dist <= kThLow && best_idx >= 0) {
            if (auto mp_in_kf = kf->GetMapPoint(best_idx)) {
                if (!mp_in_kf->IsBad()) {
                    if (mp_in_kf->NumObservations() > mp->NumObservations()) {
                        mp->Replace(mp_in_kf);
                    } else {
                        mp_in_kf->Replace(mp);
                    }
                }
            } else {
                mp->AddObservation(kf, best_idx);
                kf->AddMapPoint(mp, best_idx);
            }
            ++n_fused;
        }
    }
    return n_fused;
}

} // namespace ray_gate_slam