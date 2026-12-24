#pragma once

#include "Frame.h"
#include "KeyFrame.h"
#include "MapPoint.h"

#include <torch/torch.h>

#include <memory>
#include <utility>
#include <vector>

namespace ray_gate_slam {

class ORBmatcher {
public:
    static constexpr int kThLow  = 50;
    static constexpr int kThHigh = 100;

    explicit ORBmatcher(float nn_ratio = 0.6f, bool check_orientation = true);

    // 单对描述子硬件 POPCNT 汉明距离
    static int DescriptorDistance(const OrbDescriptor& a, const OrbDescriptor& b) noexcept;

    // LibTorch GEMM 批量汉明距离矩阵：输入 [M, 32] 与 [N, 32] uint8，返回 [M, N] int32 精确距离矩阵
    static torch::Tensor BatchHammingDistance(const torch::Tensor& desc1,
                                              const torch::Tensor& desc2);

    // 1. 恒速运动模型投影匹配（Tracking::TrackWithMotionModel）
    int SearchByProjection(Frame& current, const Frame& last, float radius_factor = 15.0f) const;

    // 2. 局部地图可见候选点投影匹配（Tracking::SearchLocalPoints，零 MapPoint 临时字段依赖）
    int SearchByProjection(Frame& current,
                           const std::vector<std::pair<std::shared_ptr<MapPoint>, FrustumProjection>>& visible_cands,
                           float radius_factor = 3.0f) const;

    // 3. 参考关键帧全量匹配（Tracking::TrackReferenceKeyFrame，基于 LibTorch GEMM + topk(2) 替代 BoW）
    int SearchByReference(const std::shared_ptr<KeyFrame>& ref_kf,
                          Frame& current,
                          std::vector<std::shared_ptr<MapPoint>>& out_matches) const;

    // 4. 局部建图邻域融合（LocalMapping::SearchInNeighbors）
    int Fuse(const std::shared_ptr<KeyFrame>& kf,
             const std::vector<std::shared_ptr<MapPoint>>& candidates,
             float radius_factor = 3.0f) const;

private:
    static float RadiusByViewingCos(float view_cos) noexcept {
        return view_cos > 0.998f ? 2.5f : 4.0f;
    }

    float nn_ratio_;
    bool check_orientation_;
};

} // namespace ray_gate_slam