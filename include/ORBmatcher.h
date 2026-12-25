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

    static int DescriptorDistance(const OrbDescriptor& a, const OrbDescriptor& b) noexcept;

    static torch::Tensor BatchHammingDistance(const torch::Tensor& desc1,
                                              const torch::Tensor& desc2);

    int SearchByProjection(Frame& current, const Frame& last, float radius_factor = 15.0f) const;

    int SearchByProjection(Frame& current,
                           const std::vector<std::pair<std::shared_ptr<MapPoint>, FrustumProjection>>& visible_cands,
                           float radius_factor = 3.0f) const;

    int SearchByReference(const std::shared_ptr<KeyFrame>& ref_kf,
                          Frame& current,
                          std::vector<std::shared_ptr<MapPoint>>& out_matches) const;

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