#pragma once

#include <atomic>
#include <memory>

namespace ray_gate_slam {

class Frame;
class KeyFrame;
class Map;

class Optimizer {
public:
    static int PoseOptimization(Frame& frame);

    static void LocalBundleAdjustment(const std::shared_ptr<KeyFrame>& center_kf,
                                      const std::atomic<bool>* abort_flag,
                                      const std::shared_ptr<Map>& map);
};

} // namespace ray_gate_slam