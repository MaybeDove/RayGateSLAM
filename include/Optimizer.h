#pragma once

#include <atomic>
#include <memory>

namespace ray_gate_slam {

class Frame;
class KeyFrame;
class Map;

class Optimizer {
public:
    // 单帧 RGB-D 位姿优化（供 G2oPoseAdapter 与 HybridRefine 调用），返回内点数量
    static int PoseOptimization(Frame& frame);

    // 局部窗口 BA（供 LocalMapping 调用），支持 std::atomic<bool> 无竞态中断
    static void LocalBundleAdjustment(const std::shared_ptr<KeyFrame>& center_kf,
                                      const std::atomic<bool>* abort_flag,
                                      const std::shared_ptr<Map>& map);
};

} // namespace ray_gate_slam