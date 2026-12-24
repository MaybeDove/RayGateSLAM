#pragma once

#include <sophus/se3.hpp>
#include <torch/torch.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace ray_gate_slam {

class KeyFrame;
class MapPoint;

class Map : public std::enable_shared_from_this<Map> {
public:
    explicit Map(std::uint64_t init_kf_id = 0);
    ~Map() = default;

    Map(const Map&) = delete;
    Map& operator=(const Map&) = delete;

    // 核心增删（线程安全 + RAII 自动管理生命周期）
    void AddKeyFrame(std::shared_ptr<KeyFrame> kf);
    void AddMapPoint(std::shared_ptr<MapPoint> mp);
    void EraseKeyFrame(std::uint64_t kf_id);
    void EraseMapPoint(std::uint64_t mp_id);
    void Clear();

    // 确定性有序快照（按 ID 升序，内部使用 shared_lock 并发读）
    std::vector<std::shared_ptr<KeyFrame>> GetAllKeyFrames() const;
    std::vector<std::shared_ptr<MapPoint>> GetAllMapPoints() const;
    std::vector<std::shared_ptr<MapPoint>> GetReferenceMapPoints() const;
    void SetReferenceMapPoints(std::vector<std::shared_ptr<MapPoint>> ref_mps);

    // LibTorch 高效批量导出：返回连续 [N, 3] float32 世界坐标张量（自动跳过 bad 点）
    torch::Tensor ExportPointCloudTensor(torch::Device device = torch::kCPU) const;

    // 局部/全局更新事务锁（替代原版裸露的 public mMutexMapUpdate）
    std::unique_lock<std::mutex> AcquireUpdateLock() {
        return std::unique_lock<std::mutex>(update_mutex_);
    }

    // 轻量状态查询
    std::size_t NumKeyFrames() const;
    std::size_t NumMapPoints() const;
    std::uint64_t Id() const noexcept { return id_; }
    std::uint64_t MaxKeyFrameId() const;
    std::shared_ptr<KeyFrame> OriginKeyFrame() const;

    void InformBigChange() noexcept { big_change_idx_.fetch_add(1, std::memory_order_relaxed); }
    std::uint64_t BigChangeIdx() const noexcept { return big_change_idx_.load(std::memory_order_relaxed); }

    using DualUpdateLocks = std::pair<std::unique_lock<std::mutex>, std::unique_lock<std::mutex>>;

    // 按 map_id 严格升序加锁，调用方不可能触发双图 AB-BA 死锁
    static DualUpdateLocks AcquireDualUpdateLocks(Map& a, Map& b);

    // 将 src 的所有 KeyFrame 与 MapPoint 经 T_dst_src 变换到当前 Map 坐标系并接管所有权
    // 前置契约：调用方已通过 AcquireDualUpdateLocks 持有两张图的 update_mutex_
    void Absorb(Map& src, const Sophus::SE3f& T_dst_src);

private:
    static std::atomic<std::uint64_t> next_id_;

    const std::uint64_t id_;
    std::uint64_t init_kf_id_ = 0;
    std::uint64_t max_kf_id_  = 0;
    std::atomic<std::uint64_t> big_change_idx_{0};

    // 按 ID 升序存储：天然保证遍历确定性，彻底消除指针地址随机性
    std::map<std::uint64_t, std::shared_ptr<KeyFrame>> keyframes_;
    std::map<std::uint64_t, std::shared_ptr<MapPoint>> map_points_;
    std::vector<std::shared_ptr<MapPoint>> ref_map_points_;
    std::shared_ptr<KeyFrame> origin_kf_;

    mutable std::shared_mutex data_mutex_;
    std::mutex update_mutex_;
};

} // namespace ray_gate_slam