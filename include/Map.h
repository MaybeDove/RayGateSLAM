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

    void AddKeyFrame(std::shared_ptr<KeyFrame> kf);
    void AddMapPoint(std::shared_ptr<MapPoint> mp);
    void EraseKeyFrame(std::uint64_t kf_id);
    void EraseMapPoint(std::uint64_t mp_id);
    void Clear();

    std::vector<std::shared_ptr<KeyFrame>> GetAllKeyFrames() const;
    std::vector<std::shared_ptr<MapPoint>> GetAllMapPoints() const;
    std::vector<std::shared_ptr<MapPoint>> GetReferenceMapPoints() const;
    void SetReferenceMapPoints(std::vector<std::shared_ptr<MapPoint>> ref_mps);

    torch::Tensor ExportPointCloudTensor(torch::Device device = torch::kCPU) const;

    std::unique_lock<std::mutex> AcquireUpdateLock() {
        return std::unique_lock<std::mutex>(update_mutex_);
    }

    std::size_t NumKeyFrames() const;
    std::size_t NumMapPoints() const;
    std::uint64_t Id() const noexcept { return id_; }
    std::uint64_t MaxKeyFrameId() const;
    std::shared_ptr<KeyFrame> OriginKeyFrame() const;

    void InformBigChange() noexcept { big_change_idx_.fetch_add(1, std::memory_order_relaxed); }
    std::uint64_t BigChangeIdx() const noexcept { return big_change_idx_.load(std::memory_order_relaxed); }

    using DualUpdateLocks = std::pair<std::unique_lock<std::mutex>, std::unique_lock<std::mutex>>;

    static DualUpdateLocks AcquireDualUpdateLocks(Map& a, Map& b);

    void Absorb(Map& src, const Sophus::SE3f& T_dst_src);

private:
    static std::atomic<std::uint64_t> next_id_;

    const std::uint64_t id_;
    std::uint64_t init_kf_id_ = 0;
    std::uint64_t max_kf_id_  = 0;
    std::atomic<std::uint64_t> big_change_idx_{0};

    std::map<std::uint64_t, std::shared_ptr<KeyFrame>> keyframes_;
    std::map<std::uint64_t, std::shared_ptr<MapPoint>> map_points_;
    std::vector<std::shared_ptr<MapPoint>> ref_map_points_;
    std::shared_ptr<KeyFrame> origin_kf_;

    mutable std::shared_mutex data_mutex_;
    std::mutex update_mutex_;
};

} // namespace ray_gate_slam