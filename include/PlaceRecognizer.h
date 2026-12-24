#pragma once

#include "Frame.h"
#include "KeyFrame.h"

#include <torch/torch.h>

#include <map>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace ray_gate_slam {

struct PlaceCandidate {
    std::shared_ptr<KeyFrame> kf;
    float score = 0.0f;
};

class PlaceRecognizer {
public:
    PlaceRecognizer() = default;
    ~PlaceRecognizer() = default;

    PlaceRecognizer(const PlaceRecognizer&) = delete;
    PlaceRecognizer& operator=(const PlaceRecognizer&) = delete;

    // 维护关键帧索引（线程安全 + 零 KeyFrame 状态污染）
    void AddKeyFrame(const std::shared_ptr<KeyFrame>& kf);
    void EraseKeyFrame(std::uint64_t kf_id);
    void Clear();

    // 回环候选检索：排除与 query_kf 相邻/共视的关键帧，返回按分数降序排列的候选关键帧
    std::vector<PlaceCandidate> FindLoopCandidates(const std::shared_ptr<KeyFrame>& query_kf,
                                                   std::size_t max_candidates = 5) const;

    // 跨子图融合候选检索：仅在非 query_kf 所属地图中检索最相似的 Top-K 关键帧
    std::vector<PlaceCandidate> FindMergeCandidates(const std::shared_ptr<KeyFrame>& query_kf,
                                                    std::size_t max_candidates = 5) const;

    // 丢帧重定位候选检索：返回当前地图中最相似的候选关键帧
    std::vector<PlaceCandidate> FindRelocalizationCandidates(const Frame& query_frame,
                                                             std::size_t max_candidates = 5) const;

    // LibTorch 批量余弦相似度排序：输入 [1, D] 查询向量与 [N, D] 候选库向量，返回降序相似度 [N]
    static torch::Tensor ComputeCosineSimilarity(const torch::Tensor& query_feat,
                                                 const torch::Tensor& gallery_feats);

private:
    struct IndexedEntry {
        std::shared_ptr<KeyFrame> kf;
        torch::Tensor norm_signature;  // [256] float32 L2 归一化描述子均值签名
    };

    static torch::Tensor BuildKfSignature(const KeyFrame& kf, torch::Device device);

    std::vector<PlaceCandidate> ScoreAndRankCandidates(const KeyFrame& query_kf,
                                                       const std::vector<IndexedEntry>& candidates,
                                                       std::size_t max_candidates) const;

    // 按 kf_id 升序存储，天然确定性
    std::map<std::uint64_t, IndexedEntry> entries_;
    mutable std::shared_mutex mutex_;
};

} // namespace ray_gate_slam