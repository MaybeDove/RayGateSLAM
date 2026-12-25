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

    void AddKeyFrame(const std::shared_ptr<KeyFrame>& kf);
    void EraseKeyFrame(std::uint64_t kf_id);
    void Clear();

    std::vector<PlaceCandidate> FindLoopCandidates(const std::shared_ptr<KeyFrame>& query_kf,
                                                   std::size_t max_candidates = 5) const;

    std::vector<PlaceCandidate> FindMergeCandidates(const std::shared_ptr<KeyFrame>& query_kf,
                                                    std::size_t max_candidates = 5) const;

    std::vector<PlaceCandidate> FindRelocalizationCandidates(const Frame& query_frame,
                                                             std::size_t max_candidates = 5) const;

    static torch::Tensor ComputeCosineSimilarity(const torch::Tensor& query_feat,
                                                 const torch::Tensor& gallery_feats);

private:
    struct IndexedEntry {
        std::shared_ptr<KeyFrame> kf;
        torch::Tensor norm_signature;
    };

    static torch::Tensor BuildKfSignature(const KeyFrame& kf, torch::Device device);

    std::vector<PlaceCandidate> ScoreAndRankCandidates(const KeyFrame& query_kf,
                                                       const std::vector<IndexedEntry>& candidates,
                                                       std::size_t max_candidates) const;

    std::map<std::uint64_t, IndexedEntry> entries_;
    mutable std::shared_mutex mutex_;
};

} // namespace ray_gate_slam