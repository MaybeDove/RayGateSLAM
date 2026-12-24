#include "Map.h"
#include "PlaceRecognizer.h"
#include "TorchDescriptorAdapter.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace ray_gate_slam {
namespace {

namespace F = torch::nn::functional;

// 统计两帧之间共享的 256-bit 量化词桶计数与局部描述子汉明近似分
float ComputeDescriptorOverlapScore(const KeyFrame& kf_a, const KeyFrame& kf_b) {
    const auto& descs_a = kf_a.Descriptors();
    const auto& descs_b = kf_b.Descriptors();
    if (descs_a.empty() || descs_b.empty()) return 0.0f;

    // 将每个 32 字节描述子的前 2 字节作为粗粒度词桶索引（0..65535）
    std::unordered_map<std::uint16_t, int> bucket_a;
    bucket_a.reserve(descs_a.size());
    for (const auto& d : descs_a) {
        const auto key = static_cast<std::uint16_t>((static_cast<std::uint16_t>(d[0]) << 8) | d[1]);
        bucket_a[key] += 1;
    }

    int shared = 0;
    for (const auto& d : descs_b) {
        const auto key = static_cast<std::uint16_t>((static_cast<std::uint16_t>(d[0]) << 8) | d[1]);
        auto it = bucket_a.find(key);
        if (it != bucket_a.end() && it->second > 0) {
            ++shared;
            it->second -= 1;
        }
    }

    const float denom = static_cast<float>(std::min(descs_a.size(), descs_b.size()));
    return denom > 0.0f ? static_cast<float>(shared) / denom : 0.0f;
}

} // namespace

torch::Tensor PlaceRecognizer::BuildKfSignature(const KeyFrame& kf, torch::Device device) {
    torch::NoGradGuard no_grad;
    auto desc_u8 = kf.GetDescriptorsTensor(device);  // [N, 32] uint8
    if (desc_u8.size(0) == 0) {
        return torch::zeros({256}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    }

    auto shifts = torch::arange(8, torch::TensorOptions().dtype(torch::kUInt8).device(device))
                      .view({1, 1, 8});
    auto bits = torch::bitwise_and(torch::bitwise_right_shift(desc_u8.unsqueeze(-1), shifts), 1)
                    .view({desc_u8.size(0), 256})
                    .to(torch::kFloat32);
    auto mean_vec = bits.mean(/*dim=*/0);
    return F::normalize(mean_vec, F::NormalizeFuncOptions().p(2.0).dim(0));
}

torch::Tensor PlaceRecognizer::ComputeCosineSimilarity(const torch::Tensor& query_feat,
                                                     const torch::Tensor& gallery_feats) {
    torch::NoGradGuard no_grad;
    if (query_feat.numel() == 0 || gallery_feats.numel() == 0) {
        return torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(query_feat.device()));
    }
    auto q_norm = F::normalize(query_feat.to(torch::kFloat32).reshape({1, -1}),
                               F::NormalizeFuncOptions().p(2.0).dim(1));
    auto g_norm = F::normalize(gallery_feats.to(torch::kFloat32).to(q_norm.device()),
                               F::NormalizeFuncOptions().p(2.0).dim(1));
    // [1, D] @ [D, N] -> [1, N] -> [N]
    return torch::matmul(q_norm, g_norm.t()).squeeze(0);
}

void PlaceRecognizer::AddKeyFrame(const std::shared_ptr<KeyFrame>& kf) {
    if (!kf || kf->IsBad()) return;
    // 256 维向量检索在 CPU 上耗时 < 0.2 ms，避免后台线程触发 CUDA 同步抢占 SemanticFrontend
    IndexedEntry entry{kf, BuildKfSignature(*kf, torch::kCPU)};

    std::unique_lock lock(mutex_);
    entries_[kf->Id()] = std::move(entry);
}

void PlaceRecognizer::EraseKeyFrame(std::uint64_t kf_id) {
    std::unique_lock lock(mutex_);
    entries_.erase(kf_id);
}

void PlaceRecognizer::Clear() {
    std::unique_lock lock(mutex_);
    entries_.clear();
}

std::vector<PlaceCandidate> PlaceRecognizer::ScoreAndRankCandidates(
    const KeyFrame& query_kf,
    const std::vector<IndexedEntry>& candidates,
    std::size_t max_candidates) const {
    if (candidates.empty() || max_candidates == 0) return {};

    const torch::Device dev = candidates.front().norm_signature.device();
    auto q_sig = BuildKfSignature(query_kf, dev);
    std::vector<torch::Tensor> sigs;
    sigs.reserve(candidates.size());
    for (const auto& c : candidates) sigs.push_back(c.norm_signature);

    auto gallery = torch::stack(sigs, /*dim=*/0);
    auto cos_sim_cpu = ComputeCosineSimilarity(q_sig, gallery).cpu();
    auto sim_acc = cos_sim_cpu.accessor<float, 1>();

    std::vector<PlaceCandidate> scored;
    scored.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const float overlap = ComputeDescriptorOverlapScore(query_kf, *candidates[i].kf);
        const float total_score = 0.6f * std::max(0.0f, sim_acc[i]) + 0.4f * overlap;
        scored.push_back({candidates[i].kf, total_score});
    }

    // 严格全序：分数降序，平局按 kf->Id() 升序（天然确定性）
    std::sort(scored.begin(), scored.end(), [](const PlaceCandidate& a, const PlaceCandidate& b) {
        if (std::abs(a.score - b.score) > 1e-6f) return a.score > b.score;
        return a.kf->Id() < b.kf->Id();
    });

    if (scored.size() > max_candidates) scored.resize(max_candidates);
    return scored;
}

std::vector<PlaceCandidate> PlaceRecognizer::FindLoopCandidates(
    const std::shared_ptr<KeyFrame>& query_kf,
    std::size_t max_candidates) const {
    if (!query_kf || query_kf->IsBad() || max_candidates == 0) return {};
    auto query_map = query_kf->GetMap();
    if (!query_map) return {};

    std::unordered_set<std::uint64_t> excluded_ids{query_kf->Id()};
    for (const auto& cov : query_kf->GetCovisiblesByWeight(15)) {
        if (cov) excluded_ids.insert(cov->Id());
    }

    std::vector<IndexedEntry> candidates;
    {
        std::shared_lock lock(mutex_);
        candidates.reserve(entries_.size());
        for (const auto& [kf_id, entry] : entries_) {
            if (excluded_ids.count(kf_id)) continue;
            if (!entry.kf || entry.kf->IsBad()) continue;
            auto cand_map = entry.kf->GetMap();
            if (!cand_map || cand_map->Id() != query_map->Id()) continue;
            if (query_kf->Id() > kf_id && (query_kf->Id() - kf_id) < 20) continue;
            candidates.push_back(entry);
        }
    }
    return ScoreAndRankCandidates(*query_kf, candidates, max_candidates);
}

std::vector<PlaceCandidate> PlaceRecognizer::FindMergeCandidates(
    const std::shared_ptr<KeyFrame>& query_kf,
    std::size_t max_candidates) const {
    if (!query_kf || query_kf->IsBad() || max_candidates == 0) return {};
    auto query_map = query_kf->GetMap();
    if (!query_map) return {};

    std::vector<IndexedEntry> candidates;
    {
        std::shared_lock lock(mutex_);
        candidates.reserve(entries_.size());
        for (const auto& [kf_id, entry] : entries_) {
            if (!entry.kf || entry.kf->IsBad()) continue;
            auto cand_map = entry.kf->GetMap();
            if (!cand_map || cand_map->Id() == query_map->Id()) continue;
            candidates.push_back(entry);
        }
    }
    return ScoreAndRankCandidates(*query_kf, candidates, max_candidates);
}

std::vector<PlaceCandidate> PlaceRecognizer::FindRelocalizationCandidates(
    const Frame& query_frame,
    std::size_t max_candidates) const {
    if (query_frame.NumKeyPoints() == 0 || max_candidates == 0) return {};

    std::vector<IndexedEntry> candidates;
    {
        std::shared_lock lock(mutex_);
        candidates.reserve(entries_.size());
        for (const auto& [kf_id, entry] : entries_) {
            if (entry.kf && !entry.kf->IsBad()) {
                candidates.push_back(entry);
            }
        }
    }
    if (candidates.empty()) return {};

    const torch::Device dev = candidates.front().norm_signature.device();
    auto cur_desc = DescriptorsToTensor(query_frame.Descriptors(), dev);
    auto shifts = torch::arange(8, torch::TensorOptions().dtype(torch::kUInt8).device(dev))
                      .view({1, 1, 8});
    auto q_sig = F::normalize(
        torch::bitwise_and(torch::bitwise_right_shift(cur_desc.unsqueeze(-1), shifts), 1)
            .view({cur_desc.size(0), 256})
            .to(torch::kFloat32)
            .mean(/*dim=*/0),
        F::NormalizeFuncOptions().p(2.0).dim(0));

    std::vector<torch::Tensor> sigs;
    sigs.reserve(candidates.size());
    for (const auto& c : candidates) sigs.push_back(c.norm_signature);
    auto cos_sim_cpu = ComputeCosineSimilarity(q_sig, torch::stack(sigs, /*dim=*/0)).cpu();
    auto sim_acc = cos_sim_cpu.accessor<float, 1>();

    std::vector<PlaceCandidate> scored;
    scored.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        scored.push_back({candidates[i].kf, sim_acc[i]});
    }

    std::sort(scored.begin(), scored.end(), [](const PlaceCandidate& a, const PlaceCandidate& b) {
        if (std::abs(a.score - b.score) > 1e-6f) return a.score > b.score;
        return a.kf->Id() < b.kf->Id();
    });

    if (scored.size() > max_candidates) scored.resize(max_candidates);
    return scored;
}

} // namespace ray_gate_slam