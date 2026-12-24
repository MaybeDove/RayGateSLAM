// include/DynamicHygiene.h
#pragma once

#include "SystemConfig.h"

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ray_gate_slam {

struct FreeSpaceConflict {
    int u = 0;
    int v = 0;
    float z_obs = 0.0f;
};

// 统一封装全部离散动态防毒化机制（掩膜膨胀 + 距离场裕度 + 自由空间门控 + 稀疏物理出生门控）
class DynamicHygiene {
public:
    class BirthGate {
    public:
        bool Allows(const cv::Point2f& pt) const;

    private:
        friend class DynamicHygiene;
        BirthGate(const HygieneConfig& cfg,
                  const cv::Mat& depth_m,
                  const cv::Mat& raw_prior_mask,
                  const cv::Mat& freespace_mask);

        bool enabled_     = false;
        bool has_prior_   = false;
        bool has_fs_      = false;
        int rows_         = 0;
        int cols_         = 0;
        int r_dilate_     = 0;
        int r_birth_      = 0;
        float max_jump_m_ = 0.10f;

        cv::Mat depth_m_;
        cv::Mat raw_prior_mask_;
        cv::Mat freespace_mask_;
    };

    explicit DynamicHygiene(const HygieneConfig& cfg) : cfg_(cfg) {}

    // 1. [Tracking 前端] 尺度感知距离场关键点过滤（原地过滤 keypoints 与 descriptors）
    template <typename DescT>
    void FilterKeyPoints(const cv::Mat& raw_prior_mask,
                         const std::vector<float>& scale_factors,
                         std::vector<cv::KeyPoint>& keypoints,
                         std::vector<DescT>& descriptors) const {
        if (raw_prior_mask.empty() || keypoints.empty()) return;

        const std::vector<std::size_t> keep =
            SelectStaticKeyPointIndices(raw_prior_mask, scale_factors, keypoints);
        if (keep.size() == keypoints.size()) return;

        std::vector<cv::KeyPoint> filtered_kps;
        std::vector<DescT> filtered_descs;
        filtered_kps.reserve(keep.size());
        filtered_descs.reserve(keep.size());
        for (const std::size_t idx : keep) {
            filtered_kps.push_back(keypoints[idx]);
            filtered_descs.push_back(descriptors[idx]);
        }
        keypoints   = std::move(filtered_kps);
        descriptors = std::move(filtered_descs);
    }

    // 2. [Tracking 局部地图投影] 判定单点是否存在自由空间深度冲突；若为近景冲突则记录
    bool CheckFreeSpaceConflict(float proj_u, float proj_v, float proj_depth,
                                const cv::Mat& depth_m,
                                std::vector<FreeSpaceConflict>& out_close_conflicts) const;

    // 3. [Tracking 局部地图投影] 生成近景遮挡掩膜（支持全局计数或 2.5D 局部聚类 + 焦距归一化半径）
    cv::Mat BuildFreeSpaceMask(const std::vector<FreeSpaceConflict>& close_conflicts,
                               cv::Size img_size,
                               float fx = 535.4f) const;

    // 4. [Tracking 建图前] 构造稀疏 CPU 出生门控查询器（零 H2D/D2H 同步）
    BirthGate MakeBirthGate(const cv::Mat& depth_m,
                            const cv::Mat& raw_prior_mask,
                            const cv::Mat& freespace_mask = {}) const;

    const HygieneConfig& Config() const noexcept { return cfg_; }

private:
    std::vector<std::size_t> SelectStaticKeyPointIndices(
        const cv::Mat& raw_prior_mask,
        const std::vector<float>& scale_factors,
        const std::vector<cv::KeyPoint>& keypoints) const;

    HygieneConfig cfg_;
};

} // namespace ray_gate_slam