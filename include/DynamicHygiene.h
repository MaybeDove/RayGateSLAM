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

    bool CheckFreeSpaceConflict(float proj_u, float proj_v, float proj_depth,
                                const cv::Mat& depth_m,
                                std::vector<FreeSpaceConflict>& out_close_conflicts) const;

    cv::Mat BuildFreeSpaceMask(const std::vector<FreeSpaceConflict>& close_conflicts,
                               cv::Size img_size,
                               float fx = 535.4f) const;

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