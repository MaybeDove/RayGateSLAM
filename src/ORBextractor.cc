#include "ORBextractor.h"

#include "OrbPattern.h"  // 内部数据文件：原样保留 ORB-SLAM3 的 constexpr int kOrbBitPattern31[1024]

#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>
#include <stdexcept>
#include <utility>

namespace ray_gate_slam {
namespace {

namespace F = torch::nn::functional;

constexpr int kPatchSize     = 31;
constexpr int kHalfPatchSize = 15;
constexpr int kEdgeThreshold = 19;
constexpr float kDegToRad    = 3.14159265358979323846f / 180.0f;

// ---------------------------------------------------------------------------
// 1. 内部四叉树节点（彻底隐藏于 .cc，修复内存 4 倍膨胀与非确定性平局排序）
// ---------------------------------------------------------------------------
struct QuadNode {
    std::vector<cv::KeyPoint> keys;
    cv::Point2i ul, ur, bl, br;
    std::list<QuadNode>::iterator it;
    bool no_more = false;

    void Divide(QuadNode& n1, QuadNode& n2, QuadNode& n3, QuadNode& n4) const {
        const int half_x = static_cast<int>(std::ceil(static_cast<float>(ur.x - ul.x) * 0.5f));
        const int half_y = static_cast<int>(std::ceil(static_cast<float>(br.y - ul.y) * 0.5f));

        n1.ul = ul;                     n1.ur = {ul.x + half_x, ul.y};
        n1.bl = {ul.x, ul.y + half_y};  n1.br = {ul.x + half_x, ul.y + half_y};

        n2.ul = n1.ur;                  n2.ur = ur;
        n2.bl = n1.br;                  n2.br = {ur.x, ul.y + half_y};

        n3.ul = n1.bl;                  n3.ur = n1.br;
        n3.bl = bl;                     n3.br = {n1.br.x, bl.y};

        n4.ul = n3.ur;                  n4.ur = n2.br;
        n4.bl = n3.br;                  n4.br = br;

        const std::size_t est = std::max<std::size_t>(1, keys.size() / 4);
        n1.keys.reserve(est); n2.keys.reserve(est);
        n3.keys.reserve(est); n4.keys.reserve(est);

        for (const auto& kp : keys) {
            if (kp.pt.x < n1.ur.x) {
                (kp.pt.y < n1.br.y ? n1.keys : n3.keys).push_back(kp);
            } else {
                (kp.pt.y < n1.br.y ? n2.keys : n4.keys).push_back(kp);
            }
        }
        n1.no_more = (n1.keys.size() == 1);
        n2.no_more = (n2.keys.size() == 1);
        n3.no_more = (n3.keys.size() == 1);
        n4.no_more = (n4.keys.size() == 1);
    }
};

// 严格全序比较：(点数, ul.x, ul.y)，确保 100% 确定性
bool CompareQuadNodes(const std::pair<int, QuadNode*>& a, const std::pair<int, QuadNode*>& b) {
    if (a.first != b.first) return a.first < b.first;
    if (a.second->ul.x != b.second->ul.x) return a.second->ul.x < b.second->ul.x;
    return a.second->ul.y < b.second->ul.y;
}

std::vector<cv::KeyPoint> DistributeQuadTree(const std::vector<cv::KeyPoint>& raw_keys,
                                             int min_x, int max_x, int min_y, int max_y,
                                             int target_n) {
    if (raw_keys.empty() || target_n <= 0) return {};

    const int span_x = std::max(1, max_x - min_x);
    const int span_y = std::max(1, max_y - min_y);
    // 修复原版 nIni 可能为 0 的除零 Bug
    const int n_ini = std::max(1, static_cast<int>(std::lround(static_cast<float>(span_x) / span_y)));
    const float hx  = static_cast<float>(span_x) / static_cast<float>(n_ini);

    std::list<QuadNode> nodes;
    std::vector<QuadNode*> ini_nodes(n_ini);
    for (int i = 0; i < n_ini; ++i) {
        QuadNode node;
        node.ul = {static_cast<int>(hx * i), 0};
        node.ur = {static_cast<int>(hx * (i + 1)), 0};
        node.bl = {node.ul.x, span_y};
        node.br = {node.ur.x, span_y};
        nodes.push_back(std::move(node));
        ini_nodes[i] = &nodes.back();
    }

    for (const auto& kp : raw_keys) {
        // 修复原版 kp.pt.x / hx 在右边界越界的 Bug
        const int bin = std::clamp(static_cast<int>(kp.pt.x / hx), 0, n_ini - 1);
        ini_nodes[bin]->keys.push_back(kp);
    }

    for (auto it = nodes.begin(); it != nodes.end();) {
        if (it->keys.empty()) {
            it = nodes.erase(it);
        } else {
            it->no_more = (it->keys.size() == 1);
            ++it;
        }
    }

    auto pushChild = [&](QuadNode& child, int& to_expand,
                         std::vector<std::pair<int, QuadNode*>>& expandable) {
        if (child.keys.empty()) return;
        nodes.push_front(std::move(child));
        if (nodes.front().keys.size() > 1) {
            ++to_expand;
            nodes.front().it = nodes.begin();
            expandable.emplace_back(static_cast<int>(nodes.front().keys.size()), &nodes.front());
        }
    };

    bool finished = false;
    std::vector<std::pair<int, QuadNode*>> expandable;

    while (!finished) {
        const std::size_t prev_size = nodes.size();
        int to_expand = 0;
        expandable.clear();

        for (auto it = nodes.begin(); it != nodes.end();) {
            if (it->no_more) { ++it; continue; }
            QuadNode n1, n2, n3, n4;
            it->Divide(n1, n2, n3, n4);
            pushChild(n1, to_expand, expandable);
            pushChild(n2, to_expand, expandable);
            pushChild(n3, to_expand, expandable);
            pushChild(n4, to_expand, expandable);
            it = nodes.erase(it);
        }

        if (static_cast<int>(nodes.size()) >= target_n || nodes.size() == prev_size) {
            finished = true;
        } else if (static_cast<int>(nodes.size()) + to_expand * 3 > target_n) {
            while (!finished) {
                const std::size_t inner_prev = nodes.size();
                auto prev_exp = std::move(expandable);
                expandable.clear();
                std::sort(prev_exp.begin(), prev_exp.end(), CompareQuadNodes);

                for (int j = static_cast<int>(prev_exp.size()) - 1; j >= 0; --j) {
                    QuadNode n1, n2, n3, n4;
                    prev_exp[j].second->Divide(n1, n2, n3, n4);
                    int dummy = 0;
                    pushChild(n1, dummy, expandable);
                    pushChild(n2, dummy, expandable);
                    pushChild(n3, dummy, expandable);
                    pushChild(n4, dummy, expandable);
                    nodes.erase(prev_exp[j].second->it);
                    if (static_cast<int>(nodes.size()) >= target_n) break;
                }
                if (static_cast<int>(nodes.size()) >= target_n || nodes.size() == inner_prev) {
                    finished = true;
                }
            }
        }
    }

    std::vector<cv::KeyPoint> result;
    result.reserve(nodes.size());
    for (const auto& node : nodes) {
        auto best_it = std::max_element(
            node.keys.begin(), node.keys.end(),
            [](const cv::KeyPoint& a, const cv::KeyPoint& b) { return a.response < b.response; });
        result.push_back(*best_it);
    }
    return result;
}

float ComputeIcAngle(const cv::Mat& img, cv::Point2f pt, const std::vector<int>& umax) {
    const int cx = std::clamp(cvRound(pt.x), kHalfPatchSize, img.cols - 1 - kHalfPatchSize);
    const int cy = std::clamp(cvRound(pt.y), kHalfPatchSize, img.rows - 1 - kHalfPatchSize);
    const std::uint8_t* center = &img.at<std::uint8_t>(cy, cx);
    const int step = static_cast<int>(img.step1());

    int m_10 = 0, m_01 = 0;
    for (int u = -kHalfPatchSize; u <= kHalfPatchSize; ++u) {
        m_10 += u * center[u];
    }
    for (int v = 1; v <= kHalfPatchSize; ++v) {
        int v_sum = 0;
        const int d = umax[v];
        for (int u = -d; u <= d; ++u) {
            const int val_plus  = center[u + v * step];
            const int val_minus = center[u - v * step];
            v_sum += (val_plus - val_minus);
            m_10  += u * (val_plus + val_minus);
        }
        m_01 += v * v_sum;
    }
    return cv::fastAtan2(static_cast<float>(m_01), static_cast<float>(m_10));
}

// ---------------------------------------------------------------------------
// 2. 内部真实 Seam：双 Adapter（CpuOrbBackend vs TorchOrbBackend）
// ---------------------------------------------------------------------------
class IDescriptorBackend {
public:
    virtual ~IDescriptorBackend() = default;

    // 构建 n_levels 层灰度金字塔（供 FAST 检测与主方向计算）
    virtual std::vector<cv::Mat> BuildPyramid(const cv::Mat& gray,
                                              const std::vector<float>& inv_scales) const = 0;

    // 对所有金字塔层做高斯模糊并批量计算 rBRIEF 描述子
    virtual void ComputeDescriptors(const std::vector<cv::Mat>& pyramid,
                                    const std::vector<std::vector<cv::KeyPoint>>& level_kps,
                                    std::vector<OrbDescriptor>& out_descs,
                                    torch::Tensor& out_tensor) const = 0;
};

// Adapter 1: 纯 CPU 零 LibTorch GPU 同步回退（修复原版越界 Bug，消除宏）
class CpuOrbBackend final : public IDescriptorBackend {
public:
    std::vector<cv::Mat> BuildPyramid(const cv::Mat& gray,
                                      const std::vector<float>& inv_scales) const override {
        const std::size_t levels = inv_scales.size();
        std::vector<cv::Mat> pyr(levels);
        pyr[0] = gray;
        for (std::size_t l = 1; l < levels; ++l) {
            const cv::Size sz(std::max(1, cvRound(gray.cols * inv_scales[l])),
                              std::max(1, cvRound(gray.rows * inv_scales[l])));
            cv::resize(pyr[l - 1], pyr[l], sz, 0, 0, cv::INTER_LINEAR);
        }
        return pyr;
    }

    void ComputeDescriptors(const std::vector<cv::Mat>& pyramid,
                            const std::vector<std::vector<cv::KeyPoint>>& level_kps,
                            std::vector<OrbDescriptor>& out_descs,
                            torch::Tensor& out_tensor) const override {
        std::size_t total = 0;
        for (const auto& v : level_kps) total += v.size();
        out_descs.resize(total);
        if (total == 0) {
            out_tensor = torch::empty({0, 32}, torch::kUInt8);
            return;
        }

        std::size_t offset = 0;
        for (std::size_t l = 0; l < level_kps.size(); ++l) {
            if (level_kps[l].empty()) continue;

            // 先反射填充边界再模糊，彻底根治原版 workingMat.clone() 越界读取 Bug
            cv::Mat padded, blurred;
            cv::copyMakeBorder(pyramid[l], padded, kEdgeThreshold, kEdgeThreshold,
                               kEdgeThreshold, kEdgeThreshold, cv::BORDER_REFLECT_101);
            cv::GaussianBlur(padded, blurred, cv::Size(7, 7), 2.0, 2.0, cv::BORDER_REFLECT_101);

            const int step = static_cast<int>(blurred.step);
            for (const auto& kp : level_kps[l]) {
                const float rad = kp.angle * kDegToRad;
                const float a = std::cos(rad);
                const float b = std::sin(rad);
                const int cx = cvRound(kp.pt.x) + kEdgeThreshold;
                const int cy = cvRound(kp.pt.y) + kEdgeThreshold;
                const std::uint8_t* center = &blurred.at<std::uint8_t>(cy, cx);

                auto sample = [&](int pair_idx, int which) -> std::uint8_t {
                    const int px = kOrbBitPattern31[pair_idx * 4 + which * 2];
                    const int py = kOrbBitPattern31[pair_idx * 4 + which * 2 + 1];
                    const int dy = cvRound(px * b + py * a);
                    const int dx = cvRound(px * a - py * b);
                    return center[dy * step + dx];
                };

                OrbDescriptor& desc = out_descs[offset++];
                for (int byte_i = 0; byte_i < 32; ++byte_i) {
                    std::uint8_t val = 0;
                    for (int bit = 0; bit < 8; ++bit) {
                        const int pidx = byte_i * 8 + bit;
                        if (sample(pidx, 0) < sample(pidx, 1)) {
                            val |= static_cast<std::uint8_t>(1u << bit);
                        }
                    }
                    desc[byte_i] = val;
                }
            }
        }

        torch::NoGradGuard no_grad;
        out_tensor = torch::from_blob(out_descs.data()->data(),
                                      {static_cast<int64_t>(total), 32},
                                      torch::kUInt8).clone();
    }
};

// Adapter 2: 官方 LibTorch ATen 向量化管线（分离式高斯模糊 + 批量 rBRIEF 位打包）
class TorchOrbBackend final : public IDescriptorBackend {
public:
    TorchOrbBackend()
        : device_(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU) {
        torch::NoGradGuard no_grad;
        const auto f_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);

        // 1. 预计算分离式 1D 高斯核 (Size=7, sigma=2.0)
        auto coords = torch::arange(-3, 4, f_opts);
        auto g1d = torch::exp(-0.5f * coords * coords / 4.0f);
        g1d = g1d / g1d.sum();
        gauss_h_ = g1d.view({1, 1, 1, 7});
        gauss_v_ = g1d.view({1, 1, 7, 1});

        // 2. 预上传 256 对 rBRIEF 采样偏移至目标设备 [1, 256]
        std::array<float, 256> p0x{}, p0y{}, p1x{}, p1y{};
        for (int i = 0; i < 256; ++i) {
            p0x[i] = static_cast<float>(kOrbBitPattern31[i * 4 + 0]);
            p0y[i] = static_cast<float>(kOrbBitPattern31[i * 4 + 1]);
            p1x[i] = static_cast<float>(kOrbBitPattern31[i * 4 + 2]);
            p1y[i] = static_cast<float>(kOrbBitPattern31[i * 4 + 3]);
        }
        p0x_ = torch::from_blob(p0x.data(), {1, 256}, torch::kFloat32).to(device_, false);
        p0y_ = torch::from_blob(p0y.data(), {1, 256}, torch::kFloat32).to(device_, false);
        p1x_ = torch::from_blob(p1x.data(), {1, 256}, torch::kFloat32).to(device_, false);
        p1y_ = torch::from_blob(p1y.data(), {1, 256}, torch::kFloat32).to(device_, false);

        // 3. 位打包权重 [1, 1, 8]: {1, 2, 4, 8, 16, 32, 64, 128}
        std::array<std::int16_t, 8> w{1, 2, 4, 8, 16, 32, 64, 128};
        bit_weights_ = torch::from_blob(w.data(), {1, 1, 8}, torch::kInt16).to(device_, false);
    }

    std::vector<cv::Mat> BuildPyramid(const cv::Mat& gray,
                                      const std::vector<float>& inv_scales) const override {
        // 灰度金字塔在 CPU 侧直接供 OpenCV SIMD FAST 使用，避免无谓的 H2D->D2H 往返
        const std::size_t levels = inv_scales.size();
        std::vector<cv::Mat> pyr(levels);
        pyr[0] = gray;
        for (std::size_t l = 1; l < levels; ++l) {
            const cv::Size sz(std::max(1, cvRound(gray.cols * inv_scales[l])),
                              std::max(1, cvRound(gray.rows * inv_scales[l])));
            cv::resize(pyr[l - 1], pyr[l], sz, 0, 0, cv::INTER_LINEAR);
        }
        return pyr;
    }

    void ComputeDescriptors(const std::vector<cv::Mat>& pyramid,
                            const std::vector<std::vector<cv::KeyPoint>>& level_kps,
                            std::vector<OrbDescriptor>& out_descs,
                            torch::Tensor& out_tensor) const override {
        torch::NoGradGuard no_grad;

        std::vector<torch::Tensor> level_desc_tensors;
        level_desc_tensors.reserve(level_kps.size());

        for (std::size_t l = 0; l < level_kps.size(); ++l) {
            const auto& kps = level_kps[l];
            const auto m = static_cast<int64_t>(kps.size());
            if (m == 0) continue;

            // 1. 上传当前层图像 -> 官方反射填充 + 分离式高斯卷积
            cv::Mat contig = pyramid[l].isContinuous() ? pyramid[l] : pyramid[l].clone();
            const int64_t h = contig.rows;
            const int64_t w = contig.cols;
            auto img_t = torch::from_blob(contig.data, {1, 1, h, w}, torch::kUInt8)
                             .to(device_, torch::kFloat32, /*non_blocking=*/false);

            auto padded = F::pad(img_t, F::PadFuncOptions({3, 3, 3, 3}).mode(torch::kReflect));
            auto blurred = F::conv2d(F::conv2d(padded, gauss_h_), gauss_v_)
                               .round().clamp(0.0f, 255.0f).view({h * w});

            // 2. 打包当前层关键点坐标与角度并一次性上传
            std::vector<float> kx_buf(m), ky_buf(m), rad_buf(m);
            for (int64_t i = 0; i < m; ++i) {
                kx_buf[i]  = static_cast<float>(cvRound(kps[i].pt.x));
                ky_buf[i]  = static_cast<float>(cvRound(kps[i].pt.y));
                rad_buf[i] = kps[i].angle * kDegToRad;
            }
            auto kx  = torch::from_blob(kx_buf.data(),  {m, 1}, torch::kFloat32).to(device_, false);
            auto ky  = torch::from_blob(ky_buf.data(),  {m, 1}, torch::kFloat32).to(device_, false);
            auto rad = torch::from_blob(rad_buf.data(), {m, 1}, torch::kFloat32).to(device_, false);
            auto a = torch::cos(rad);
            auto b = torch::sin(rad);

            // 3. 整层 M x 256 批量旋转采样 + 安全边界钳位
            auto x0 = (kx + torch::round(p0x_ * a - p0y_ * b)).to(torch::kLong).clamp(0, w - 1);
            auto y0 = (ky + torch::round(p0x_ * b + p0y_ * a)).to(torch::kLong).clamp(0, h - 1);
            auto x1 = (kx + torch::round(p1x_ * a - p1y_ * b)).to(torch::kLong).clamp(0, w - 1);
            auto y1 = (ky + torch::round(p1x_ * b + p1y_ * a)).to(torch::kLong).clamp(0, h - 1);

            auto v0 = blurred.index_select(0, (y0 * w + x0).view({-1})).view({m, 256});
            auto v1 = blurred.index_select(0, (y1 * w + x1).view({-1})).view({m, 256});

            // 4. 向量化 256-bit -> 32-byte 打包（与原版位序 100% 一致）
            auto bits = (v0 < v1).to(torch::kInt16).view({m, 32, 8});
            auto desc = (bits * bit_weights_).sum(/*dim=*/-1).to(torch::kUInt8);
            level_desc_tensors.push_back(std::move(desc));
        }

        if (level_desc_tensors.empty()) {
            out_descs.clear();
            out_tensor = torch::empty({0, 32}, torch::TensorOptions().dtype(torch::kUInt8).device(device_));
            return;
        }

        out_tensor = (level_desc_tensors.size() == 1)
                         ? level_desc_tensors.front()
                         : torch::cat(level_desc_tensors, /*dim=*/0);

        auto cpu_desc = out_tensor.cpu().contiguous();
        const auto total = static_cast<std::size_t>(cpu_desc.size(0));
        out_descs.resize(total);
        std::memcpy(out_descs.data()->data(), cpu_desc.data_ptr<std::uint8_t>(), total * 32);
    }

private:
    torch::Device device_;
    torch::Tensor gauss_h_, gauss_v_;
    torch::Tensor p0x_, p0y_, p1x_, p1y_;
    torch::Tensor bit_weights_;
};

} // namespace

// ---------------------------------------------------------------------------
// 3. ORBextractor::Impl 与公开接口实现
// ---------------------------------------------------------------------------
struct ORBextractor::Impl {
    OrbConfig config;
    std::vector<float> scale_factors;
    std::vector<float> inv_scale_factors;
    std::vector<float> level_sigma2;
    std::vector<float> inv_level_sigma2;
    std::vector<int> features_per_level;
    std::vector<int> umax;
    std::unique_ptr<IDescriptorBackend> backend;

    Impl(const OrbConfig& cfg, OrbBackendType backend_type) : config(cfg) {
        const int n_levels = std::max(1, config.n_levels);
        scale_factors.resize(n_levels);
        inv_scale_factors.resize(n_levels);
        level_sigma2.resize(n_levels);
        inv_level_sigma2.resize(n_levels);

        scale_factors[0] = 1.0f;
        level_sigma2[0]  = 1.0f;
        for (int i = 1; i < n_levels; ++i) {
            scale_factors[i] = scale_factors[i - 1] * config.scale_factor;
            level_sigma2[i]  = scale_factors[i] * scale_factors[i];
        }
        for (int i = 0; i < n_levels; ++i) {
            inv_scale_factors[i] = 1.0f / scale_factors[i];
            inv_level_sigma2[i]  = 1.0f / level_sigma2[i];
        }

        // 按几何级数分配每层目标特征点数
        features_per_level.resize(n_levels);
        const float factor = 1.0f / config.scale_factor;
        float desired = config.n_features * (1.0f - factor) /
                        (1.0f - std::pow(factor, static_cast<float>(n_levels)));
        int sum = 0;
        for (int l = 0; l < n_levels - 1; ++l) {
            features_per_level[l] = cvRound(desired);
            sum += features_per_level[l];
            desired *= factor;
        }
        features_per_level[n_levels - 1] = std::max(config.n_features - sum, 0);

        // 预计算圆形 Patch 的行半宽表（用于 IC_Angle 主方向）
        umax.resize(kHalfPatchSize + 1);
        const int vmax = cvFloor(kHalfPatchSize * std::sqrt(2.0f) * 0.5f + 1.0f);
        const int vmin = cvCeil(kHalfPatchSize * std::sqrt(2.0f) * 0.5f);
        const double hp2 = static_cast<double>(kHalfPatchSize * kHalfPatchSize);
        for (int v = 0; v <= vmax; ++v) {
            umax[v] = cvRound(std::sqrt(hp2 - v * v));
        }
        for (int v = kHalfPatchSize, v0 = 0; v >= vmin; --v) {
            while (umax[v0] == umax[v0 + 1]) ++v0;
            umax[v] = v0++;
        }

        if (backend_type == OrbBackendType::LibTorch) {
            backend = std::make_unique<TorchOrbBackend>();
        } else {
            backend = std::make_unique<CpuOrbBackend>();
        }
    }
};

ORBextractor::ORBextractor(const OrbConfig& config, OrbBackendType backend)
    : impl_(std::make_unique<Impl>(config, backend)) {}

ORBextractor::~ORBextractor() = default;
ORBextractor::ORBextractor(ORBextractor&&) noexcept = default;
ORBextractor& ORBextractor::operator=(ORBextractor&&) noexcept = default;

OrbExtractionResult ORBextractor::Extract(const cv::Mat& gray, const cv::Mat& mask) const {
    OrbExtractionResult res;
    if (gray.empty()) return res;
    if (gray.type() != CV_8UC1) {
        throw std::invalid_argument("ORBextractor::Extract requires CV_8UC1 grayscale input.");
    }

    const int n_levels = impl_->config.n_levels;
    const std::vector<cv::Mat> pyramid = impl_->backend->BuildPyramid(gray, impl_->inv_scale_factors);

    // 1. 逐层网格 FAST 提取 + 确定性四叉树均匀化 + IC_Angle 主方向
    std::vector<std::vector<cv::KeyPoint>> level_kps(n_levels);
    constexpr float kCellW = 35.0f;

    for (int level = 0; level < n_levels; ++level) {
        const int min_bx = kEdgeThreshold - 3;
        const int min_by = min_bx;
        const int max_bx = pyramid[level].cols - kEdgeThreshold + 3;
        const int max_by = pyramid[level].rows - kEdgeThreshold + 3;
        if (max_bx <= min_bx + 6 || max_by <= min_by + 6) continue;

        const float width  = static_cast<float>(max_bx - min_bx);
        const float height = static_cast<float>(max_by - min_by);
        // 修复原版高层金字塔 width < 35 时除零 Bug
        const int n_cols = std::max(1, static_cast<int>(width / kCellW));
        const int n_rows = std::max(1, static_cast<int>(height / kCellW));
        const int w_cell = static_cast<int>(std::ceil(width / n_cols));
        const int h_cell = static_cast<int>(std::ceil(height / n_rows));

        std::vector<cv::KeyPoint> raw_kps;
        raw_kps.reserve(impl_->config.n_features * 4);

        for (int i = 0; i < n_rows; ++i) {
            const int ini_y = min_by + i * h_cell;
            if (ini_y >= max_by - 3) continue;
            const int end_y = std::min(max_by, ini_y + h_cell + 6);

            for (int j = 0; j < n_cols; ++j) {
                const int ini_x = min_bx + j * w_cell;
                if (ini_x >= max_bx - 6) continue;
                const int end_x = std::min(max_bx, ini_x + w_cell + 6);

                std::vector<cv::KeyPoint> cell_kps;
                cv::FAST(pyramid[level].rowRange(ini_y, end_y).colRange(ini_x, end_x),
                         cell_kps, impl_->config.init_th_fast, true);
                if (cell_kps.empty()) {
                    cv::FAST(pyramid[level].rowRange(ini_y, end_y).colRange(ini_x, end_x),
                             cell_kps, impl_->config.min_th_fast, true);
                }

                for (auto& kp : cell_kps) {
                    kp.pt.x += static_cast<float>(j * w_cell);
                    kp.pt.y += static_cast<float>(i * h_cell);
                    raw_kps.push_back(kp);
                }
            }
        }

        auto dispersed = DistributeQuadTree(raw_kps, min_bx, max_bx, min_by, max_by,
                                            impl_->features_per_level[level]);

        const float scale = impl_->scale_factors[level];
        const float scaled_patch = static_cast<float>(kPatchSize) * scale;
        auto& out_level = level_kps[level];
        out_level.reserve(dispersed.size());

        for (auto& kp : dispersed) {
            kp.pt.x += static_cast<float>(min_bx);
            kp.pt.y += static_cast<float>(min_by);
            kp.octave = level;
            kp.size   = scaled_patch;

            // 支持可选掩膜过滤（遵循 OpenCV 惯例：mask == 0 剔除）
            if (!mask.empty()) {
                const int ox = std::clamp(cvRound(kp.pt.x * scale), 0, mask.cols - 1);
                const int oy = std::clamp(cvRound(kp.pt.y * scale), 0, mask.rows - 1);
                if (mask.at<std::uint8_t>(oy, ox) == 0) continue;
            }

            kp.angle = ComputeIcAngle(pyramid[level], kp.pt, impl_->umax);
            out_level.push_back(kp);
        }
    }

    // 2. 通过 Seam 批量计算全部层的 rBRIEF 描述子（CPU 或 LibTorch）
    impl_->backend->ComputeDescriptors(pyramid, level_kps, res.descriptors, res.descriptors_tensor);

    // 3. 将特征点坐标还原至第 0 层原图尺度
    res.keypoints.reserve(res.descriptors.size());
    for (int level = 0; level < n_levels; ++level) {
        const float scale = impl_->scale_factors[level];
        for (auto& kp : level_kps[level]) {
            if (level != 0) kp.pt *= scale;
            res.keypoints.push_back(kp);
        }
    }

    return res;
}

int ORBextractor::Levels() const noexcept { return impl_->config.n_levels; }
float ORBextractor::ScaleFactor() const noexcept { return impl_->config.scale_factor; }
const std::vector<float>& ORBextractor::ScaleFactors() const noexcept { return impl_->scale_factors; }
const std::vector<float>& ORBextractor::InvScaleFactors() const noexcept { return impl_->inv_scale_factors; }
const std::vector<float>& ORBextractor::LevelSigma2() const noexcept { return impl_->level_sigma2; }
const std::vector<float>& ORBextractor::InvLevelSigma2() const noexcept { return impl_->inv_level_sigma2; }

} // namespace ray_gate_slam