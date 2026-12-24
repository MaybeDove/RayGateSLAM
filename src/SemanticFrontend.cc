#include "SemanticFrontend.h"

#include <torch/script.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ray_gate_slam {
namespace {

namespace F = torch::nn::functional;

struct LetterboxMeta {
    float scale = 1.0f;
    int new_w = 0;
    int new_h = 0;
    int pad_left = 0;
    int pad_right = 0;
    int pad_top = 0;
    int pad_bottom = 0;
};

LetterboxMeta ComputeLetterbox(int orig_w, int orig_h, int target_size) {
    LetterboxMeta m;
    m.scale = std::min(static_cast<float>(target_size) / orig_w,
                       static_cast<float>(target_size) / orig_h);
    m.new_w = static_cast<int>(std::lround(orig_w * m.scale));
    m.new_h = static_cast<int>(std::lround(orig_h * m.scale));
    const int dw = target_size - m.new_w;
    const int dh = target_size - m.new_h;
    m.pad_left   = dw / 2;
    m.pad_right  = dw - m.pad_left;
    m.pad_top    = dh / 2;
    m.pad_bottom = dh - m.pad_top;
    return m;
}

// 基于官方 ATen 广播的矩阵化 NMS（输入 boxes: [K, 4] 已按置信度降序排列）
std::vector<int64_t> MatrixNmsSorted(const torch::Tensor& boxes, float iou_thres) {
    const int64_t k = boxes.size(0);
    if (k == 0) return {};

    auto x1 = boxes.select(1, 0), y1 = boxes.select(1, 1);
    auto x2 = boxes.select(1, 2), y2 = boxes.select(1, 3);
    auto areas = (x2 - x1).clamp_min(0.0f) * (y2 - y1).clamp_min(0.0f);

    auto inter_w = (torch::minimum(x2.unsqueeze(1), x2.unsqueeze(0)) -
                    torch::maximum(x1.unsqueeze(1), x1.unsqueeze(0))).clamp_min(0.0f);
    auto inter_h = (torch::minimum(y2.unsqueeze(1), y2.unsqueeze(0)) -
                    torch::maximum(y1.unsqueeze(1), y1.unsqueeze(0))).clamp_min(0.0f);
    auto inter = inter_w * inter_h;
    auto iou_cpu = (inter / (areas.unsqueeze(1) + areas.unsqueeze(0) - inter + 1e-6f)).cpu();

    auto iou_acc = iou_cpu.accessor<float, 2>();
    std::vector<std::uint8_t> suppressed(k, 0);
    std::vector<int64_t> keep;
    keep.reserve(k);

    for (int64_t i = 0; i < k; ++i) {
        if (suppressed[i]) continue;
        keep.push_back(i);
        for (int64_t j = i + 1; j < k; ++j) {
            if (!suppressed[j] && iou_acc[i][j] > iou_thres) {
                suppressed[j] = 1;
            }
        }
    }
    return keep;
}

} // namespace

struct SemanticFrontend::Impl {
    SemanticConfig config;
    torch::Device device{torch::kCPU};
    torch::ScalarType infer_dtype{torch::kFloat32};
    torch::jit::script::Module model;

    explicit Impl(const SemanticConfig& cfg) : config(cfg) {
        if (config.model_path.empty()) {
            throw std::runtime_error("SemanticFrontend: model_path is empty.");
        }
        if (torch::cuda::is_available()) {
            device = torch::Device(torch::kCUDA);
            infer_dtype = config.use_fp16 ? torch::kHalf : torch::kFloat32;
        }

        torch::NoGradGuard no_grad;
        model = torch::jit::load(config.model_path, device);
        model.eval();

        // 预热模型（触发 cuDNN / JIT 图优化）
        const int sz = config.input_size;
        auto dummy = torch::zeros({1, 3, sz, sz},
                                  torch::TensorOptions().device(device).dtype(infer_dtype));
        for (int i = 0; i < 2; ++i) {
            model.forward({dummy});
        }
        if (device.is_cuda()) {
            torch::cuda::synchronize();
        }
    }
};

SemanticFrontend::SemanticFrontend(const SemanticConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

SemanticFrontend::~SemanticFrontend() = default;

bool SemanticFrontend::IsCuda() const noexcept {
    return impl_->device.is_cuda();
}

SemanticResult SemanticFrontend::Infer(const cv::Mat& image, bool is_rgb) const {
    SemanticResult res;
    if (image.empty()) return res;

    const auto t0 = std::chrono::steady_clock::now();
    torch::NoGradGuard no_grad;

    const int orig_h = image.rows;
    const int orig_w = image.cols;
    const int sz = impl_->config.input_size;
    const LetterboxMeta lb = ComputeLetterbox(orig_w, orig_h, sz);

    // 1. 全链路设备端预处理：安全 H2D 上传 -> BGR/RGB 对齐 -> 双线性缩放 -> Letterbox 填充
    cv::Mat contig = image.isContinuous() ? image : image.clone();
    auto raw = torch::from_blob(const_cast<std::uint8_t*>(contig.data),
                                {orig_h, orig_w, 3}, torch::kByte)
                   .to(impl_->device, /*non_blocking=*/false);
    if (!is_rgb) {
        raw = raw.flip({2});
    }

    auto chw = raw.permute({2, 0, 1}).unsqueeze(0).to(impl_->infer_dtype).div_(255.0f);
    auto resized = F::interpolate(
        chw, F::InterpolateFuncOptions()
                 .size(std::vector<int64_t>{lb.new_h, lb.new_w})
                 .mode(torch::kBilinear)
                 .align_corners(false));
    auto input = F::pad(
        resized, F::PadFuncOptions({lb.pad_left, lb.pad_right, lb.pad_top, lb.pad_bottom})
                     .mode(torch::kConstant)
                     .value(114.0 / 255.0));

    // 2. 前向推理与置信度过滤
    auto out_tuple = impl_->model.forward({input}).toTuple();
    auto preds  = out_tuple->elements()[0].toTensor().squeeze(0).transpose(0, 1).to(torch::kFloat32);
    auto protos = out_tuple->elements()[1].toTensor().squeeze(0).to(torch::kFloat32);

    const int64_t num_classes = preds.size(1) - 4 - 32;
    auto [max_scores, max_cls] = preds.slice(1, 4, 4 + num_classes).max(1);
    auto conf_mask = (max_scores > impl_->config.conf_threshold);

    auto cand_preds  = preds.index({conf_mask});
    auto cand_scores = max_scores.index({conf_mask});
    auto cand_cls    = max_cls.index({conf_mask});

    if (cand_preds.size(0) == 0) {
        res.prior_dynamic_mask = cv::Mat::zeros(orig_h, orig_w, CV_8UC1);
        res.instance_mask      = cv::Mat::zeros(orig_h, orig_w, CV_16UC1);
        res.infer_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    // 3. 按置信度降序排序 + 矩阵化 NMS
    auto [sorted_scores, sort_order] = cand_scores.sort(/*dim=*/0, /*descending=*/true);
    cand_preds = cand_preds.index_select(0, sort_order);
    cand_cls   = cand_cls.index_select(0, sort_order);

    auto cx = cand_preds.select(1, 0), cy = cand_preds.select(1, 1);
    auto hw = cand_preds.select(1, 2) * 0.5f, hh = cand_preds.select(1, 3) * 0.5f;
    auto boxes = torch::stack({cx - hw, cy - hh, cx + hw, cy + hh}, /*dim=*/1);
    auto cls_offset = cand_cls.to(torch::kFloat32).unsqueeze(1) * 4096.0f;
    const std::vector<int64_t> keep = MatrixNmsSorted(boxes + cls_offset, impl_->config.iou_threshold);

    const auto n_kept = static_cast<int64_t>(keep.size());

    auto keep_idx = torch::from_blob(const_cast<int64_t*>(keep.data()), {n_kept}, torch::kLong)
                                    .to(impl_->device, /*non_blocking=*/false);
    auto kept_preds   = cand_preds.index_select(0, keep_idx);
    auto kept_boxes   = boxes.index_select(0, keep_idx).cpu();
    auto kept_scores  = sorted_scores.index_select(0, keep_idx).cpu();
    auto kept_cls_dev = cand_cls.index_select(0, keep_idx);
    auto kept_cls     = kept_cls_dev.cpu();

    auto b_acc = kept_boxes.accessor<float, 2>();
    auto s_acc = kept_scores.accessor<float, 1>();
    auto c_acc = kept_cls.accessor<int64_t, 1>();

    std::vector<int32_t> box_coords;
    box_coords.reserve(n_kept * 4);
    res.objects.reserve(n_kept);

    for (int64_t i = 0; i < n_kept; ++i) {
        const int x1 = std::clamp(static_cast<int>(std::floor((b_acc[i][0] - lb.pad_left) / lb.scale)), 0, orig_w);
        const int y1 = std::clamp(static_cast<int>(std::floor((b_acc[i][1] - lb.pad_top) / lb.scale)), 0, orig_h);
        const int x2 = std::clamp(static_cast<int>(std::ceil((b_acc[i][2] - lb.pad_left) / lb.scale)), 0, orig_w);
        const int y2 = std::clamp(static_cast<int>(std::ceil((b_acc[i][3] - lb.pad_top) / lb.scale)), 0, orig_h);
        box_coords.push_back(x1);
        box_coords.push_back(y1);
        box_coords.push_back(x2);
        box_coords.push_back(y2);

        const auto inst_id = static_cast<std::uint16_t>(i + 1);
        res.objects.push_back({inst_id, static_cast<int>(c_acc[i]), s_acc[i],
                               cv::Rect(x1, y1, std::max(0, x2 - x1), std::max(0, y2 - y1))});
    }

    // 4. 设备端掩膜解码、边界框裁剪与单张实例 ID 合并
    auto mask_coeffs = kept_preds.slice(1, 4 + num_classes, 4 + num_classes + 32);
    const int64_t mh = protos.size(1), mw = protos.size(2);
    auto masks = torch::sigmoid(torch::matmul(mask_coeffs, protos.view({32, mh * mw})).view({n_kept, mh, mw}));

    auto masks_sz = F::interpolate(
        masks.unsqueeze(0),
        F::InterpolateFuncOptions().size(std::vector<int64_t>{sz, sz})
                                   .mode(torch::kBilinear)
                                   .align_corners(false)).squeeze(0);
    auto masks_crop = masks_sz.slice(1, lb.pad_top, lb.pad_top + lb.new_h)
                              .slice(2, lb.pad_left, lb.pad_left + lb.new_w);
    auto masks_orig = F::interpolate(
        masks_crop.unsqueeze(0),
        F::InterpolateFuncOptions().size(std::vector<int64_t>{orig_h, orig_w})
                                   .mode(torch::kBilinear)
                                   .align_corners(false)).squeeze(0);

    auto box_t = torch::from_blob(box_coords.data(), {n_kept, 4}, torch::kInt32)
                                 .to(impl_->device, /*non_blocking=*/false);
    auto ys = torch::arange(orig_h, torch::TensorOptions().dtype(torch::kInt32).device(impl_->device))
                           .view({1, orig_h, 1});
    auto xs = torch::arange(orig_w, torch::TensorOptions().dtype(torch::kInt32).device(impl_->device))
                           .view({1, 1, orig_w});
    auto in_box = (xs >= box_t.select(1, 0).view({n_kept, 1, 1})) &
                  (xs <  box_t.select(1, 2).view({n_kept, 1, 1})) &
                  (ys >= box_t.select(1, 1).view({n_kept, 1, 1})) &
                  (ys <  box_t.select(1, 3).view({n_kept, 1, 1}));

    auto bin_masks = (masks_orig > 0.5f) & in_box;
    auto is_prior  = (kept_cls_dev == 0).view({n_kept, 1, 1});  // COCO 0 = person

    // 4.1 先验动态掩膜：原始未膨胀二值掩膜 D2H，供 DynamicHygiene 统一处理距离场与稀疏 BirthGate
    auto prior_raw = (bin_masks & is_prior).any(/*dim=*/0).to(torch::kUInt8);
    auto prior_cpu = prior_raw.cpu().contiguous();
    res.prior_dynamic_mask = cv::Mat(orig_h, orig_w, CV_8UC1);
    std::memcpy(res.prior_dynamic_mask.data, prior_cpu.data_ptr<std::uint8_t>(),
                static_cast<std::size_t>(orig_h) * orig_w);

    // 4.2 候选静态前景实例 ID 图（椅子/箱子等）：绝不膨胀，避免大 ID 吞并小 ID
    auto non_prior_bin = bin_masks & (~is_prior);
    auto weights = torch::arange(n_kept, 0, -1,
                                 torch::TensorOptions().dtype(torch::kInt32).device(impl_->device))
                       .view({n_kept, 1, 1});
    auto [max_w, max_idx] = (non_prior_bin.to(torch::kInt32) * weights).max(/*dim=*/0);
    auto inst_tensor = torch::where(max_w > 0, max_idx + 1, torch::zeros_like(max_idx)).to(torch::kInt16);

    auto inst_cpu = inst_tensor.cpu().contiguous();
    res.instance_mask = cv::Mat(orig_h, orig_w, CV_16UC1);
    std::memcpy(res.instance_mask.data, inst_cpu.data_ptr<std::int16_t>(),
                static_cast<std::size_t>(orig_h) * orig_w * sizeof(std::uint16_t));

    res.infer_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace ray_gate_slam