// include/TorchDescriptorAdapter.h
#pragma once

#include "MapPoint.h"

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace ray_gate_slam {

inline torch::Tensor DescriptorsToTensor(const std::vector<OrbDescriptor>& descriptors,
                                         torch::Device device = torch::kCPU) {
    torch::NoGradGuard no_grad;
    const auto n = static_cast<int64_t>(descriptors.size());
    if (n == 0) {
        return torch::empty({0, 32}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    }
    auto cpu_view = torch::from_blob(
        const_cast<std::uint8_t*>(descriptors.data()->data()),
        {n, 32},
        torch::TensorOptions().dtype(torch::kUInt8));
    return device.is_cpu() ? cpu_view.clone() : cpu_view.to(device, /*non_blocking=*/true);
}

} // namespace ray_gate_slam