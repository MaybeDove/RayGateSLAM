#include "SlamSystem.h"

#include "Atlas.h"
#include "LocalMapping.h"
#include "LoopClosing.h"
#include "PlaceRecognizer.h"
#include "SemanticFrontend.h"
#include "Tracking.h"
#include "MapMerger.h"
#include "MapInstanceExporter.h"

#include <atomic>
#include <mutex>
#include <thread>
#include <iostream>
#include <opencv2/core.hpp>

namespace ray_gate_slam {

struct SlamSystem::Impl {
    SystemConfig config;

    std::shared_ptr<Atlas> atlas;
    std::shared_ptr<PlaceRecognizer> place_recognizer;
    std::shared_ptr<LocalMapping> local_mapper;
    std::shared_ptr<LoopClosing> loop_closer;

    std::unique_ptr<SemanticFrontend> semantic_frontend;  // LibTorch GPU/CPU 语义前端
    std::unique_ptr<Tracking> tracker;

    std::unique_ptr<InstanceAssociator> instance_associator;

    std::unique_ptr<MapMerger> map_merger;
    std::thread map_merger_thread;

    std::thread local_mapping_thread;
    std::thread loop_closing_thread;

    std::mutex state_mutex;
    std::atomic<bool> is_shutdown{false};
    bool pending_loc_only   = false;
    bool pending_loc_change = false;
    bool pending_reset      = false;

    explicit Impl(const SystemConfig& cfg) : config(cfg) {
        config.Validate();

        atlas            = std::make_shared<Atlas>();
        place_recognizer = std::make_shared<PlaceRecognizer>();
        local_mapper     = std::make_shared<LocalMapping>(config);
        loop_closer      = std::make_shared<LoopClosing>(local_mapper, place_recognizer, config);

        if (config.semantic.enabled && !config.semantic.model_path.empty()) {
            semantic_frontend = std::make_unique<SemanticFrontend>(config.semantic);
        }

        tracker = std::make_unique<Tracking>(atlas, local_mapper, config);

        map_merger = std::make_unique<MapMerger>(atlas, place_recognizer, local_mapper.get(),
                                                 config.mapping.synchronous_local_mapping,
                                                 [this](const MergeEvent& ev) {
                                                     if (tracker) tracker->EnqueueMapMerge(ev);
                                                 });

        instance_associator = std::make_unique<InstanceAssociator>();

        local_mapper->SetMapMerger(map_merger.get());
        local_mapper->SetLoopCloser(loop_closer.get());
        local_mapper->SetInstanceAssociator(instance_associator.get());

        if (!config.mapping.synchronous_local_mapping) {
            local_mapping_thread = std::thread(&LocalMapping::Run, local_mapper.get());
            map_merger_thread    = std::thread(&MapMerger::Run, map_merger.get());
            loop_closing_thread = std::thread(&LoopClosing::Run, loop_closer.get());
        }
    }

    void Shutdown() {
        if (is_shutdown.exchange(true, std::memory_order_acq_rel)) return;

        if (loop_closer) loop_closer->RequestFinish();
        if (local_mapper) local_mapper->RequestFinish();
        if (map_merger)   map_merger->RequestFinish();

        if (loop_closing_thread.joinable()) loop_closing_thread.join();
        if (local_mapping_thread.joinable()) local_mapping_thread.join();
        if (map_merger_thread.joinable())    map_merger_thread.join();
    }

    ~Impl() { Shutdown(); }
};

SlamSystem::SlamSystem(const SystemConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

SlamSystem::~SlamSystem() = default;
SlamSystem::SlamSystem(SlamSystem&&) noexcept = default;
SlamSystem& SlamSystem::operator=(SlamSystem&&) noexcept = default;

Sophus::SE3f SlamSystem::TrackRGBD(const cv::Mat& rgb, const cv::Mat& depth, double timestamp) {
    if (impl_->is_shutdown.load(std::memory_order_acquire)) return Sophus::SE3f();

    // 1. 处理挂起的模式切换 / 重置请求
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        if (impl_->pending_loc_change) {
            if (impl_->pending_loc_only) {
                impl_->local_mapper->RequestStop();
                while (!impl_->local_mapper->IsStopped() && !impl_->local_mapper->IsFinished()) {
                    std::this_thread::yield();
                }
                impl_->tracker->InformOnlyTracking(true);
            } else {
                impl_->tracker->InformOnlyTracking(false);
                impl_->local_mapper->Release();
            }
            impl_->pending_loc_change = false;
        }
        if (impl_->pending_reset) {
            impl_->tracker->Reset();
            impl_->loop_closer->Reset();
            if (impl_->instance_associator) impl_->instance_associator->Reset();
            impl_->pending_reset = false;
        }
    }

    // 2. 在线 LibTorch 语义推理（单次前向产出先验动态掩膜 + 候选静态实例 ID 图）
    cv::Mat prior_dynamic_mask;
    cv::Mat instance_mask;
    std::vector<SemanticInstance> semantic_objects;
    if (impl_->semantic_frontend) {
        SemanticResult sem = impl_->semantic_frontend->Infer(rgb, impl_->config.camera.is_rgb);
        prior_dynamic_mask = std::move(sem.prior_dynamic_mask);
        instance_mask      = std::move(sem.instance_mask);
        semantic_objects   = std::move(sem.objects);
    }

    return impl_->tracker->GrabImageRGBD(rgb, depth, prior_dynamic_mask, timestamp, instance_mask, semantic_objects);
}

void SlamSystem::SetLocalizationOnly(bool enabled) {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    impl_->pending_loc_only   = enabled;
    impl_->pending_loc_change = true;
}

void SlamSystem::Reset() {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    impl_->pending_reset = true;
}

void SlamSystem::Shutdown() { impl_->Shutdown(); }

void SlamSystem::SaveTrajectoryTUM(const std::filesystem::path& path) const {
    impl_->tracker->SaveTrajectoryTUM(path);
}

void SlamSystem::SaveKeyFrameTrajectoryTUM(const std::filesystem::path& path) const {
    impl_->atlas->SaveKeyFrameTrajectoryTUM(path);
}

SparseMapStats SlamSystem::GetSparseMapStats() const {
    SparseMapStats st;
    if (!impl_ || !impl_->atlas) return st;

    const auto maps = impl_->atlas->GetAllMaps();
    st.num_maps = maps.size();

    std::size_t total_obs = 0;
    for (const auto& m : maps) {
        if (!m) continue;
        const auto kfs = m->GetAllKeyFrames();
        const auto mps = m->GetAllMapPoints();
        for (const auto& kf : kfs) {
            if (kf && !kf->IsBad()) ++st.num_keyframes;
        }
        for (const auto& mp : mps) {
            if (mp && !mp->IsBad()) {
                ++st.num_mappoints;
                total_obs += static_cast<std::size_t>(mp->NumObservations());
            }
        }
    }
    if (st.num_mappoints > 0) {
        st.mean_track_length = static_cast<double>(total_obs) /
                               static_cast<double>(st.num_mappoints);
    }
    return st;
}

std::vector<Object3D> SlamSystem::GetActiveObjects(int min_points) const {
    if (!impl_ || !impl_->instance_associator) return {};
    return impl_->instance_associator->GetActiveObjects(min_points);
}

bool SlamSystem::SaveInstanceMap(const std::filesystem::path& out_dir) const {
    if (!impl_ || !impl_->atlas || out_dir.empty()) return false;

    const auto maps = impl_->atlas->GetAllMaps();
    std::shared_ptr<Map> primary_map;
    std::size_t best_kfs = 0;
    std::size_t best_mps = 0;

    for (const auto& m : maps) {
        if (!m) continue;
        std::size_t valid_kfs = 0;
        for (const auto& kf : m->GetAllKeyFrames()) {
            if (kf && !kf->IsBad()) ++valid_kfs;
        }
        std::size_t valid_mps = 0;
        for (const auto& mp : m->GetAllMapPoints()) {
            if (mp && !mp->IsBad()) ++valid_mps;
        }
        if (!primary_map || valid_kfs > best_kfs ||
            (valid_kfs == best_kfs && valid_mps > best_mps)) {
            primary_map = m;
            best_kfs    = valid_kfs;
            best_mps    = valid_mps;
        }
    }

    if (!primary_map) return false;

    const InstanceExportStats stats = MapInstanceExporter::ExportMap(
        *primary_map, impl_->instance_associator.get(), out_dir);
    if (stats.ok) {
        std::cout << "[SlamSystem] Saved instance map to " << out_dir
                  << " (points=" << stats.total_points
                  << ", instance_pts=" << stats.instance_points
                  << ", instances=" << stats.exported_instances << ")\n";
    }
    return stats.ok;
}

} // namespace ray_gate_slam