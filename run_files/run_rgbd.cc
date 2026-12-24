// run_files/run_rgbd.cc
#include "SlamSystem.h"
#include "SystemConfig.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct CliOptions {
    fs::path config_path;
    fs::path dataset_dir;
    fs::path assoc_path;
    fs::path output_dir;
    bool save_instances = false;
    std::optional<fs::path> instances_dir;  // 为空且 save_instances=true 时默认写到 output_dir
};

struct RgbdSample {
    double timestamp = 0.0;
    fs::path rgb_path;
    fs::path depth_path;
};

struct TimingSummary {
    double avg_ms    = 0.0;
    double median_ms = 0.0;
    double p95_ms    = 0.0;
    double p99_ms    = 0.0;
};

void PrintUsage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " <config.yaml> <dataset_dir> <associations.txt> [output_dir]"
              << " [--save-instances] [--instances-dir <dir>]\n";
}

CliOptions ParseCliArgs(int argc, char** argv) {
    CliOptions opts;
    std::vector<std::string> pos_args;
    pos_args.reserve(4);

    constexpr std::string_view kInstDirPrefix = "--instances-dir=";

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--save-instances") {
            opts.save_instances = true;
            continue;
        }
        if (arg == "--instances-dir") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("--instances-dir requires a directory argument");
            }
            opts.save_instances = true;
            opts.instances_dir  = fs::path(argv[++i]);
            continue;
        }
        if (arg.rfind(kInstDirPrefix, 0) == 0) {
            const std::string_view dir = arg.substr(kInstDirPrefix.size());
            if (dir.empty()) {
                throw std::invalid_argument("--instances-dir= requires a non-empty directory");
            }
            opts.save_instances = true;
            opts.instances_dir  = fs::path(dir);
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            throw std::invalid_argument("Unknown option: " + std::string(arg));
        }
        pos_args.emplace_back(arg);
    }

    if (pos_args.size() < 3 || pos_args.size() > 4) {
        throw std::invalid_argument("Expected 3 or 4 positional arguments");
    }

    opts.config_path = pos_args[0];
    opts.dataset_dir = pos_args[1];
    opts.assoc_path  = pos_args[2];
    opts.output_dir  = (pos_args.size() == 4) ? fs::path(pos_args[3]) : fs::current_path();
    return opts;
}

std::vector<RgbdSample> LoadTumAssociations(const fs::path& dataset_dir,
                                            const fs::path& assoc_file) {
    std::ifstream ifs(assoc_file);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open association file: " + assoc_file.string());
    }

    std::vector<RgbdSample> samples;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        double t_rgb = 0.0, t_depth = 0.0;
        std::string rel_rgb, rel_depth;
        if (iss >> t_rgb >> rel_rgb >> t_depth >> rel_depth) {
            samples.push_back({t_rgb, dataset_dir / rel_rgb, dataset_dir / rel_depth});
        }
    }
    return samples;
}

double PercentileSorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double idx = std::clamp(p, 0.0, 1.0) * static_cast<double>(sorted.size() - 1);
    const auto lo    = static_cast<std::size_t>(idx);
    const auto hi    = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

TimingSummary ComputeTimingSummary(std::vector<double> frame_times_ms) {
    TimingSummary summary;
    if (frame_times_ms.empty()) return summary;

    const double sum_ms = std::accumulate(frame_times_ms.begin(), frame_times_ms.end(), 0.0);
    summary.avg_ms = sum_ms / static_cast<double>(frame_times_ms.size());

    std::sort(frame_times_ms.begin(), frame_times_ms.end());
    summary.median_ms = PercentileSorted(frame_times_ms, 0.50);
    summary.p95_ms    = PercentileSorted(frame_times_ms, 0.95);
    summary.p99_ms    = PercentileSorted(frame_times_ms, 0.99);
    return summary;
}

void WriteRunMetaJson(const fs::path& out_path,
                      std::size_t total_frames,
                      std::size_t processed_frames,
                      const TimingSummary& timing,
                      const ray_gate_slam::SparseMapStats& map_stats) {
    std::ofstream ofs(out_path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Cannot open run_meta.json for writing: " + out_path.string());
    }

    ofs << std::fixed << std::setprecision(4)
        << "{\n"
        << "  \"total_frames\": " << total_frames << ",\n"
        << "  \"processed_frames\": " << processed_frames << ",\n"
        << "  \"timing_ms\": {\n"
        << "    \"avg\": " << timing.avg_ms << ",\n"
        << "    \"median\": " << timing.median_ms << ",\n"
        << "    \"p95\": " << timing.p95_ms << ",\n"
        << "    \"p99\": " << timing.p99_ms << "\n"
        << "  },\n"
        << "  \"sparse_map\": {\n"
        << "    \"num_maps\": " << map_stats.num_maps << ",\n"
        << "    \"num_keyframes\": " << map_stats.num_keyframes << ",\n"
        << "    \"num_mappoints\": " << map_stats.num_mappoints << ",\n"
        << "    \"mean_track_length\": " << map_stats.mean_track_length << "\n"
        << "  }\n"
        << "}\n";

    if (!ofs) {
        throw std::runtime_error("Failed writing run_meta.json: " + out_path.string());
    }
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts;
    try {
        opts = ParseCliArgs(argc, argv);
    } catch (const std::invalid_argument& e) {
        std::cerr << "Argument error: " << e.what() << '\n';
        PrintUsage(argv[0]);
        return 1;
    }

    try {
        fs::create_directories(opts.output_dir);

        const ray_gate_slam::SystemConfig config = ray_gate_slam::SystemConfig::LoadFromYaml(opts.config_path);
        const auto samples = LoadTumAssociations(opts.dataset_dir, opts.assoc_path);
        if (samples.empty()) {
            std::cerr << "No valid RGB-D pairs found in " << opts.assoc_path << '\n';
            return 1;
        }

        ray_gate_slam::SlamSystem slam(config);

        std::vector<double> frame_times_ms;
        frame_times_ms.reserve(samples.size());

        for (std::size_t i = 0; i < samples.size(); ++i) {
            const cv::Mat rgb   = cv::imread(samples[i].rgb_path.string(), cv::IMREAD_COLOR);
            const cv::Mat depth = cv::imread(samples[i].depth_path.string(), cv::IMREAD_UNCHANGED);
            if (rgb.empty() || depth.empty()) {
                std::cerr << "Warning: failed to read frame " << i
                          << " (" << samples[i].rgb_path << ")\n";
                continue;
            }

            const auto t0 = std::chrono::steady_clock::now();
            slam.TrackRGBD(rgb, depth, samples[i].timestamp);
            const auto t1 = std::chrono::steady_clock::now();
            frame_times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        slam.Shutdown();
        slam.SaveTrajectoryTUM(opts.output_dir / "CameraTrajectory.txt");
        slam.SaveKeyFrameTrajectoryTUM(opts.output_dir / "KeyFrameTrajectory.txt");

        if (opts.save_instances) {
            const fs::path inst_dir = opts.instances_dir.value_or(opts.output_dir);
            if (!slam.SaveInstanceMap(inst_dir)) {
                std::cerr << "Warning: failed to save instance map to " << inst_dir << '\n';
            }
        }

        const auto map_stats = slam.GetSparseMapStats();
        const TimingSummary timing = ComputeTimingSummary(frame_times_ms);
        WriteRunMetaJson(opts.output_dir / "run_meta.json",
                         samples.size(),
                         frame_times_ms.size(),
                         timing,
                         map_stats);

        std::cout << "Processed " << frame_times_ms.size() << " frames, avg "
                  << timing.avg_ms << " ms/frame.\n";
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}