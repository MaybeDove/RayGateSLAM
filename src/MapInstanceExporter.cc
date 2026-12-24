// src/MapInstanceExporter.cc
#include "MapInstanceExporter.h"

#include "InstanceAssociator.h"
#include "Map.h"
#include "MapPoint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

namespace ray_gate_slam {
namespace {

constexpr std::array<const char*, 80> kCoco80Names = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
};

std::string EscapeJson(const char* s) {
    if (!s) return {};
    std::string out;
    for (const char* p = s; *p != '\0'; ++p) {
        switch (*p) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(*p); break;
        }
    }
    return out;
}

double QuantileSorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double clamped = std::clamp(q, 0.0, 1.0);
    const double idx_f = clamped * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(idx_f));
    const auto hi = static_cast<std::size_t>(std::ceil(idx_f));
    if (lo == hi) return sorted[lo];
    const double t = idx_f - static_cast<double>(lo);
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

bool WriteFileAtomic(const std::filesystem::path& path, const std::string& content) {
    const std::filesystem::path tmp = path.string() + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.close();
    if (!ofs) return false;
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

struct InstanceAccumulator {
    std::map<int, double> class_weight_sum;
    double conf_sum = 0.0;
    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<double> zs;
    std::uint64_t first_kf = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t last_kf  = 0;
};

} // namespace

const char* MapInstanceExporter::CocoClassName(int class_id) noexcept {
    if (class_id >= 0 && static_cast<std::size_t>(class_id) < kCoco80Names.size()) {
        return kCoco80Names[static_cast<std::size_t>(class_id)];
    }
    return "unknown";
}

InstanceExportStats MapInstanceExporter::ExportRecords(
    std::vector<MapPointExportRecord> records,
    const std::filesystem::path& out_dir,
    const std::unordered_map<std::uint64_t, int>& inst_obs_frames,
    const InstanceExportConfig& cfg) {
    InstanceExportStats stats;
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) return stats;

    // 过滤非法坐标并按 mp_id 升序排列，保证确定性输出
    records.erase(
        std::remove_if(records.begin(), records.end(),
                       [](const MapPointExportRecord& r) { return !r.pos_w.allFinite(); }),
        records.end());
    std::sort(records.begin(), records.end(),
              [](const MapPointExportRecord& a, const MapPointExportRecord& b) {
                  return a.mp_id < b.mp_id;
              });

    std::ostringstream csv;
    csv << std::fixed << std::setprecision(6);
    csv << "mp_id,x,y,z,inst_id,class_id,class_conf,obs_count\n";

    std::map<std::uint64_t, InstanceAccumulator> inst_map;
    for (const auto& r : records) {
        const float safe_conf = std::isfinite(r.class_conf) ? std::clamp(r.class_conf, 0.0f, 1.0f) : 0.0f;
        csv << r.mp_id << ','
            << r.pos_w.x() << ',' << r.pos_w.y() << ',' << r.pos_w.z() << ','
            << r.inst_id << ',' << r.class_id << ',' << safe_conf << ','
            << r.obs_count << '\n';

        if (r.inst_id == 0) continue;

        auto& acc = inst_map[r.inst_id];
        if (r.class_id >= 0) {
            acc.class_weight_sum[r.class_id] += static_cast<double>(std::max(safe_conf, 1e-3f));
        }
        acc.conf_sum += static_cast<double>(safe_conf);
        acc.xs.push_back(r.pos_w.x());
        acc.ys.push_back(r.pos_w.y());
        acc.zs.push_back(r.pos_w.z());
        if (r.first_kf_id > 0) acc.first_kf = std::min(acc.first_kf, r.first_kf_id);
        acc.last_kf = std::max(acc.last_kf, r.last_kf_id);
    }

    std::ostringstream inst_arr;
    inst_arr << std::fixed << std::setprecision(6);
    std::size_t exported_insts = 0;
    std::size_t inst_pt_total = 0;
    bool first_item = true;

    for (auto& [inst_id, acc] : inst_map) {
        const std::size_t n = acc.xs.size();
        if (static_cast<int>(n) < std::max(1, cfg.min_instance_points)) continue;

        // 确定性多数表决主导类别（std::map 按 cls_id 升序，严格大于才替换）
        int best_cls = -1;
        double best_w = -1.0;
        for (const auto& [cid, w] : acc.class_weight_sum) {
            if (w > best_w) {
                best_w = w;
                best_cls = cid;
            }
        }

        double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            sum_x += acc.xs[i];
            sum_y += acc.ys[i];
            sum_z += acc.zs[i];
        }
        const double inv_n = 1.0 / static_cast<double>(n);

        std::sort(acc.xs.begin(), acc.xs.end());
        std::sort(acc.ys.begin(), acc.ys.end());
        std::sort(acc.zs.begin(), acc.zs.end());

        const double trim = (n >= 10) ? std::clamp(cfg.bbox_quantile_trim, 0.0, 0.25) : 0.0;
        const double xmin = QuantileSorted(acc.xs, trim);
        const double xmax = QuantileSorted(acc.xs, 1.0 - trim);
        const double ymin = QuantileSorted(acc.ys, trim);
        const double ymax = QuantileSorted(acc.ys, 1.0 - trim);
        const double zmin = QuantileSorted(acc.zs, trim);
        const double zmax = QuantileSorted(acc.zs, 1.0 - trim);

        const std::uint64_t fkf =
            (acc.first_kf == std::numeric_limits<std::uint64_t>::max()) ? 0 : acc.first_kf;
        int obs_frames = 0;
        if (auto it_obs = inst_obs_frames.find(inst_id); it_obs != inst_obs_frames.end()) {
            obs_frames = it_obs->second;
        }

        if (!first_item) inst_arr << ",\n";
        first_item = false;
        inst_arr << "    {\n"
                 << "      \"inst_id\": " << inst_id << ",\n"
                 << "      \"class_id\": " << best_cls << ",\n"
                 << "      \"class_name\": \"" << EscapeJson(CocoClassName(best_cls)) << "\",\n"
                 << "      \"mean_class_conf\": " << (acc.conf_sum * inv_n) << ",\n"
                 << "      \"num_pts\": " << n << ",\n"
                 << "      \"obs_frames\": " << obs_frames << ",\n"
                 << "      \"centroid\": [" << sum_x * inv_n << ", " << sum_y * inv_n << ", " << sum_z * inv_n << "],\n"
                 << "      \"bbox_min\": [" << xmin << ", " << ymin << ", " << zmin << "],\n"
                 << "      \"bbox_max\": [" << xmax << ", " << ymax << ", " << zmax << "],\n"
                 << "      \"extent\": [" << (xmax - xmin) << ", " << (ymax - ymin) << ", " << (zmax - zmin) << "],\n"
                 << "      \"first_kf_id\": " << fkf << ",\n"
                 << "      \"last_kf_id\": " << acc.last_kf << "\n"
                 << "    }";
        ++exported_insts;
        inst_pt_total += n;
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n"
       << "  \"schema_version\": 1,\n"
       << "  \"num_total_points\": " << records.size() << ",\n"
       << "  \"num_instance_points\": " << inst_pt_total << ",\n"
       << "  \"bbox_quantile_trim\": " << cfg.bbox_quantile_trim << ",\n"
       << "  \"instances\": [\n"
       << inst_arr.str() << (exported_insts > 0 ? "\n" : "")
       << "  ]\n"
       << "}\n";

    const bool ok_csv  = WriteFileAtomic(out_dir / "map_points_instances.csv", csv.str());
    const bool ok_json = WriteFileAtomic(out_dir / "instances_summary.json", js.str());

    stats.ok                 = ok_csv && ok_json;
    stats.total_points       = records.size();
    stats.instance_points    = inst_pt_total;
    stats.exported_instances = exported_insts;
    return stats;
}

InstanceExportStats MapInstanceExporter::ExportMap(
    const Map& active_map,
    const InstanceAssociator* associator,
    const std::filesystem::path& out_dir,
    const InstanceExportConfig& cfg) {
    // 1. 若有 InstanceAssociator，单次收集各全局 3D 实例的观测帧数
    std::unordered_map<std::uint64_t, int> inst_obs_frames;
    if (associator) {
        const auto objs = associator->GetActiveObjects(/*min_points=*/1);
        inst_obs_frames.reserve(objs.size());
        for (const auto& obj : objs) {
            inst_obs_frames[obj.id] = obj.obs_frames;
        }
    }

    // 2. 遍历地图全部有效点，从 MapPoint 读取几何、语义与观测跨度
    const auto all_mps = active_map.GetAllMapPoints();
    std::vector<MapPointExportRecord> records;
    records.reserve(all_mps.size());

    for (const auto& mp : all_mps) {
        if (!mp || mp->IsBad()) continue;

        MapPointExportRecord rec;
        rec.mp_id = mp->Id();
        rec.pos_w = mp->GetWorldPos().cast<double>();

        const MapPointSemanticState sem = mp->GetSemanticState();
        rec.inst_id    = sem.instance_id;
        rec.class_id   = sem.semantic_class;
        rec.class_conf = sem.class_confidence;

        // observations_ 是按 kf_id 升序的 std::map，一次加锁拿齐观测数与首尾关键帧
        const auto obs = mp->GetObservations();
        rec.obs_count = obs.size();
        if (!obs.empty()) {
            rec.first_kf_id = obs.begin()->first;
            rec.last_kf_id  = obs.rbegin()->first;
        } else {
            rec.first_kf_id = mp->FirstKeyFrameId();
            rec.last_kf_id  = rec.first_kf_id;
        }

        records.push_back(std::move(rec));
    }

    return ExportRecords(std::move(records), out_dir, inst_obs_frames, cfg);
}

} // namespace ray_gate_slam