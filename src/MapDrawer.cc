#include "MapDrawer.h"

#include "Atlas.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"

#include <pangolin/pangolin.h>
#include <torch/torch.h>

#include <array>
#include <vector>

namespace ray_gate_slam {
namespace {

constexpr std::array<std::array<float, 3>, 6> kMapColors = {{
    {0.0f, 0.0f, 1.0f},
    {0.8f, 0.4f, 1.0f},
    {1.0f, 0.2f, 0.4f},
    {0.6f, 0.0f, 1.0f},
    {1.0f, 1.0f, 0.0f},
    {0.0f, 1.0f, 1.0f}
}};

// 使用 OpenGL 顶点数组一次性批量提交连续 [N, 3] float32 点云，替代逐点 glVertex3f
void DrawPointCloudBuffer(const float* xyz_ptr, GLsizei count, float point_size,
                          float r, float g, float b) {
    if (!xyz_ptr || count <= 0) return;
    glPointSize(point_size);
    glColor3f(r, g, b);
    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(3, GL_FLOAT, 0, xyz_ptr);
    glDrawArrays(GL_POINTS, 0, count);
    glDisableClientState(GL_VERTEX_ARRAY);
}

} // namespace

MapDrawer::MapDrawer(std::shared_ptr<Atlas> atlas, const ViewerConfig& config)
    : atlas_(std::move(atlas)), config_(config) {}

void MapDrawer::SetCurrentCameraPose(const Sophus::SE3f& T_cw) {
    std::lock_guard<std::mutex> lock(pose_mutex_);
    camera_pose_wc_ = T_cw.inverse();
}

Eigen::Matrix4f MapDrawer::GetCurrentCameraPoseMatrix() const {
    std::lock_guard<std::mutex> lock(pose_mutex_);
    return camera_pose_wc_.matrix();
}

void MapDrawer::DrawFrustum(float w, float h, float z) {
    glBegin(GL_LINES);
    glVertex3f(0, 0, 0);   glVertex3f(w, h, z);
    glVertex3f(0, 0, 0);   glVertex3f(w, -h, z);
    glVertex3f(0, 0, 0);   glVertex3f(-w, -h, z);
    glVertex3f(0, 0, 0);   glVertex3f(-w, h, z);
    glVertex3f(w, h, z);   glVertex3f(w, -h, z);
    glVertex3f(-w, h, z);  glVertex3f(-w, -h, z);
    glVertex3f(-w, h, z);  glVertex3f(w, h, z);
    glVertex3f(-w, -h, z); glVertex3f(w, -h, z);
    glEnd();
}

void MapDrawer::DrawMapPoints() const {
    if (!atlas_) return;
    auto active_map = atlas_->ActiveMap();
    if (!active_map) return;

    // 1. 全部地图点（黑色）：直接复用 LibTorch ExportPointCloudTensor 的连续 [N, 3] 内存批量提交
    torch::NoGradGuard no_grad;
    torch::Tensor all_pts = active_map->ExportPointCloudTensor(torch::kCPU).contiguous();
    if (all_pts.size(0) > 0) {
        DrawPointCloudBuffer(all_pts.data_ptr<float>(),
                             static_cast<GLsizei>(all_pts.size(0)),
                             config_.point_size, 0.0f, 0.0f, 0.0f);
    }

    // 2. 局部参考地图点（红色）：收集为连续 float 缓冲一次性提交
    const auto ref_mps = active_map->GetReferenceMapPoints();
    if (ref_mps.empty()) return;

    std::vector<float> ref_buf;
    ref_buf.reserve(ref_mps.size() * 3);
    for (const auto& mp : ref_mps) {
        if (!mp || mp->IsBad()) continue;
        const Eigen::Vector3f p = mp->GetWorldPos();
        ref_buf.push_back(p.x());
        ref_buf.push_back(p.y());
        ref_buf.push_back(p.z());
    }
    DrawPointCloudBuffer(ref_buf.data(), static_cast<GLsizei>(ref_buf.size() / 3),
                         config_.point_size, 1.0f, 0.0f, 0.0f);
}

void MapDrawer::DrawKeyFrames(bool draw_kf, bool draw_graph) const {
    if (!atlas_) return;
    auto active_map = atlas_->ActiveMap();
    if (!active_map) return;

    const float w = config_.keyframe_size;
    const float h = w * 0.75f;
    const float z = w * 0.6f;

    const auto kfs = active_map->GetAllKeyFrames();

    if (draw_kf) {
        for (const auto& kf : kfs) {
            if (!kf || kf->IsBad()) continue;
            const Eigen::Matrix4f T_wc = kf->GetPoseInverse().matrix();

            glPushMatrix();
            glMultMatrixf(T_wc.data());
            if (!kf->GetParent()) {
                glLineWidth(config_.keyframe_line_width * 3.0f);
                glColor3f(1.0f, 0.0f, 0.0f);
            } else {
                glLineWidth(config_.keyframe_line_width);
                glColor3f(0.0f, 0.0f, 1.0f);
            }
            DrawFrustum(w, h, z);
            glPopMatrix();
        }

        // 绘制其他历史子地图关键帧（修复原版 mfFrameColors 越界 Bug，安全取模）
        for (const auto& m : atlas_->GetAllMaps()) {
            if (!m || m->Id() == active_map->Id()) continue;
            const auto& col = kMapColors[m->Id() % kMapColors.size()];
            for (const auto& kf : m->GetAllKeyFrames()) {
                if (!kf || kf->IsBad()) continue;
                const Eigen::Matrix4f T_wc = kf->GetPoseInverse().matrix();
                glPushMatrix();
                glMultMatrixf(T_wc.data());
                glLineWidth(config_.keyframe_line_width);
                glColor3f(col[0], col[1], col[2]);
                DrawFrustum(w, h, z);
                glPopMatrix();
            }
        }
    }

    if (draw_graph) {
        glLineWidth(config_.graph_line_width);
        glColor4f(0.0f, 1.0f, 0.0f, 0.6f);
        glBegin(GL_LINES);
        for (const auto& kf : kfs) {
            if (!kf || kf->IsBad()) continue;
            const Eigen::Vector3f ow = kf->GetCameraCenter();

            // 共视图强边（weight >= 100）
            for (const auto& cov : kf->GetCovisiblesByWeight(100)) {
                if (!cov || cov->IsBad() || cov->Id() < kf->Id()) continue;
                const Eigen::Vector3f ow2 = cov->GetCameraCenter();
                glVertex3f(ow.x(), ow.y(), ow.z());
                glVertex3f(ow2.x(), ow2.y(), ow2.z());
            }

            // 生成树父边
            if (auto parent = kf->GetParent(); parent && !parent->IsBad()) {
                const Eigen::Vector3f owp = parent->GetCameraCenter();
                glVertex3f(ow.x(), ow.y(), ow.z());
                glVertex3f(owp.x(), owp.y(), owp.z());
            }
        }
        glEnd();
    }
}

void MapDrawer::DrawCurrentCamera(const Eigen::Matrix4f& T_wc) const {
    const float w = config_.camera_size;
    const float h = w * 0.75f;
    const float z = w * 0.6f;

    glPushMatrix();
    glMultMatrixf(T_wc.data());
    glLineWidth(config_.camera_line_width);
    glColor3f(0.0f, 1.0f, 0.0f);
    DrawFrustum(w, h, z);
    glPopMatrix();
}

} // namespace ray_gate_slam