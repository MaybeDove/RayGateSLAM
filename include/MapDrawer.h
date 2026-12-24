#pragma once

#include <sophus/se3.hpp>

#include <memory>
#include <mutex>

namespace ray_gate_slam {

class Atlas;

struct ViewerConfig {
    float fps                  = 30.0f;
    float image_view_scale     = 1.0f;
    float keyframe_size        = 0.05f;
    float keyframe_line_width  = 1.0f;
    float graph_line_width     = 0.9f;
    float point_size           = 2.0f;
    float camera_size          = 0.08f;
    float camera_line_width    = 3.0f;
    float viewpoint_x          = 0.0f;
    float viewpoint_y          = -0.7f;
    float viewpoint_z          = -1.8f;
    float viewpoint_f          = 500.0f;
};

class MapDrawer {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    explicit MapDrawer(std::shared_ptr<Atlas> atlas, const ViewerConfig& config = ViewerConfig{});
    ~MapDrawer() = default;

    MapDrawer(const MapDrawer&) = delete;
    MapDrawer& operator=(const MapDrawer&) = delete;

    // 线程安全更新/读取当前相机位姿 T_wc（列主序 4x4 矩阵，直接兼容 OpenGL）
    void SetCurrentCameraPose(const Sophus::SE3f& T_cw);
    Eigen::Matrix4f GetCurrentCameraPoseMatrix() const;

    // OpenGL 渲染接口（仅在 Viewer 的 GL 上下文线程中调用）
    void DrawMapPoints() const;
    void DrawKeyFrames(bool draw_kf, bool draw_graph) const;
    void DrawCurrentCamera(const Eigen::Matrix4f& T_wc) const;

private:
    static void DrawFrustum(float w, float h, float z);

    std::shared_ptr<Atlas> atlas_;
    ViewerConfig config_;

    Sophus::SE3f camera_pose_wc_;
    mutable std::mutex pose_mutex_;
};

} // namespace ray_gate_slam