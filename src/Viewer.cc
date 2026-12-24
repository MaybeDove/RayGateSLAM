#include "Viewer.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <pangolin/pangolin.h>

#include <algorithm>
#include <cmath>

namespace ray_gate_slam {

Viewer::Viewer(std::shared_ptr<FrameDrawer> frame_drawer,
               std::shared_ptr<MapDrawer> map_drawer,
               const ViewerConfig& config,
               ViewerCallbacks callbacks)
    : frame_drawer_(std::move(frame_drawer)),
      map_drawer_(std::move(map_drawer)),
      config_(config),
      callbacks_(std::move(callbacks)) {}

Viewer::~Viewer() {
    RequestFinish();
}

void Viewer::RequestStop() {
    stop_requested_.store(true, std::memory_order_release);
}

void Viewer::Release() {
    stop_requested_.store(false, std::memory_order_release);
    state_cv_.notify_all();
}

void Viewer::RequestFinish() {
    finish_requested_.store(true, std::memory_order_release);
    stop_requested_.store(false, std::memory_order_release);
    state_cv_.notify_all();
}

void Viewer::Run() {
    finished_.store(false, std::memory_order_release);
    stopped_.store(false, std::memory_order_release);

    pangolin::CreateWindowAndBind("ray_gate_slam: Map Viewer", 1024, 768);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    pangolin::CreatePanel("menu").SetBounds(0.0, 1.0, 0.0, pangolin::Attach::Pix(175));
    pangolin::Var<bool> menu_follow("menu.Follow Camera", true, true);
    pangolin::Var<bool> menu_show_points("menu.Show Points", true, true);
    pangolin::Var<bool> menu_show_kfs("menu.Show KeyFrames", true, true);
    pangolin::Var<bool> menu_show_graph("menu.Show Graph", true, true);
    pangolin::Var<bool> menu_loc_mode("menu.Localization Mode", false, true);
    pangolin::Var<bool> menu_reset("menu.Reset", false, false);
    pangolin::Var<bool> menu_stop("menu.Stop", false, false);

    pangolin::OpenGlRenderState s_cam(
        pangolin::ProjectionMatrix(1024, 768, config_.viewpoint_f, config_.viewpoint_f, 512, 384, 0.1, 1000),
        pangolin::ModelViewLookAt(config_.viewpoint_x, config_.viewpoint_y, config_.viewpoint_z,
                                  0, 0, 0, 0.0, -1.0, 0.0));

    // 栈上分配 Handler3D，彻底消除原版 new pangolin::Handler3D 内存泄漏
    pangolin::Handler3D handler(s_cam);
    pangolin::View& d_cam = pangolin::CreateDisplay()
                                .SetBounds(0.0, 1.0, pangolin::Attach::Pix(175), 1.0, -1024.0f / 768.0f)
                                .SetHandler(&handler);

    cv::namedWindow("ray_gate_slam: Current Frame");

    const int wait_ms = std::max(1, static_cast<int>(std::lround(1000.0f / std::max(1.0f, config_.fps))));
    bool last_loc_mode = false;

    while (!finish_requested_.load(std::memory_order_acquire) && !pangolin::ShouldQuit()) {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        const Eigen::Matrix4f T_wc = map_drawer_->GetCurrentCameraPoseMatrix();
        pangolin::OpenGlMatrix gl_Twc;
        for (int i = 0; i < 16; ++i) gl_Twc.m[i] = static_cast<double>(T_wc.data()[i]);

        if (menu_follow) {
            s_cam.Follow(gl_Twc);
        }

        if (menu_loc_mode != last_loc_mode) {
            last_loc_mode = menu_loc_mode;
            if (callbacks_.on_localization_mode) callbacks_.on_localization_mode(last_loc_mode);
        }

        if (menu_reset) {
            menu_reset = false;
            menu_loc_mode = false;
            last_loc_mode = false;
            if (callbacks_.on_reset) callbacks_.on_reset();
        }

        if (menu_stop) {
            menu_stop = false;
            if (callbacks_.on_shutdown) callbacks_.on_shutdown();
            break;
        }

        d_cam.Activate(s_cam);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        map_drawer_->DrawCurrentCamera(T_wc);
        if (menu_show_kfs || menu_show_graph) {
            map_drawer_->DrawKeyFrames(menu_show_kfs, menu_show_graph);
        }
        if (menu_show_points) {
            map_drawer_->DrawMapPoints();
        }
        pangolin::FinishFrame();

        // 2D 跟踪画面绘制
        cv::Mat frame_img = frame_drawer_->DrawFrame(config_.image_view_scale);
        if (!frame_img.empty()) {
            cv::imshow("ray_gate_slam: Current Frame", frame_img);
        }
        cv::waitKey(wait_ms);

        // 事件驱动暂停等待（零 usleep）
        if (stop_requested_.load(std::memory_order_acquire) &&
            !finish_requested_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lock(state_mutex_);
            stopped_.store(true, std::memory_order_release);
            state_cv_.wait(lock, [this]() {
                return !stop_requested_.load(std::memory_order_acquire) ||
                       finish_requested_.load(std::memory_order_acquire);
            });
            stopped_.store(false, std::memory_order_release);
        }
    }

    cv::destroyWindow("ray_gate_slam: Current Frame");
    finished_.store(true, std::memory_order_release);
}

} // namespace ray_gate_slam