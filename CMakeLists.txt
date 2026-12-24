cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "CUDA compiler")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86;89" CACHE STRING "CUDA architectures")
endif()

project(ray_gate_slam LANGUAGES CXX)

# 1. 全局基础选项
option(RAY_GATE_SLAM_WITH_VIEWER "Build with Pangolin 3D viewer" OFF)
option(RAY_GATE_SLAM_BUILD_EXAMPLES "Build run_files executables" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 2. 核心外部依赖
find_package(Threads REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs features2d highgui calib3d)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libtorch/share/cmake/Torch")
    list(PREPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libtorch")
endif()

find_package(Torch REQUIRED)

if(RAY_GATE_SLAM_WITH_VIEWER)
    find_package(Pangolin REQUIRED)
endif()

# 3. 内部 Thirdparty（仅 g2o 与 Sophus）
add_subdirectory(thirdparty/g2o)

# 4. 核心库目标：ray_gate_slam
set(RAY_GATE_SLAM_SOURCES
    src/SystemConfig.cc
    src/SlamSystem.cc
    src/Map.cc
    src/MapPoint.cc
    src/KeyFrame.cc
    src/LocalMapping.cc
    src/Atlas.cc
    src/Frame.cc
    src/SemanticFrontend.cc
    src/PoseSolver.cc
    src/RobustPoseOptimizer.cc
    src/Optimizer.cc
    src/Tracking.cc
    src/ORBextractor.cc
    src/ORBmatcher.cc
    src/PlaceRecognizer.cc
    src/LoopClosing.cc
    src/MergeRegistration.cc
    src/MapMerger.cc
    src/InstanceAssociator.cc
    src/DynamicHygiene.cc
    src/MapInstanceExporter.cc
)

if(RAY_GATE_SLAM_WITH_VIEWER)
    list(APPEND RAY_GATE_SLAM_SOURCES
        src/FrameDrawer.cc
        src/MapDrawer.cc
        src/Viewer.cc
    )
endif()

add_library(ray_gate_slam SHARED ${RAY_GATE_SLAM_SOURCES})
add_library(ray_gate_slam::ray_gate_slam ALIAS ray_gate_slam)

target_compile_features(ray_gate_slam PUBLIC cxx_std_17)
target_compile_options(ray_gate_slam PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wno-unused-parameter -O3 -march=native>
)

target_include_directories(ray_gate_slam
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/Sophus>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/g2o
)

target_link_libraries(ray_gate_slam
    PUBLIC
        Eigen3::Eigen
        opencv_core
        opencv_imgproc
        opencv_features2d
        opencv_calib3d
        ${TORCH_LIBRARIES}
        Threads::Threads
    PRIVATE
        g2o
        opencv_imgcodecs
)

if(RAY_GATE_SLAM_WITH_VIEWER)
    target_compile_definitions(ray_gate_slam PUBLIC RAY_GATE_SLAM_WITH_VIEWER=1)
    target_link_libraries(ray_gate_slam PRIVATE ${Pangolin_LIBRARIES} opencv_highgui)
    target_include_directories(ray_gate_slam PRIVATE ${Pangolin_INCLUDE_DIRS})
endif()

# 5. 可执行入口：run_files/run_rgbd.cc
if(RAY_GATE_SLAM_BUILD_EXAMPLES)
    add_executable(run_rgbd run_files/run_rgbd.cc)
    target_link_libraries(run_rgbd PRIVATE ray_gate_slam::ray_gate_slam opencv_imgcodecs)
endif()