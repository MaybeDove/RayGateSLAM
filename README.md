# RayGate-SLAM: Real-Time Dynamic RGB-D SLAM via Ray-Aligned Robust Estimation and Multi-Stage Map Hygiene

<p align="center">
  <b>Rongsheng Chen</b> &nbsp;&middot;&nbsp; <b>Ming Guo</b><br>
  <i>School of Geomatics and Urban Spatial Informatics, Beijing University of Civil Engineering and Architecture</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus" alt="C++17">
  <img src="https://img.shields.io/badge/LibTorch-2.8.0%20(cu128)-EE4C2C?logo=pytorch" alt="LibTorch 2.8.0">
  <img src="https://img.shields.io/badge/Speed-~30%20FPS%20Online-009E73" alt="30 FPS">
  <img src="https://img.shields.io/badge/Dynamic%20Prior%20Leakage-0.00%25-0072B2" alt="0% Leak">
</p>

**RayGate-SLAM** is a real-time (**29.6 FPS** across all 38 unselected TUM/Bonn sequences; **30.6 FPS** on Bonn) dynamic RGB-D SLAM framework built on a multi-map C++17 / LibTorch architecture with **zero offline preprocessing** and **no BoW vocabulary (`ORBvoc.txt`) dependency**. It unifies physically grounded ray-aligned robust estimation, strictly ordered multi-stage map hygiene (`BH → FS-C3 → FS-CL`), persistent rotation-scaled loop closing (`DCS-RS`), and quantile-denoised static 3-D instance mapping (`Q-SIM`).

---

## Live Demos

### 1. Mask-Only SLAM vs. RayGate-SLAM (`bonn_crowd2`, 100% Real Online Telemetry)
> Left: real RGB stream overlaid with online C++ hygiene gates (prior dynamic mask + 18-px BH margin + non-prior 2.5-D FS-CL conflict mask + verified static keypoints). Middle vs. Right: live top-down BEV trajectories and static 3-D object footprints in the exact same metric viewport (**13.1 cm** vs. **2.5 cm** ATE).

<p align="center">
  <img src="assets/demo_3panel_crowd2.gif" alt="Mask-Only vs RayGate-SLAM 3-panel live comparison on bonn_crowd2" width="100%">
</p>

### 2. Static 3-D Colored Point Cloud & Q-SIM Instance Reconstruction (`bonn_crowd2`, 360° Turntable)
> Dynamic-free static 3-D room reconstruction with Q-SIM quantile-denoised object bounding boxes (**0.00%** dynamic-prior leakage).

<p align="center">
  <img src="assets/demo_3d_orbit_crowd2.gif" alt="360-degree 3-D static colored point cloud and Q-SIM instances" width="84%">
</p>

*(High-bitrate MP4 recordings are also available under `assets/`: `demo_3panel_crowd2.mp4`, `demo_3d_orbit_crowd2.mp4`, and `demo_crowd2.mp4`.)*

---

## Core Architecture & Features

- **Ray-Aligned Robust Front-End (`Ray-Ω` + `GNC` + `KSG`)**: Closed-form rank-1 anisotropic information matrix $\mathbf{\Omega}_j$ decoupling linear lateral projection noise ($\sigma_\perp \propto z$) from quadratic radial depth uncertainty ($\sigma_\parallel \propto z^2$) with zero matrix inversion, embedded inside quantile-annealed Welsch-GNC, damped AnisoGN, jump-gated HybridRefine, and kinematic sanity gating (`KSG`).
- **Coupled Multi-Stage Map Hygiene (`BH → FS-C3 → FS-CL`)**:
  - **BH (Asymmetric Boundary Hygiene)**: Pyramid-scale-aware Euclidean distance-field safety margins ($m_i$) with descending backfill under occlusion, paired with dilated halo-aware `BirthGate` to block flying pixels at landmark creation.
  - **FS (Clustered Free-Space Visibility Gate)**: Conservative $3\times 3$ depth upper-bound sampling (`FS-C3`) feeding 2.5-D spatio-depth local clustering (`FS-CL`) to reject non-prior moving rigid objects (e.g., carried boxes) without eroding static edges.
- **Persistent Global Consistency (`DCS-RS` + `BA/STPR`)**: 6-DoF Essential Graph optimization with rotation-scaled Dynamic Covariance Scaling (`DCS-RS`), two-stage observability-gated local BA, and spanning-tree pose resolution (`STPR`).
- **Quantile-Denoised Static 3-D Instance Mapping (`Q-SIM`)**: Online COCO-80 semantic voting on verified static landmarks with dynamic-prior stripping (`person`, class 0) and $[5\%, 95\%]$ quantile-trimmed 3-D bounding boxes.

---

## Environment & Dependencies

### 1. System & C++ Libraries
- **OS**: Ubuntu 22.04 / 24.04 (native Linux or WSL2 with CUDA)
- **Compiler & Build**: GCC / Clang with **C++17**, **CMake >= 3.16**
- **Core Libraries**: **OpenCV 4.x**, **Eigen3**, **Sophus**, **g2o** (or bundled third-party dependencies)
- **GPU**: NVIDIA GPU with CUDA 12.8 runtime recommended for ~30 FPS FP16 inference (CPU fallback supported)

### 2. Download LibTorch 2.8.0 (CUDA 12.8)
> **Note:** LibTorch binaries (~2.5 GB) are **not tracked in this repository**. Please download **LibTorch 2.8.0 (cu128)** manually before building.

1. Open the official PyTorch R2 index: **[https://download-r2.pytorch.org/libtorch/cu128/](https://download-r2.pytorch.org/libtorch/cu128/)**
2. Download the Linux **2.8.0+cu128** shared library archive (e.g., `libtorch-shared-with-deps-2.8.0%2Bcu128.zip` or `libtorch-cxx11-abi-shared-with-deps-2.8.0%2Bcu128.zip` matching your GCC ABI; PyTorch 2.8+ defaults to C++11 ABI on Linux) and extract it under `thirdparty/`:

```bash
mkdir -p thirdparty && cd thirdparty
# Replace filename if your distribution uses the cxx11-abi suffix from the cu128 index
wget [https://download-r2.pytorch.org/libtorch/cu128/libtorch-shared-with-deps-2.8.0%2Bcu128.zip](https://download-r2.pytorch.org/libtorch/cu128/libtorch-shared-with-deps-2.8.0%2Bcu128.zip) -O libtorch.zip
unzip libtorch.zip && rm libtorch.zip
cd ..
```

Verify that `thirdparty/libtorch/share/cmake/Torch/TorchConfig.cmake` exists.

### 3. Semantic Segmentation Model (`YOLO-seg` TorchScript)

> **Note:** Pretrained model weights are **not tracked in this repository**.

#### Option A: Download the Exact Paper Weights (Recommended)
To reproduce the exact results reported in the paper (`yolo26x-seg`, $640\times 640$, FP16 on CUDA), download the pre-exported TorchScript model directly from Google Drive and place it under `models/`:

- **Google Drive**: [yolo26x-seg.torchscript](https://drive.google.com/file/d/1s-lBxCOrzXJVxIo-FRlRCxoGbXTLMirA/view?usp=drive_link)

```bash
mkdir -p models
# Download manually via browser from the link above, or via gdown:
pip install gdown
gdown --fuzzy "[https://drive.google.com/file/d/1s-lBxCOrzXJVxIo-FRlRCxoGbXTLMirA/view?usp=drive_link](https://drive.google.com/file/d/1s-lBxCOrzXJVxIo-FRlRCxoGbXTLMirA/view?usp=drive_link)" -O models/yolo26x-seg.torchscript
```

#### Option B: Export a Custom YOLO-seg Model (Optional)
If you prefer a different Ultralytics YOLO-seg variant (e.g., a lighter model for lower-VRAM GPUs, or an FP32 model for CPU-only execution), export any `.pt` segmentation checkpoint to TorchScript:

```bash
pip install ultralytics torch
mkdir -p models

# Ultralytics CLI (replace <model>.pt with your chosen YOLO-seg checkpoint)
yolo export model=yolo26x-seg.pt format=torchscript imgsz=640 half=True device=0
mv yolo26x-seg.torchscript models/

# Or via Python API:
python3 -c '
from ultralytics import YOLO
model = YOLO("yolo26x-seg.pt")
model.export(format="torchscript", imgsz=640, half=True, device=0)
'
mv yolo26x-seg.torchscript models/
```

*(For CPU-only execution, export with `half=False device=cpu`. Ensure `Semantic.ModelPath` in your YAML config points to `models/yolo26x-seg.torchscript` or your custom exported model path.)*

### 4. Python Evaluation Environment
```bash
pip install numpy scipy pillow matplotlib open3d imageio-ffmpeg
```
*(Core trajectory & sparse evaluation requires only `numpy`/`scipy`; `open3d` is needed for Bonn 3-D laser evaluation and dense TSDF visualization; `imageio-ffmpeg` is only needed for demo video generation.)*

---

## Build

Point `CMAKE_PREFIX_PATH` to your extracted LibTorch 2.8.0 directory:

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(pwd)/thirdparty/libtorch"
cmake --build build -j$(nproc)
```

---

## Dataset Setup

RayGate-SLAM evaluates on all **38 unselected sequences** from two public RGB-D benchmarks:
- **TUM RGB-D** (12 sequences, `fr1`/`fr2`/`fr3`): [https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)
- **Bonn RGB-D Dynamic** (26 sequences + static Leica laser scan ground truth `groundtruth.ply` & alignment): [https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/)

Recommended directory layout (paths are fully customizable in `eval/benchmark_config.json`):

```text
datasets/
├── TUM_RGBD/
│   ├── rgbd_dataset_freiburg1_xyz/
│   ├── rgbd_dataset_freiburg2_desk/
│   ├── rgbd_dataset_freiburg3_long_office_household/
│   ├── rgbd_dataset_freiburg3_walking_xyz/
│   └── ... (12 sequences total)
└── Bonn_RGBD/
    ├── groundtruth.ply                   # Static Leica laser scan GT
    ├── rgbd_bonn_crowd2/
    ├── rgbd_bonn_moving_nonobstructing_box2/
    ├── rgbd_bonn_removing_obstructing_box/
    └── ... (26 sequences total)
```

> Missing `associations.txt` files are automatically generated from `rgb.txt` and `depth.txt` by `eval/run_benchmark.py`.

---

## Configuration Guide

### 1. SLAM YAML Configs (`configs/*.yaml`)
Each sensor suite uses a dedicated YAML config (e.g., `configs/tum_rgbd_fr1.yaml`, `configs/tum_rgbd_fr2.yaml`, `configs/tum_rgbd_fr3.yaml`, `configs/bonn_rgbd.yaml`). All algorithmic parameters are **globally frozen** across all 38 sequences:

| Section | Key Parameters | Frozen Default | Description |
| :--- | :--- | :--- | :--- |
| **Camera / ORB** | `Camera.fx/fy/cx/cy`, `ThDepth`, `ORBextractor.nFeatures` | `1000` (8 levels, scale `1.2`) | Sensor intrinsics & ORB pyramid settings |
| **Semantic** | `Semantic.Enabled`, `Semantic.ModelPath`, `ConfThresh`, `NmsIou` | `1`, `models/yolo26x-seg.torchscript`, `0.25`, `0.50` | Online FP16 LibTorch YOLO-seg frontend |
| **Ray-$\Omega$ + GNC** | `k_z`, `sigma_min`, `z_max`, `T`, `gamma`, `zeta`, `[tau_min, tau_max]` | `0.0025`, `1e-3`, `5.0 m`, `15`, `0.1`, `0.40`, `[4.642, 16.27]` | Ray-aligned rank-1 noise & Welsch-GNC annealing |
| **KSG** | `delta_t`, `v_max`, `delta_r`, `omega_max` | `0.20 m`, `2.5 m/s`, `15°`, `180°/s` | Kinematic sanity bounds against pose jumps |
| **BH (Hygiene)** | `alpha_df`, `[r_min, r_max]`, `N_min_stat`, `r_dil`, `r_birth`, `tau_jump` | `0.4`, `[4, 18] px`, `150`, `3 px`, `3 px`, `0.10 m` | Distance-field safety margin & halo BirthGate |
| **FS (Visibility)** | `z_fs_max`, `r_px`, `dz_cl`, `N_cl`, `r_phys`, `[r_fs_min, r_fs_max]` | `2.5 m`, `45 px`, `0.30 m`, `3`, `0.05 m`, `[12, 32] px` | Conservative $3\times 3$ sampling & 2.5-D clustering |
| **DCS-RS** | `Phi`, `DcsRotScaleM` ($s_R$) | `0.05`, `1.5 m` | Persistent rotation-scaled loop covariance scaling |
| **Determinism** | `Mapping.Synchronous` | `0` (online async) / `1` (sync ablation) | Toggle asynchronous deployment vs. deterministic ablation |

### 2. Benchmark Registry (`eval/benchmark_config.json`)
Edit `eval/benchmark_config.json` once to point to your local dataset root paths, SLAM binary (`./build/run_rgbd`), YAML configs, and Bonn laser GT `.ply` path:

```json
{
  "binary": "./build/run_rgbd",
  "datasets": {
    "tum":  { "root": "/path/to/datasets/TUM_RGBD",  "config_map": { "fr1": "configs/tum_rgbd_fr1.yaml", "fr2": "configs/tum_rgbd_fr2.yaml", "fr3": "configs/tum_rgbd_fr3.yaml" } },
    "bonn": { "root": "/path/to/datasets/Bonn_RGBD", "config": "configs/bonn_rgbd.yaml", "laser_gt": "/path/to/datasets/Bonn_RGBD/groundtruth.ply" }
  }
}
```

---

## Quick Start & Evaluation Suite (`eval/`)

### 1. Run a Single RGB-D Sequence
```bash
./build/run_rgbd \
  configs/bonn_rgbd.yaml \
  /path/to/datasets/Bonn_RGBD/rgbd_bonn_crowd2 \
  /path/to/datasets/Bonn_RGBD/rgbd_bonn_crowd2/associations.txt \
  ./out_crowd2
```

Outputs written to `./out_crowd2/`:
- `CameraTrajectory.txt` & `KeyFrameTrajectory.txt` — TUM-format trajectories
- `run_meta.json` — Per-frame latency statistics (`avg`, `median`, `p95`, `p99`) and sparse map metrics
- `map_points_instances.csv` & `instances_summary.json` — Verified static landmarks and $[5\%, 95\%]$ quantile-trimmed 3-D object instances (when instance export is enabled)

*(Optional runtime telemetry probe for visualization: prefix the run with `RAYGATE_DUMP_DIR=/tmp/raygate_dump/seq_name` to dump per-frame `prior_mask.png`, `fs_mask.png`, `fs_conflicts.csv`, and `kps_{raw,kept}.csv`.)*

### 2. Automated Benchmarks, $2^4$ Ablations & 3-D Instance Evaluation
```bash
# 1) Full 38-sequence 5-run asynchronous benchmark (TUM-12 + Bonn-26)
python3 eval/run_benchmark.py --exp ray_gate_slam --dataset tum bonn --runs 5 --eval traj sparse map3d

# 2) Run a single sequence with 3-D instance export enabled
python3 eval/run_benchmark.py --exp inst_full --seq bonn_crowd2 --runs 5 --eval traj sparse --save-instances

# 3) Deterministic synchronous 2^4 factorial & sub-module ablations on Strat-8
python3 eval/run_ablation.py --mode grid --sync --runs 1
python3 eval/run_ablation.py --mode sub  --sync --runs 1

# 4) Static 3-D instance purity (Bonn laser GT) & cross-run repeatability (MaskOnly vs. Full)
python3 eval/eval_instances.py --mask-root results/inst_mask_only --full-root results/inst_full

# 5) Re-evaluate offline & export qualitative visualizations without re-running SLAM
python3 eval/run_benchmark.py --skip-run --exp ray_gate_slam --seq bonn_static --vis

# 6) Render 3-panel live comparison & 360-deg 3-D point-cloud turntable demos (MP4 + GIF)
#    (First run with RAYGATE_DUMP_DIR=/tmp/raygate_dump/demo_crowd2 to dump online masks)
python3 eval/make_demo_3panel.py \
  --dataset-dir /path/to/datasets/Bonn_RGBD/rgbd_bonn_crowd2 \
  --mask-dir results/inst_mask_only/bonn/bonn_crowd2/run_1 \
  --full-dir results/inst_full/bonn/bonn_crowd2/run_1 \
  --dump-dir /tmp/raygate_dump/demo_crowd2

python3 eval/make_demo_3d_orbit.py \
  --dataset-dir /path/to/datasets/Bonn_RGBD/rgbd_bonn_crowd2 \
  --run-dir results/inst_full/bonn/bonn_crowd2/run_1 \
  --dump-dir /tmp/raygate_dump/demo_crowd2
```

### 3. Complete `eval/` Script Reference

| Script | Role |
| :--- | :--- |
| `eval/benchmark_config.json` | Central registry for dataset roots, YAML configs, sequence lists, and Bonn laser GT |
| `eval/run_benchmark.py` | Main orchestrator for multi-run asynchronous benchmarks, auto-association, and summary tables |
| `eval/run_ablation.py` | Deterministic synchronous $2^4$ factorial (`--mode grid`), LOO (`--mode loo`), and sub-module (`--mode sub`) ablation runner with main-effect & synergy computation |
| `eval/eval_traj.py` | Trajectory & runtime evaluator (SE(3) Umeyama ATE RMSE, $\Delta=1.0\text{ s}$ RPE-$t$/RPE-$r$, tracking coverage, ms/f) |
| `eval/eval_map_sparse.py` | Sparse map health evaluator (KeyFrames, MapPoints, mean track length) |
| `eval/eval_map_3d.py` | Sparse/dense 3-D geometric accuracy against Bonn Leica laser scan GT (`.ply`) |
| `eval/eval_instances.py` | Pillar 3 static 3-D instance evaluator (dynamic-prior leakage, laser purity, 5-run Hungarian repeatability, 3-D IoU, centroid jitter) |
| `eval/vis_dense_map.py` | Aligned dense TSDF `.ply` export and ghost-removal visual comparisons |
| `eval/vis_instances.py` | 3-D static object instance bounding-box and BEV overlay visualizer |
| `eval/make_demo_3panel.py` | Renders 3-panel live comparison demos (RGB + online gates, Mask-Only BEV, RayGate-SLAM BEV) to MP4/GIF |
| `eval/make_demo_3d_orbit.py` | Fuses dynamic-free RGB-D colored point clouds with Q-SIM 3-D boxes and renders 360° oblique top-down turntable MP4/GIFs |
| `eval/sweep_params.py` | Controlled parameter sweep utility for sensitivity verification |
| `eval/compare_candidates.py` | Side-by-side statistical comparison across frozen candidate runs |
| `eval/diagnose_bonn_static.py` | Long-horizon loop-closure (`bonn_static`, 10,000 frames) drift & DCS diagnostics |
| `eval/diagnose_spikes.py` | Per-frame RPE/ATE spike & KSG rejection event analyzer |
| `eval/audit_journals.py` | Consistency & completeness auditor for logged experiment artifacts |
| `eval/eval_common.py` | Shared SE(3) Umeyama alignment, timestamp pairing, and I/O helpers |

---

## Main Benchmark Results (Frozen Paper Configuration)

### 1. Unselected 38-Sequence Online Summary (5-Run Medians, Async)
- **Overall (38 seqs: 12 TUM + 26 Bonn)**: **29.6 FPS** (`33.77 ms/f`), **99.04%** tracking coverage, **0.0273 m** median ATE, **0.0585 m** mean ATE (**0.0325 m** across the 34 non-obstructing sequences), **0.1090 m** mean Bonn 3-D Acc (**0.0632 m** non-obstructing).
- **9-Sequence Bonn Dynamic Subset**: **0.031 m** mean ATE (**95.1%** reduction vs. ORB-SLAM3 `0.627 m`), **0.032 m** mean RPE-$t$, **34.3 ms/f** (**28.0× faster** end-to-end than offline CSM-SLAM `959 ms/f`).

### 2. Common 5-Sequence TUM `fr3` Subset (5-Run Async Medians, $\Delta = 1.0\text{ s}$)

| Sequence | ATE RMSE (m) | RPE-$t$ (m) | RPE-$r$ (deg) | Track (%) | Time (ms/f) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fr3_sitting_static` | 0.0098 ± 0.0000 | 0.0116 ± 0.0000 | 0.312 ± 0.000 | 99.85 | 34.10 |
| `fr3_walking_static` | 0.0110 ± 0.0012 | 0.0133 ± 0.0010 | 0.318 ± 0.013 | 99.86 | 36.83 |
| `fr3_walking_xyz` | 0.0258 ± 0.0013 | 0.0353 ± 0.0022 | 0.850 ± 0.034 | 98.43 | 40.24 |
| `fr3_walking_halfsphere` | 0.0342 ± 0.0026 | 0.0400 ± 0.0021 | 1.051 ± 0.043 | 94.42 | 37.09 |
| `fr3_walking_rpy` | 0.0530 ± 0.0070 | 0.0694 ± 0.0081 | 1.418 ± 0.165 | 91.45 | 39.02 |
| **5-Seq Mean** | **0.0268** | **0.0339** | **0.790** | **96.80** | **37.46** |

### 3. Deterministic $2^4$ Synergy & Static 3-D Instance Highlights
- **Strat-8 Deterministic Ablation**: Full attains **0.0483 m** mean ATE (ranking **1st / 17** configs; **-81.1%** vs. Base `0.2562 m`, **-58.0%** vs. Mask-Only `0.1150 m`), driven by super-additive synergies **BH × FS (+23.78 mm)** and **GNC × DCS (+14.66 mm)**, with **Ray-$\Omega$** adding **+15.76 mm** at `+0.60 ms/f`.
- **Static 3-D Object Maps (60 Async Runs)**: **0.00%** dynamic-prior leakage, **90.1%** cross-run repeatability (+10.6 pp over Mask-Only), **0.740** 3-D IoU, and **6.37 cm** centroid jitter (**-48.1%**).

---

## Project Structure

```text
RayGateSLAM/
├── assets/                   # README demo GIFs & MP4s
├── configs/                  # Sensor & frozen SLAM YAML configs (TUM fr1/fr2/fr3, Bonn)
├── include/ & src/           # C++17 core (RobustPoseOptimizer, PoseSolver, DynamicHygiene,
│                             # SemanticFrontend, Tracking, LocalMapping, LoopClosing, Q-SIM)
├── eval/                     # Benchmark, 2^4 ablation, 3-D instance, diagnostic & demo video scripts
├── models/                   # Segmantic model architecture script file for libtorch, place exported yolo26x-seg.torchscript here (git-ignored)
├── thirdparty/               # Third-party package, place downloaded LibTorch 2.8.0 (cu128) here (git-ignored)
└── CMakeLists.txt
```

---

## Citation

Our paper is currently under review. If you find RayGate-SLAM useful in your research, please cite this repository for now (we will update the BibTeX entry upon acceptance):

```bibtex
@misc{chen2026raygateslam,
  author       = {Chen, Rongsheng and Guo, Ming},
  title        = {{RayGate-SLAM}: Real-Time Dynamic {RGB-D} {SLAM} via Ray-Aligned Robust Estimation and Multi-Stage Map Hygiene},
  year         = {2026},
  howpublished = {\url{[https://github.com/MaybeDove/RayGateSLAM](https://github.com/MaybeDove/RayGateSLAM)}},
  note         = {Manuscript under review}
}
```

## License

This project is released for academic and research purposes.