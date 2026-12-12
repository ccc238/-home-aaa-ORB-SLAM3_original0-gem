# PHASE 2 工程实施与实验操作手册（VMware CPU + ONNX Runtime 版）

> **文档用途**：本手册为 AI Coding Agent（如 Claude Code / Cursor / Windsurf 等）的标准化执行规范。请严格按照 Milestone 1 至 Milestone 5 的顺序逐步修改代码、编译验证并运行消融实验。

---

## 0. 任务目标与系统约束（Agent 必读）

### 0.1 核心目标
在原生 **ORB-SLAM3（RGB-D 模式）** 基础上，实现**研究内容一（面向强遮挡的广义动态目标剔除与鲁棒前端跟踪）**，并完成在 **TUM RGB-D** 与 **Bonn RGB-D Dynamic** 公开数据集上的自动化消融实验与精度评测。

### 0.2 运行环境与已有资源
* **运行环境**：VMware 虚拟机下的 Ubuntu 22.04（纯 CPU 运行，无 NVIDIA GPU 直通）。
* **已有资源**：
  1. 原生 ORB-SLAM3 代码库（已可正常编译运行）。
  2. 预训练分割模型：`yolo11s-seg.onnx`。
  3. Python `evo` 轨迹评测工具（若未安装，请先执行 `pip install evo --upgrade`）。

### 0.3 工程开发规范
1. **严禁破坏原生功能**：所有新增模块必须通过 YAML 配置文件中的布尔开关控制。当所有开关置 `0` 时，系统行为必须与原生 ORB-SLAM3 保持完全一致。
2. **Git 分支管理**：开始修改前先执行 `git checkout -b feat/phase2-dynamic-frontend`，每完成一个 Milestone 并通过验收后提交一次 `git commit`。
3. **第三阶段接口预留**：在 `KeyFrame` 中预留静态物体的 2D 框与掩码存储结构（`mvStaticObjects`），供后续第三阶段（3D 物体二次曲面椭球建图）无缝衔接，避免重构。

---

## Milestone 1：部署 YOLO11s-seg ONNX Runtime C++ 推理模块

### 任务目标
在 VMware Ubuntu 22.04（纯 CPU）环境下集成 **ONNX Runtime C++**，直接加载已有的 `yolo11s-seg.onnx` 完成实例分割推理，并封装为与后续线程解耦的 C++ 类 `YoloSegORT`。

### 具体步骤

#### 1.1 准备 ONNX Runtime C++ 预编译库与模型路径
将官方预编译的 Linux x64 CPU 库放入 ORB-SLAM3 的 `Thirdparty/` 目录，避免污染系统环境：

```bash
# 1. 在 ORB-SLAM3 根目录下创建权重目录，并确认已拷入 yolo11s-seg.onnx
# mkdir -p weights
# 目标路径: weights/yolo11s-seg.onnx

# 2. 下载并解压 ONNX Runtime C++ Linux x64 CPU 预编译包（以 v1.19.2 为例）
cd Thirdparty
wget https://github.com/microsoft/onnxruntime/releases/download/v1.19.2/onnxruntime-linux-x64-1.19.2.tgz
tar -xzf onnxruntime-linux-x64-1.19.2.tgz
mv onnxruntime-linux-x64-1.19.2 onnxruntime
rm onnxruntime-linux-x64-1.19.2.tgz
```

#### 1.2 校验 `yolo11s-seg.onnx` 的输入输出张量形状
编写 C++ 解析代码前，必须先运行以下命令确认模型的真实输入输出维度：

```bash
python3 -c "import onnx; m=onnx.load('weights/yolo11s-seg.onnx'); \
print('IN:', [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]); \
print('OUT:', [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])"
```
* **标准 YOLO11s-seg 预期结构**：
  * 输入 `images`：`[1, 3, 640, 640]`
  * 输出 `output0`：`[1, 116, 8400]`（4 个框坐标 `cx,cy,w,h` + 80 个 COCO 类别分数 + 32 个掩码系数）
  * 输出 `output1`：`[1, 32, 160, 160]`（32 通道 Prototype 掩码特征图）
  * *注意*：若实际输出维度顺序不同（如 `[1, 8400, 116]`），后处理索引需按实际维度自适应。

#### 1.3 新增推理封装文件 `include/YoloSegORT.h` 与 `src/YoloSegORT.cc`
定义统一数据结构与接口：

```cpp
// include/YoloSegORT.h
#pragma once
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <memory>

namespace ORB_SLAM3 {

struct SegObject {
    int class_id;
    float confidence;
    cv::Rect bbox;
    cv::Mat mask;          // 与原图同尺寸的 CV_8UC1 二值掩码 (0 或 255)
    bool is_prior_dynamic; // COCO class 0 (person), 14~23 (动物) 等设为 true
};

class YoloSegORT {
public:
    YoloSegORT() = default;
    ~YoloSegORT() = default;

    // num_threads 建议设为虚拟机分配核数的一半（如 2~4），避免抢占 SLAM 主线程
    bool Init(const std::string& onnx_path, float conf_th = 0.45f, float nms_th = 0.45f, int num_threads = 4);
    std::vector<SegObject> Infer(const cv::Mat& bgr_img);

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "Yolo11SegORT"};
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_str_;
    std::vector<std::string> output_names_str_;
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;

    int input_w_ = 640;
    int input_h_ = 640;
    float conf_th_ = 0.45f;
    float nms_th_ = 0.45f;
};

} // namespace ORB_SLAM3
```

**`src/YoloSegORT.cc` 核心实现要点**：
1. **Session 初始化**：设置 `SetIntraOpNumThreads(num_threads)` 与 `ORT_ENABLE_ALL` 图优化；使用 `GetInputNameAllocated` / `GetOutputNameAllocated` 动态获取节点名。
2. **Letterbox 预处理**：等比例缩放至 $640 \times 640$，边缘填充灰度值 `114`，记录缩放比例 `scale` 与偏移 `(pad_x, pad_y)`；执行 `BGR -> RGB`、归一化（`/ 255.0f`）并重排为 `CHW` 内存布局。
3. **检测框与 Prototype Mask 解码**：
   * 遍历 8400 个锚点，读取最大类别置信度（对于 `[1, 116, 8400]`，第 $c$ 通道第 $i$ 锚点索引为 `data[c * 8400 + i]`）。
   * 过滤 `score < conf_th_`，还原 `(cx, cy, w, h)` 至原图坐标并限制在图像边界内，调用 `cv::dnn::NMSBoxes` 去重。
   * 对通过 NMS 的每个目标，提取 32 维掩码系数矩阵（$1 \times 32$）与 `output1` 重塑后的 Prototype 矩阵（$32 \times 25600$）相乘得到 $160 \times 160$ 响应图，应用 Sigmoid 函数 $\sigma(x) = \frac{1}{1 + e^{-x}}$。
   * 裁剪掉 `pad_x / 4`、`pad_y / 4` 对应的填充区，用 `cv::resize` 放大回原图尺寸，二值化（$> 0.5$ 置 `255`），并用 `bbox` 做区域裁剪消除框外噪点。
   * 将 COCO `class_id == 0`（person）及 `14~23`（动物）标记为 `is_prior_dynamic = true`，其余（如 `56` chair、`60` dining table、`62` tv 等）标记为 `false`。

#### 1.4 修改 `CMakeLists.txt`
```cmake
# ONNX Runtime (CPU)
set(ONNXRUNTIME_DIR "${PROJECT_SOURCE_DIR}/Thirdparty/onnxruntime")
include_directories(${ONNXRUNTIME_DIR}/include)
link_directories(${ONNXRUNTIME_DIR}/lib)
set(CMAKE_BUILD_RPATH "${ONNXRUNTIME_DIR}/lib")

# 将 src/YoloSegORT.cc 加入 ORB_SLAM3 库源码列表
# 在 target_link_libraries(${PROJECT_NAME} ...) 中追加 onnxruntime
```

#### 1.5 独立单元测试
编写 `Examples/Test/test_yolo_ort.cc` 并注册为可执行文件 `test_yolo_ort`：读取一张 TUM 动态图像，预热 3 次 + 推理 20 次，打印平均单帧耗时，并将动态掩码（半透明红色）与静态物体掩码/框（半透明绿色）叠加保存为 `test_seg_vis.png`。

### 验收标准
* `test_yolo_ort` 编译无报错且可直接运行。
* `test_seg_vis.png` 中行人掩码边缘贴合，静态桌椅/显示器框选准确。
* VMware CPU 单帧耗时稳定（通常 80~200ms），无内存泄漏。

---

## Milestone 2：构建异步语义线程与非关键帧光流掩码传播

### 任务目标
将 `YoloSegORT` 作为独立第 4 线程接入 ORB-SLAM3，实现“固定间隔帧/关键帧语义推理 + 非关键帧稀疏光流掩码传播”，并支持离线同步评测开关。

### 具体步骤

#### 2.1 新增线程文件 `include/SemanticThread.h` 与 `src/SemanticThread.cc`
* 内部持有 `YoloSegORT` 实例与线程安全输入/输出队列（`std::mutex` + `std::condition_variable`）。
* **双运行模式支持**：
  * 当 YAML 中 `Dynamic.SyncSemantic == 1`（离线数据集评测模式，**VMware 评测默认开启**）：主线程提交图像后等待当前帧语义/光流传播结果返回，彻底消除多线程调度随机性对 ATE 评测的干扰。
  * 当 `Dynamic.SyncSemantic == 0`（异步实时模式）：队列最大长度为 2，丢弃过旧帧以保证低延迟。

#### 2.2 实现稀疏光流掩码传播（Mask Propagation）
* 在 `SemanticThread` 中实现接口：
  `cv::Mat PropagateMaskOpticalFlow(const cv::Mat& prev_gray, const cv::Mat& curr_gray, const cv::Mat& prev_mask);`
* **实现逻辑**：
  1. 对 `prev_mask` 提取连通域（或逐个动态实例掩码），在掩码区域内均匀采样稀疏点（步长 10~15 像素）。
  2. 使用 `cv::calcOpticalFlowPyrLK` 追踪到当前帧灰度图 `curr_gray`，剔除追踪失败或误差过大的点。
  3. 若有效追踪点数 $\ge 4$，计算中值平移量 $(\Delta x, \Delta y)$（或调用 `cv::estimateAffinePartial2D`）将上一帧掩码 warp 到当前帧；否则直接沿用上一帧掩码。
  4. 对传播后的掩码做一次 $3 \times 3$ 形态学膨胀，补偿边缘微小位移误差。
* **触发策略**：每隔 `Dynamic.SegInterval` 帧（VMware CPU 建议设为 `3` 或 `5`）或上一帧刚插入 KeyFrame 时执行真实 `YoloSegORT::Infer`，其余帧执行光流掩码传播。

#### 2.3 接入 `System` 与 `KeyFrame`
* 修改 `include/System.h`、`src/System.cc`：初始化并启动 `mpSemanticThread`，在 `Shutdown()` 中安全通知线程退出并 `join()`。
* 修改 `include/KeyFrame.h`：新增成员变量 `std::vector<SegObject> mvStaticObjects;`，在创建关键帧时将当前帧检测到的静态物体拷贝存入（**为第三阶段 3D 椭球建图预留**）。

### 验收标准
* 整个 ORB-SLAM3 工程编译无报错。
* 运行 TUM `fr3/walking_xyz`，调试窗口可实时看到红色（先验动态）与绿色（静态物体）掩码叠加，全程无死锁、无段错误。

---

## Milestone 3：实现“3D 深度一致性残差 + 网格运动聚类”广义动静判定

### 任务目标
放弃在强遮挡下易崩溃的纯 2D 基础矩阵对极几何，利用 RGB-D 深度信息实现：**① 剔除未知动态物体（如移动的箱子、气球、椅子）；② 恢复静止行人身上的静态特征点**。

### 具体步骤

#### 3.1 新增核心模块 `include/DynamicFilter.h` 与 `src/DynamicFilter.cc`
在 `DynamicFilter::FilterDynamicKeyPoints(...)` 中按以下 4 步顺序执行：

* **Step 3.1：粗位姿估计（Initial Static Pose）**
  * 过滤掉落在所有 `is_prior_dynamic == true` 掩码内的特征点，利用剩余静态候选点结合恒速模型（或上一帧位姿 + 粗略重投影优化）计算当前帧相对于上一帧的粗略变换矩阵 $T_{c,l} = [R_{c,l} \mid t_{c,l}] \in SE(3)$。

* **Step 3.2：3D 场景流残差与重投影深度一致性残差计算**
  * 对上一帧 `LastFrame` 到当前帧 `CurrentFrame` 之间通过稀疏光流（`cv::calcOpticalFlowPyrLK`）匹配上的特征点对 $(p_l, p_c)$：
    1. 若两点均有有效深度 $d_l, d_c \in [0.2\text{m}, 6.0\text{m}]$（注意确认深度图已除以 `DepthMapFactor`，单位为米），利用相机内参反投影得到 3D 点 $P_l, P_c$。
    2. 计算 3D 场景流残差：
       $$e_{3D} = \| P_c - (R_{c,l} P_l + t_{c,l}) \|_2$$
    3. 对于光流追踪失败但有有效深度的点，将其反投影至 3D 后通过 $T_{c,l}^{-1}$ 变换回上一帧像素坐标 $(u_{proj}, v_{proj})$，计算重投影深度一致性残差：
       $$e_{depth} = | z_{proj} - D_{last}(u_{proj}, v_{proj}) |$$
  * 若 $e_{3D} > \tau_{3D}$（默认 `0.08m`）或 $e_{depth} > \tau_{depth}$（默认 `0.10m`），标记该特征点为**几何异常点**。

* **Step 3.3：静止先验动态目标的特征恢复（Static Point Recovery）**
  * 当 `Dynamic.EnableStaticRecovery == 1` 时，遍历每一个 `is_prior_dynamic == true` 的实例掩码 $M_i$：
  * 统计落入 $M_i$ 内的所有有效匹配点的 $e_{3D}$ 中位数 $\text{med}(e_{3D})$。
  * 若有效匹配点数 $\ge 8$ 且 $\text{med}(e_{3D}) < \tau_{static}$（默认 `0.03m`），判定该目标**当前处于静止状态**（如坐着不动的人），将其从最终动态掩码 `mFinalDynMask` 中移除，恢复其内部特征点参与后续位姿优化。

* **Step 3.4：网格化运动聚类检测未知动态目标（Unknown Dynamic Detection）**
  * 当 `Dynamic.Enable3DDepthCluster == 1` 时，将图像划分为 $16 \times 12$ 均匀网格。
  * 统计**非先验动态区域**内每个网格的“几何异常点占比”。
  * 若某网格内有效点数 $\ge 3$ 且异常点占比 $> 50\%$，标记为**异常种子网格**；对其 8 邻域执行连通域聚类（或基于 3D 点坐标的轻量 DBSCAN，半径 `0.15m`，最小点数 `5`）。
  * 将聚类出的异常区域（若与某 `is_prior_dynamic == false` 的语义掩码重叠率 $> 30\%$，如被搬动的箱子/椅子，则直接将该完整物体掩码）并入 `mFinalDynMask`，并对其执行一次 $5 \times 5$ 形态学膨胀。

#### 3.2 接入 `Frame`、`Tracking`、`Optimizer` 与 `KeyFrame`
* 修改 `include/Frame.h`：新增 `std::vector<bool> mvbDynamic;` 与 `cv::Mat mFinalDynMask;`。
* 修改 `src/Tracking.cc`：在 `Track()` 中调用 `DynamicFilter` 生成 `mvbDynamic`（所有落入 `mFinalDynMask` 的特征点置为 `true`）。
* **全链路过滤**：确保 `mvbDynamic[i] == true` 的特征点：
  1. 在 `TrackWithMotionModel()`、`TrackReferenceKeyFrame()`、`TrackLocalMap()` 中直接跳过；
  2. 在 `Optimizer::PoseOptimization()` 中不添加优化边；
  3. 在 `CreateNewKeyFrame()` 中不生成新 `MapPoint`；
  4. 在 `KeyFrame::ComputeBoW()` 中不参与词袋向量计算（防止动态特征污染回环检测）。

### 验收标准
* TUM `fr3/walking_xyz`：ATE RMSE 相比原生 ORB-SLAM3 下降 $> 90\%$（降至 $< 0.025\text{m}$）。
* TUM `fr3/sitting_static`：开启静止点恢复后，有效跟踪内点数明显高于暴力删人模式，ATE $< 0.01\text{m}$。
* Bonn `move_no_box` / `balloon`：调试图中被搬动的箱子/飘动气球被成功标红剔除。

---

## Milestone 4：实现动态遮挡率自适应的静态特征补偿机制

### 任务目标
解决高动态遮挡（如多人迎面走来，动态面积占比 $> 35\%$）时，剔除动态点后剩余静态特征点过少导致的跟踪丢失问题。

### 具体步骤

#### 4.1 修改 `ORBextractor`
* 修改 `include/ORBextractor.h` 与 `src/ORBextractor.cc`。
* 新增静态区域补偿提取接口：
  ```cpp
  void ExtractCompensate(cv::InputArray image, const cv::Mat& static_mask,
                         std::vector<cv::KeyPoint>& keypoints, cv::OutputArray descriptors,
                         int target_num, int lowered_ini_th, int lowered_min_th);
  ```
* 实现要点：在金字塔图像提取 FAST 角点时，仅保留 `static_mask.at<uchar>(y, x) == 255` 处的角点，并使用传入的较低阈值 `(lowered_ini_th, lowered_min_th)` 与四叉树均匀化分配，最后计算描述子。

#### 4.2 在 `Tracking` 中触发自适应补偿
* 计算当前帧动态遮挡率：
  $$r_{occ} = \frac{\text{cv::countNonZero}(mFinalDynMask)}{W \times H}$$
* 统计当前剩余静态特征点数 $N_{static}$。
* **触发条件**：当 `Dynamic.EnableOcclusionComp == 1` 且（$r_{occ} > \theta_{occ}$ [默认 `0.35`] **或** $N_{static} < N_{min}$ [默认 `250`]）时：
  * 动态下调 FAST 阈值：
    ```cpp
    int lowered_ini_th = std::max(5, static_cast<int>(iniThFAST * (1.0f - r_occ)));
    int lowered_min_th = std::max(3, static_cast<int>(minThFAST * (1.0f - r_occ)));
    ```
  * 对静态背景掩码 `cv::Mat static_mask = ~mFinalDynMask;` 调用 `ExtractCompensate`，将补充提取的静态特征点与原有静态特征点合并，重新计算双目/RGB-D 虚拟右目坐标与深度，再进入位姿优化。

### 验收标准
* 在高遮挡序列（Bonn `crowd`、TUM `walking_halfsphere`）中，开启补偿后平均静态内点数显著回升，且全序列跟踪丢失（Tracking Lost）次数为 `0`。

---

## Milestone 5：YAML 配置开关、耗时日志与自动化消融实验脚本

### 任务目标
实现完全可配置的消融开关，编写一键跑完 TUM 与 Bonn 数据集、自动调用 `evo` 计算指标并生成论文级 Markdown 表格与轨迹图的自动化脚本。

### 具体步骤

#### 5.1 统一配置参数
在 `Examples/RGB-D/TUM3.yaml` 与 `Examples/RGB-D/Bonn.yaml` 末尾追加：

```yaml
#--------------------------------------------------------------------------------------------
# Phase 2 Dynamic Frontend Parameters (VMware CPU + ONNX Runtime)
#--------------------------------------------------------------------------------------------
Dynamic.EnableSemantic: 1        # 0: 关闭语义线程
Dynamic.Enable3DDepthCluster: 1  # 0: 关闭3D深度一致性与网格聚类
Dynamic.EnableStaticRecovery: 1  # 0: 关闭静止先验目标特征恢复
Dynamic.EnableOcclusionComp: 1   # 0: 关闭高遮挡静态特征补偿
Dynamic.SyncSemantic: 1          # 1: 离线评测同步模式(推荐); 0: 异步模式
Dynamic.ModelPath: "weights/yolo11s-seg.onnx"
Dynamic.NumThreads: 4            # ONNX Runtime CPU 线程数
Dynamic.SegInterval: 3           # 每 N 帧执行一次 YOLO 推理，其余帧光流传播(CPU慢可调至5)
Dynamic.DepthResidualTh: 0.10    # 重投影深度一致性阈值 (m)
Dynamic.SceneFlowTh: 0.08        # 3D 场景流残差阈值 (m)
Dynamic.StaticRecoveryTh: 0.03   # 静止先验目标判定阈值 (m)
Dynamic.OcclusionRatioTh: 0.35   # 触发特征补偿的遮挡率阈值
Dynamic.MinStaticFeatures: 250   # 触发特征补偿的最小静态点数阈值
```

#### 5.2 耗时打点日志
在 `src/Tracking.cc` 中使用 `std::chrono::steady_clock` 记录每帧耗时（ms）并追加写入 `timing_log.csv`：
* 表头：`frame_id,t_semantic_ms,t_dynamic_filter_ms,t_occlusion_comp_ms,t_total_track_ms,r_occ,n_static`

#### 5.3 编写自动化消融评测脚本 `scripts/run_phase2_ablation.py`
* **5 组消融配置**（脚本自动生成临时 YAML 并调用 `./Examples/RGB-D/rgbd_tum`）：
  1. `Baseline`: `(0, 0, 0, 0)` — 原生 ORB-SLAM3
  2. `A1_SemOnly`: `(1, 0, 0, 0)` — 仅语义+光流掩码剔除
  3. `A2_Sem3D`: `(1, 1, 0, 0)` — + 3D 深度一致性与未知动态聚类
  4. `A3_Sem3DRec`: `(1, 1, 1, 0)` — + 静止目标特征恢复
  5. `Full_Phase2`: `(1, 1, 1, 1)` — + 遮挡自适应特征补偿（完整版）
* **必测公开数据集序列**：
  * **TUM RGB-D**：`fr3/walking_xyz`, `fr3/walking_halfsphere`, `fr3/walking_rpy`, `fr3/walking_static`, `fr3/sitting_static`
  * **Bonn RGB-D Dynamic**：`balloon`, `crowd`, `move_no_box`, `person_tracking`
* **评测与汇总逻辑**：
  * 每个配置在每个序列上重复运行 **3 次**，取 **ATE RMSE 中位数**（消除 RANSAC 随机性）。
  * 调用 `evo_ape tum groundtruth.txt CameraTrajectory.txt -va --save_results ...` 与 `evo_rpe tum ...`。
  * 自动生成并保存以下成果至 `results/` 目录：
    * `results/phase2_ablation_ate.md`（ATE RMSE / SD 对比表）
    * `results/phase2_ablation_rpe.md`（RPE Trans / Rot 对比表）
    * `results/phase2_timing_summary.md`（各模块平均耗时统计表）
    * `results/plots/`（由 `evo_traj` 生成的高清轨迹对比图 PNG/PDF）。

---

## 6. Agent 排错与调优指南（Debug Protocol）

若实验指标未达预期，Agent 应按以下顺序自查，**切勿盲目修改核心 BA 优化器**：

1. **现象：开启 `A1_SemOnly` 后 ATE 提升不明显**
   * *排查*：检查 Letterbox padding 还原掩码时是否发生坐标偏移；检查 `TrackLocalMap()` 是否遗漏了 `mvbDynamic` 过滤；增大动态掩码膨胀核至 `5x5` 或 `7x7` 以消除边缘深度跳变点。
2. **现象：在 `walking_xyz` 上 `A2_Sem3D` 误删大量静态背景导致跟丢**
   * *排查*：核对 Step 3.1 粗位姿 $T_{c,l}$ 的变换方向（是否为 $T_{curr \leftarrow last}$）；核对深度图单位是否已转为米（TUM/Bonn 的 `DepthMapFactor` 为 `5000.0`）；适当放宽 `SceneFlowTh` 至 `0.10~0.12`。
3. **现象：VMware CPU 跑完整套消融实验耗时过长**
   * *优化*：将 `Dynamic.SegInterval` 调整为 `5`（每 5 帧跑一次 YOLO + 4 帧光流传播），并确保 `Dynamic.NumThreads` 设为虚拟机核心数的一半。*注：最终写进论文的 FPS 实时性数据，后期可在 WSL2 / 物理双系统的 RTX 5060 TensorRT 环境下复测。*

---

## 7. 交付给 Coding Agent 的启动提示词模板

将本文件保存到 ORB-SLAM3 根目录后，直接复制以下提示词发给你的 Coding Agent（替换括号内的本地路径）：

> 请阅读项目根目录下的 `gem1.md`，并严格按照手册中的 Milestone 1 到 Milestone 5 逐步修改代码、编译验证并运行实验。
>
> 我的本地环境路径如下：
> 1. ORB-SLAM3 仓库路径：`[/你的/ORB_SLAM3/路径]`
> 2. `yolo11s-seg.onnx` 路径：`[/models/yolo/yolo11s-seg.onnx/路径]`
> 3. TUM RGB-D 数据集路径：`[/hmoe/Datasets/TUM]`
> 4. Bonn RGB-D 数据集路径：`[/hmoe/Datasets/BONN]`
>
> 请先从 Milestone 1 开始执行，每完成一个 Milestone 并通过验收标准后，向我汇报验收结果并提交一次 git commit，再继续下一个 Milestone。