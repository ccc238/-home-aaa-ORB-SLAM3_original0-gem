# 动态语义 ORB-SLAM3 数学实现规范附录（Agent 铁律）

> **使用说明**：本文件为 Phase 2（动态前端）与 Phase 3（物体级后端）的统一数学规范。所有涉及坐标系变换、残差计算和优化器更新的 C++ 代码，必须严格遵守本文档中的公式与符号定义，不得自行更改变换方向或替换近似公式。

---

## 一、 ORB-SLAM3 坐标系约定与核心符号表

ORB-SLAM3 中相机位姿统一存储为**世界系到相机系的变换** $T_{cw} \in SE(3)$，代码实现时严禁与 $T_{wc}$ 混淆。

| 符号 | 维度 / 类型 | 物理意义与 ORB-SLAM3 代码约定 |
| :--- | :--- | :--- |
| $T_{cw} = [R_{cw} \mid t_{cw}]$ | $4 \times 4$ ($SE(3)$) | 世界系 $W \to$ 当前帧相机系 $C$（对应 `Frame::GetPose()`） |
| $T_{wc} = T_{cw}^{-1}$ | $4 \times 4$ ($SE(3)$) | 当前帧相机系 $C \to$ 世界系 $W$（对应 `Frame::GetPoseInverse()`） |
| $T_{c,l} = T_{cw} \cdot T_{lw}^{-1}$ | $4 \times 4$ ($SE(3)$) | 上一帧相机系 $L \to$ 当前帧相机系 $C$，满足 $P_c = R_{c,l} P_l + t_{c,l}$ |
| $T_{c,r} = T_{cw} T_{rw}^{-1}$ | $4 \times 4$ ($SE(3)$) | 参考帧相机系 $R \to$ 当前相机系 $C$；参考帧 $r$ 按第 2.2 节旋转自适应选择，最大跨度 $s=$ `Dynamic.RefFrameStride`（默认5）；$s=1$ 时方向退化为 $r=l$ |
| $K$ | $3 \times 3$ | 针孔内参矩阵 $\begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$ |
| $P = K [R_{cw} \mid t_{cw}]$ | $3 \times 4$ | 相机投影矩阵，将齐次世界点映射至像素齐次坐标 |
| $D(u, v)$ | 标量（米） | 物理深度值，TUM / Bonn 原始深度图需除以 `DepthMapFactor = 5000.0`，有效范围 $[0.2\text{m}, 6.0\text{m}]$ |
| $Q^*, C^*$ | $4 \times 4, 3 \times 3$ | 3D 对偶二次曲面（椭球）矩阵、投影后的 2D 对偶椭圆矩阵 |
| $b_{\text{obs}}, \hat{b}$ | $\mathbb{R}^4$ | YOLO 实测 2D 框与椭球理论投影 2D 框，统一格式为 $[u_{\min}, v_{\min}, u_{\max}, v_{\max}]^T$ |

---

## 二、 Phase 2（前端：动态过滤与遮挡补偿）核心公式

### 2.1 像素反投影与重投影（针孔模型）

* **像素 $(u, v)$ 反投影至当前相机系 3D 点 $P_c = [X_c, Y_c, Z_c]^T$**：
  $$X_c = \frac{(u - c_x) \cdot d}{f_x}, \quad Y_c = \frac{(v - c_y) \cdot d}{f_y}, \quad Z_c = d$$
* **相机系 3D 点 $P_c$ 变换至上一帧相机系并投影**：
  $$P_{l,\text{proj}} = R_{c,l}^T (P_c - t_{c,l}) = [X_p, Y_p, z_{\text{proj}}]^T$$
  $$u_{\text{proj}} = f_x \frac{X_p}{z_{\text{proj}}} + c_x, \quad v_{\text{proj}} = f_y \frac{Y_p}{z_{\text{proj}}} + c_y$$

### 2.2 旋转自适应多帧基线、场景流与非对称解遮挡过滤

连续 RGB-D 输入帧号为 $t$，历史最多保留 $s=$ `Dynamic.RefFrameStride`（默认5）帧，缓存跟踪成功时的 $T_{kw}$（世界→相机）；无有效跟踪位姿时不伪造位姿。按 $k=\max(0,t-s),\ldots,t-1$ 从旧到新作廉价预选：
$$T_{t-1,k}=T_{(t-1)w}T_{kw}^{-1}=[R_{pre}\mid t_{pre}],\quad
\Delta\theta_{pre}=\arccos(\operatorname{clamp}((\operatorname{tr}(R_{pre})-1)/2,-1,1))\,180/\pi,\quad \Delta d_{pre}=\|t_{pre}\|_2.$$
选取同时满足 `Dynamic.MaxPreRefRotDeg=3.0` 度和 `Dynamic.MaxPreRefTransM=0.12` 米的最旧有效候选，否则选 $t-1$；上一帧位姿无效也退化为 $t-1$。预选只作至多5次固定大小矩阵计算（固定跨度下O(1)），不执行LK或PnP，也不以GT预选。

正式当前位姿尚未优化，只对预选帧执行一次双向LK和粗PnP，直接求参考→当前的 $T_{c,r}=T_{cw}T_{rw}^{-1}$。记录实测旋转（上述trace公式）、实测平移模长及 $\rho_{PnP}=n_{inliers}/n_{candidates}$，分母是实际提交PnP的非先验动态匹配数；失败时比率为0。仅在首次求解失败或比率< `Dynamic.FallbackPnPInlierRatio=0.40`、内点数<30、实测旋转> `Dynamic.MaxRefRotDeg=4.0` 度、实测平移> `Dynamic.MaxRefTransM=0.18` 米时，且所选帧不是 $t-1$，回退到 $t-1$ 再求解一次。最多两次LK/PnP，不继续扫描其他候选。回退后复用该结果与匹配，不额外修改原有生长/恢复置信门控；PnP失败则仅保留先验保护。记录预选旋转/平移、初选帧龄、回退标志与尝试次数，以及首次求解的 `initial_pnp_inlier_ratio`（回退不得覆盖；失败记0）。比率0.40、30个内点、4.0度和0.18米的相等边界不触发回退。

首帧不计算运动残差；时间戳不递增、相邻间隔>0.5s、尺寸改变或地图重置时清空图像/位姿历史。跟踪完成后，仅为时间戳匹配的当前历史帧写回位姿；LOST/RECENTLY_LOST不作为有效预选位姿。所有变换方向、深度比例及残差保持如下定义。

所选同一参考帧 $r$ 用于所有残差与恢复，坐标方向不变：
$$P_{r,\rm proj}=R_{c,r}^{T}(P_c-t_{c,r}),\quad
u_{\rm proj}=f_xX_p/z_{\rm proj}+c_x,\quad v_{\rm proj}=f_yY_p/z_{\rm proj}+c_y.$$
有效深度仍为 $[0.2,6.0]$ 米，TUM/Bonn 原始深度仍除以 5000。匹配点的场景流残差不变：
$$e_{3D}=\|P_c-(R_{c,r}P_r+t_{c,r})\|_2.$$
未匹配当前点改用有符号深度残差：
$$\delta_z=z_{\rm proj}-D_r(u_{\rm proj},v_{\rm proj}).$$
投影在参考帧先验动态掩码内，或 $\delta_z>+0.10\mathrm m$ 时跳过，不作几何异常投票；后者为前景移开后露出的背景。仅 $\delta_z<-0.10\mathrm m$ 判为深度异常（前景入侵）。相等边界不异常；正深度、投影边界与参考深度有效性检查保留。深度回投使用矫正后针孔坐标，先验掩码查询使用对应原图坐标；有畸变时用标准相机投影映射回原图。有效匹配点仍仅按 $e_{3D}>0.08\mathrm m$ 检测，不除以时间差。

**未知目标与深度生长门控**：16×12 网格、每格有效点数≥3、异常比例>50%、8邻域聚类、覆盖非先验语义实例严格> `Dynamic.UnknownInstanceMergeRatio=0.30` 则并入（相等不合并）的规则保留。深度生长仅在 `EnableDepthRegionGrow=1` 且
$$\Delta\theta_{c,r}\le\texttt{Dynamic.MaxGrowRotDeg}=4.0^\circ\quad\land\quad\rho_{\rm PnP}\ge0.50$$
时执行；否则仅保留网格聚类与语义实例合并。固定深度基准仍为每个种子网格异常点深度中位数 $d_{\rm seed}$，8邻域降采样步长仍为4原图像素，严格深度带与半径仍为
$$|D_c(p)-d_{\rm seed}|<0.15\mathrm m,\qquad\|p-p_{\rm seed}\|_2\le80\text{ 原图像素}.$$
种子网格中心和深度基准固定；有效深度、先验动态掩码屏障、最近邻采样、最终统一5×5膨胀均不变。`RefFrameStride=1` 表示仅选择上一帧，但仍执行本版有符号解遮挡及置信门控，不再声称与补丁前完整算法逐帧等价。

**未知掩码全局熔断**：完成网格聚类、深度生长与非先验实例合并之后、合并最终掩码及统一膨胀之前，计算
$$r_{unk}=\operatorname{countNonZero}(M_{unknown})/(W H).$$
若严格大于 `Dynamic.MaxUnknownMaskRatio=0.35`，清空未知掩码，记录 `unknown_mask_guard_triggered=1`、熔断前面积与比例，最终掩码回退到完整先验动态并集（撤销本帧先验恢复及其计数），杜绝熔断时丢失先验保护；否则保留未知掩码及原有恢复结果。0.35边界保留，最后仍统一5×5膨胀。生长原始面积单独记录，熔断后的实际生长贡献为0。两处非先验实例整块合并均使用同一严格>0.30边界，不改动M4。

### 2.3 同参考帧的置信门控静止先验目标恢复

恢复必须同时满足 `EnableStaticRecovery=1`、粗位姿有效、参考帧龄 `ref_age >= Dynamic.MinRecRefAge=4`、
$$\Delta\theta_{c,r}\le\texttt{Dynamic.MaxRecRotDeg}=3.0^\circ,\qquad\rho_{\rm PnP}\ge0.60.$$
参考帧龄1–3时即使残差中位数小于0.03m也禁止恢复；帧龄4包含相等边界，stride=1默认不恢复。任一门控失败，或未知掩码熔断，当帧所有先验动态实例保留，不进行静止恢复。通过门控后，对实例 $M_i$ 收集当前与同一参考帧 $r$ 间、当前像素在实例内的有效匹配点 $\mathcal P_i$，仍严格要求
$$|\mathcal P_i|\ge8\quad\land\quad\operatorname{median}_{k\in\mathcal P_i}e_{3D}^{(k)}<0.03\mathrm m.$$
偶数样本取中间两值均值；不得混用不同参考帧的残差。满足时从最终先验动态并集中移除此实例并恢复特征，否则保留。角度和内点率门控包含相等边界；3D/深度/恢复物理阈值及全部 M4 补偿参数均不改变。多帧及置信门控降低误恢复风险，但不保证所有慢速运动均可区分，结论仍以两阶段实测为准。

### 2.4 动态遮挡率与自适应 FAST 补偿（前端护航、后端隔离）

1. **遮挡率与分层触发**：
   $$r_{\mathrm{occ}}=\frac{\operatorname{countNonZero}(\texttt{mFinalDynMask})}{W H}.$$
   $$\mathrm{trigger}=\mathrm{enabled}\land r_{\mathrm{occ}}\le r_{\max}\land\big[N_{\mathrm{static}}<N_{\min}\lor(r_{\mathrm{occ}}>\theta_{\mathrm{occ}}\land N_{\mathrm{static}}<N_{\mathrm{occ}})\big].$$
   默认 `EnableOcclusionComp=0`、`MaxCompOcclusionRatio=0.75`、`MinStaticFeatures=250`、`OcclusionRatioTh=0.35`、`OccTriggerStaticTh=350`。静态点数取动态过滤后、追加前的原生静态候选数；极端遮挡交由原生重定位处理。
2. **FAST 阈值与预算**：
   $$\mathrm{th}_{\mathrm{ini}}'=\max(12,\lfloor\mathrm{iniThFAST}(1-r_{\mathrm{occ}})\rfloor),\quad\mathrm{th}_{\min}'=\max(7,\lfloor\mathrm{minThFAST}(1-r_{\mathrm{occ}})\rfloor).$$
   `CompTargetStatic=380`，仅追加至多 $\max(0,380-N_{\mathrm{static}})$ 个点；仅在金字塔 level 0、1 四叉树均匀分配高响应点，正常提取参数不变，未触发不额外提取。
3. **掩码和深度连续性**：对 $\sim\texttt{mFinalDynMask}$ 在原图固定腐蚀 `CompMaskMargin=14` 像素，无遮挡率清零边距例外。候选中心（包括深度截断取整及掩码四舍五入像素）必须安全。深度为已除以 5000 的米制注册深度，中心有限且在 $[0.2,6.0]\mathrm m$；中心 5×5 邻域至少 20/25 个有限有效深度，且
   $$\max D_{\mathrm{valid}}-\min D_{\mathrm{valid}}\le0.15\mathrm m.$$
   不足有效样本或深度跳变的点在四叉树分配之前剔除。
4. **前端与 LocalBA 观测降权**：`Frame.mnOrigN` 及其复制到 KeyFrame 的同名边界记录追加前原生点总数；$i\ge\texttt{mnOrigN}$ 为补偿点。`CompInfoWeight=0.5` 同步传入 KeyFrame，PoseOptimization 和 LocalBundleAdjustment 的单目/立体/右目观测统一使用
   $$\Omega_i'=\begin{cases}\Omega_i&i<\texttt{mnOrigN},\\w_{\mathrm{comp}}\Omega_i&i\ge\texttt{mnOrigN}.\end{cases}$$
5. **永久地图隔离**：补偿点仅允许匹配、重观测已有的永久静态 MapPoint；禁止 UpdateLastFrame 为补偿索引创建临时 VO MapPoint，禁止补偿点创建新的永久 MapPoint（含 RGB-D 初始化及 CreateNewKeyFrame），KeyFrame BoW 排除所有补偿描述子并保留原始索引。已有永久点的补偿观测进入 LocalBA 时按上一式降权。M4 补偿规则不变；M3 的自适应参考与解遮挡修订见第 2.2~2.3 节。

---

## 三、 Phase 3（后端：物体级椭球建图、g2o 优化与拓扑回环）核心公式

### 3.1 掩码点云 PCA/OBB 3D 椭球初始化

给定静态物体掩码内经去离群点滤波后的世界系点云 $\{X_i\}_{i=1}^N \subset \mathbb{R}^3$：

1. **初始中心**：
   $$t = \frac{1}{N} \sum_{i=1}^N X_i$$
2. **协方差矩阵与特征分解**：
   $$\Sigma = \frac{1}{N-1} \sum_{i=1}^N (X_i - t)(X_i - t)^T = V \Lambda V^T$$
   * **右手系强制校验（防镜像翻转）**：若 $\det(V) < 0$，将 $V$ 的最后一列取反，得旋转矩阵 $R = V \in SO(3)$。
3. **半轴尺度估计**：将点云投影至局部主轴系 $Y_i = R^T (X_i - t)$，取各轴 $[5\%, 95\%]$ 分位数（抑制边缘深度飞点）计算半轴：
   $$s_k = \max\!\left(0.05,\; \frac{q_{0.95}(Y^{(k)}) - q_{0.05}(Y^{(k)})}{2}\right), \quad k \in \{x, y, z\}$$

### 3.2 多线索物体数据关联

新观测物体 $O_{\text{new}}$ 与地图中已有同类别（$c_{\text{new}} = c_j$）椭球 $O_j$ 关联需满足以下联合判据：

1. **3D 中心马氏距离**：
   $$d_M = \sqrt{(t_{\text{new}} - t_j)^T \Sigma_j^{-1} (t_{\text{new}} - t_j)} < \tau_M \quad (\text{默认 } \tau_M = 3.0)$$
   其中 $\Sigma_j = R_j \operatorname{diag}(s_{j,x}^2, s_{j,y}^2, s_{j,z}^2) R_j^T$ 为椭球几何协方差近似。
2. **共享静态 ORB 地图点检验**：若两者内部包含的静态 `MapPoint` 交集数量 $\ge 5$（或重合率 $> 0.25$），优先直接判定为同一地标并合并。

### 3.3 对偶二次曲面构造与 2D 外接框解析投影

1. **世界系对偶矩阵构造**：
   $$Q_0^* = \operatorname{diag}(s_x^2,\; s_y^2,\; s_z^2,\; -1), \quad Z = \begin{bmatrix} R & t \\ 0^T & 1 \end{bmatrix}, \quad Q^* = Z Q_0^* Z^T$$
2. **2D 对偶椭圆投影**：
   $$C^* = P Q^* P^T = \begin{bmatrix} c_{11} & c_{12} & c_{13} \\ c_{12} & c_{22} & c_{23} \\ c_{13} & c_{23} & c_{33} \end{bmatrix}$$
3. **2D 外接矩形框解析解**：
   $$\Delta_u = c_{13}^2 - c_{11} c_{33}, \quad \Delta_v = c_{23}^2 - c_{22} c_{33}$$
   $$u_{\min}, u_{\max} = \frac{c_{13} \pm \sqrt{\Delta_u}}{c_{33}}, \quad v_{\min}, v_{\max} = \frac{c_{23} \pm \sqrt{\Delta_v}}{c_{33}}$$
   * **数值安全保护（防 NaN 崩溃）**：计算前必须校验相机光心在椭球外部、椭球中心在相机前方（$Z_c > 0.1\text{m}$）、$|c_{33}| > 10^{-8}$ 且 $\Delta_u > 0, \Delta_v > 0$；若不满足则将该边置为无效（`setLevel(1)`）。

### 3.4 g2o 顶点增量更新与二元边残差

1. **椭球顶点 `VertexEllipsoid`（9 维增量 $\delta = [\delta t, \delta \phi, \delta s]^T$）的 `oplusImpl` 更新规则**：
   $$t \leftarrow t + \delta t, \qquad R \leftarrow R \cdot \exp([\delta \phi]_\times), \qquad s_k \leftarrow \operatorname{clamp}\!\left(s_k \cdot \exp(\delta s_k),\; 0.05,\; 5.0\right)$$
2. **二元边 `EdgeSE3EllipsoidProj` 的 4 维残差与鲁棒核**：
   $$e = b_{\text{obs}} - \hat{b} \in \mathbb{R}^4$$
   * 信息矩阵：$\Omega = w_{\text{obj}} \cdot \text{conf} \cdot \operatorname{diag}\!\left(\frac{1}{w_b^2}, \frac{1}{h_b^2}, \frac{1}{w_b^2}, \frac{1}{h_b^2}\right)$（$w_b, h_b$ 为实测框宽高，用于消除大物体与小物体的像素尺度偏差；$w_{\text{obj}}$ 为 YAML 可调权重）。
   * 必须挂载 `g2o::RobustKernelHuber`，并直接使用 g2o 内置数值求导（不手写解析雅可比）。
3. **动态遮挡感知观测筛选（加边前置条件）**：
   * 实测静态物体框 $b_{\text{obs}}$ 与 `mFinalDynMask` 的覆盖率 $\frac{|b_{\text{obs}} \cap \texttt{mFinalDynMask}|}{|b_{\text{obs}}|} > 0.15$ 时，**跳过加边**。
   * 实测框四条边距离图像边界 $< 10\text{px}$（被截断）时，**跳过加边**。

### 3.5 静态物体 3D 空间拓扑图与回环相似度打分

对查询关键帧局部共视图与候选关键帧局部共视图分别构建无向拓扑图 $G_q = (V_q, E_q)$ 和 $G_c = (V_c, E_c)$：

1. **边属性（旋转平移不变）**：当 $\|t_i - t_j\|_2 < 4.0\text{m}$ 时连边，边权为 $d_{ij} = \|t_i - t_j\|_2$。
2. **一致匹配对判定**：节点对 $(v_i, v'_k)$ 与 $(v_j, v'_l)$ 需同时满足类别一致（$c_i = c'_k, c_j = c'_l$）与边长一致：
   $$\left| d(v_i, v_j) - d(v'_k, v'_l) \right| < \tau_d \quad (\text{默认 } \tau_d = 0.25\text{m})$$
3. **拓扑相似度得分与放行判据**：求得两图间最大一致团匹配节点集合 $M$，计算：
   $$S_{\text{topo}} = \frac{|M|}{\min(|V_q|, |V_c|)}$$
   当 $|M| \ge 3$ **且** $S_{\text{topo}} \ge \tau_{\text{topo}}$（默认 $0.5$）时，判定拓扑回环验证通过。

---

## 四、 强制执行的 4 项数学单元测试（Agent 写完模块后必须跑通）

Coding Agent 必须为上述核心数学模块编写轻量单元测试，全部通过后再集成进 ORB-SLAM3 主线程：

1. **Test 1（Phase 2 位姿方向校验）**：构造 $T_{cw} = T_{lw} = I_4$ 以及 $T_{cw}$ 沿 $Z$ 轴平移 $+0.5\text{m}$ 的合成点云，断言静止背景点的 $e_{3D} < 10^{-5}\text{m}$、$e_{\text{depth}} < 10^{-5}\text{m}$；若人为移动某点 $0.2\text{m}$，断言被正确检出为异常点。
   **Test 1 扩展（修订 M3）**：在平稳旋转未超阈值的合成场景，对 stride=1/5 分别验证历史索引 $r=\max(0,t-s)$、预热与重置；每帧人为移动 0.02m 的点在单帧不超过 0.08m、5 帧累计 0.10m 时正确异常；每帧移动 0.01m 的先验动态实例，单帧因最小帧龄门控禁止恢复，5 帧累计 0.05m 时因残差不得恢复；静止实例在 stride=5 下仍可恢复。增加真正图像/LK/PnP 管线测试，及深度区域生长的 0.15m 严格边界、无效深度、固定基准、最大半径和先验掩码边界测试。v2.1另外验证缓存位姿旋转/平移双门控，平移>0.12m时收缩且不多做PnP，实测退化最多一次相邻帧回退；未知占比0.22/0.35保留、>0.35熔断且恢复先验保护；实例合并严格>0.30边界；v2.2验证首次PnP内点率0.55不回退、0.35回退，30个内点/4度/0.18m相等边界，帧龄1/3禁止恢复而4/5可恢复；+2.5m解遮挡与参考先验掩码内投影不异常、-2.5m前景入侵异常；高旋转/低PnP内点率下生长和恢复门控，以及阈值相等边界。

2. **Test 2（Phase 3 PCA 右手系校验）**：随机生成 100 组不同朝向的 3D 盒状点云做 PCA 初始化，断言所有输出旋转矩阵满足 $\|R^T R - I_3\|_F < 10^{-5}$ 且 $\det(R) = +1.0$。
3. **Test 3（Phase 3 对偶椭球解析投影校验）**：设 $T_{cw} = I_4$，$f_x = f_y = 500, c_x = 320, c_y = 240$，在 $(0, 0, 2.0\text{m})$ 放置半径 $s = [0.5, 0.5, 0.5]^T$ 的正球体，断言投影框中心严格为 $(320, 240)$，且精确解析半宽等于 $f_x \cdot \frac{r}{\sqrt{Z^2 - r^2}} = 500 \cdot \frac{0.5}{\sqrt{3.75}} \approx 129.10\text{px}$。
4. **Test 4（Phase 3 拓扑图刚体不变性校验）**：构造包含 5 个物体的 3D 拓扑图 $G_q$，对其施加任意随机刚体变换 $T \in SE(3)$ 加上 $0.05\text{m}$ 高斯噪声得到 $G_c$，断言最大一致团匹配数 $|M| = 5$ 且 $S_{\text{topo}} = 1.0$。