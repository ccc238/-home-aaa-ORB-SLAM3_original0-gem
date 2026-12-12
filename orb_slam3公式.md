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
| $T_{c,r} = T_{cw} T_{rw}^{-1}$ | $4 \times 4$ ($SE(3)$) | 参考帧相机系 $R \to$ 当前相机系 $C$；$r=\max(0,t-s)$，$s=$ `Dynamic.RefFrameStride`（默认 5）；$s=1$ 时 $r=l$，退化为原单帧方向 |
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

### 2.2 多帧参考基线、3D 运动残差与深度一致性残差

帧索引 $t$ 指本次连续 RGB-D 输入段中的帧号。令 $s=$ `Dynamic.RefFrameStride`（正整数，默认 **5**），参考帧为：
$$r=\max(0,t-s),\qquad T_{c,r}=T_{cw}T_{rw}^{-1}=[R_{c,r}\mid t_{c,r}]$$
历史缓冲保留最近 $s$ 帧，当前帧入队前取最旧帧作为参考；不足 $s$ 帧时参考第 0 帧，首帧自身不计算运动残差。相邻输入时间戳不递增、间隔超过 0.5s、图像尺寸改变或地图重置时清空缓冲并重新编号。参考基线按帧索引确定，不按墙钟耗时或 GT 决定。默认 30Hz 下约为 $5/30\simeq0.167$s，真实时间差须记录。

粗位姿仅使用当前及参考帧先验动态掩码之外的候选匹配点。参考相机系 3D 点到当前像素的 PnP 直接输出 $T_{c,r}$，不得把相邻帧的恒速变换直接当作跨 $s$ 帧的变换。第 2.1 节反投影保持不变；其回投公式中的 $l$ 统一替换为 $r$：
$$P_{r,\mathrm{proj}}=R_{c,r}^{T}(P_c-t_{c,r}),\quad u_{\mathrm{proj}}=f_xX_p/z_{\mathrm{proj}}+c_x,\quad v_{\mathrm{proj}}=f_yY_p/z_{\mathrm{proj}}+c_y$$

对当前帧与参考帧的有效光流匹配对 $(p_r,p_c)$（两者深度均在 $[0.2,6.0]$ 米）与未匹配当前点分别计算：

1. **3D 场景流运动残差**：
   $$e_{3D}=\|P_c-(R_{c,r}P_r+t_{c,r})\|_2$$
2. **重投影深度一致性残差**（正投影深度、图像内、参考深度有效）：
   $$e_{\mathrm{depth}}=|z_{\mathrm{proj}}-D_r(u_{\mathrm{proj}},v_{\mathrm{proj}})|$$
3. **几何异常**：$e_{3D}>0.08\mathrm{m}$ **或** $e_{\mathrm{depth}}>0.10\mathrm{m}$，严格大于；不除以时间差，物理阈值不变。

**未知目标的深度连续性补全**：保留 16×12 网格、有效点数 ≥3、异常比例 >50%、8 邻域种子聚类及覆盖非先验语义掩码 >30% 时并入完整实例的规则。对每个种子网格内具有有效当前深度的异常点，计算固定基准
$$d_{\mathrm{seed}}=\operatorname{median}\{D_c(p_k):p_k\text{ 为该网格异常点}\}.$$
在原始注册深度图的降采样网格上进行 8 邻域局部生长，默认采样步长 `Dynamic.DepthGrowDownsample: 4` 原图像素。候选深度须有效并严格满足
$$|D_c(p)-d_{\mathrm{seed}}|<0.15\mathrm{m},\qquad \|p-p_{\mathrm{seed}}\|_2\le R_{\max}.$$
`Dynamic.DepthGrowMaxRadius` 默认 **80 原图像素**；$p_{\mathrm{seed}}$ 是该种子网格中心，固定深度基准与固定半径不随生长链条漂移。仅从种子内满足深度条件的异常采样点启动；无效深度、先验动态掩码和半径外区域禁止穿越。降采样使用最近邻，避免插值制造有效深度。补全区域与种子区域、符合重叠条件的完整语义实例取并集，最后统一 5×5 膨胀。`Dynamic.EnableDepthRegionGrow` 默认开启，可关闭以复现旧网格行为；`s=1` 时参考/位姿/残差/恢复与原单帧实现完全一致，同时关闭区域生长即可复现完整旧算法。

### 2.3 基于同一多帧基线的静止先验动态目标恢复

对每个先验动态实例 $M_i$，收集当前帧与**同一参考帧 $r$**之间、当前像素在 $M_i$ 内的有效匹配点集 $\mathcal P_i$：
$$|\mathcal P_i|\ge8\quad\text{且}\quad\operatorname{median}_{k\in\mathcal P_i}e_{3D}^{(k)}<0.03\mathrm m.$$
满足时从最终先验动态并集中移除此实例，恢复其内部特征；否则保留。偶数个样本取中间两项均值。不得用相邻帧的残差替代参考帧残差，不得放宽阈值或采用不同参考帧。

5 帧基线提高慢速运动可观测性，但**不保证所有慢速运动都超过固定阈值**：仍可能存在累计位移低于 0.03m、匹配失败或深度无效的情况，验收以实测为准，不把“彻底避免误恢复”作为未经测试的结论。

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
5. **永久地图隔离**：补偿点仅允许匹配、重观测已有的永久静态 MapPoint；禁止 UpdateLastFrame 为补偿索引创建临时 VO MapPoint，禁止补偿点创建新的永久 MapPoint（含 RGB-D 初始化及 CreateNewKeyFrame），KeyFrame BoW 排除所有补偿描述子并保留原始索引。已有永久点的补偿观测进入 LocalBA 时按上一式降权。M3 坐标变换、残差、stride=5、深度生长及阈值均不变。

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
   **Test 1 扩展（修订 M3）**：对 stride=1/5 分别验证历史索引 $r=\max(0,t-s)$、预热与重置；每帧人为移动 0.02m 的点在单帧不超过 0.08m、5 帧累计 0.10m 时正确异常；每帧移动 0.01m 的先验动态实例，单帧可恢复但 5 帧累计 0.05m 时不得恢复；静止实例在 stride=5 下仍可恢复。增加真正图像/LK/PnP 管线测试，及深度区域生长的 0.15m 严格边界、无效深度、固定基准、最大半径和先验掩码边界测试。stride=1 且生长关闭须与旧实现逐帧等价。

2. **Test 2（Phase 3 PCA 右手系校验）**：随机生成 100 组不同朝向的 3D 盒状点云做 PCA 初始化，断言所有输出旋转矩阵满足 $\|R^T R - I_3\|_F < 10^{-5}$ 且 $\det(R) = +1.0$。
3. **Test 3（Phase 3 对偶椭球解析投影校验）**：设 $T_{cw} = I_4$，$f_x = f_y = 500, c_x = 320, c_y = 240$，在 $(0, 0, 2.0\text{m})$ 放置半径 $s = [0.5, 0.5, 0.5]^T$ 的正球体，断言投影框中心严格为 $(320, 240)$，且精确解析半宽等于 $f_x \cdot \frac{r}{\sqrt{Z^2 - r^2}} = 500 \cdot \frac{0.5}{\sqrt{3.75}} \approx 129.10\text{px}$。
4. **Test 4（Phase 3 拓扑图刚体不变性校验）**：构造包含 5 个物体的 3D 拓扑图 $G_q$，对其施加任意随机刚体变换 $T \in SE(3)$ 加上 $0.05\text{m}$ 高斯噪声得到 $G_c$，断言最大一致团匹配数 $|M| = 5$ 且 $S_{\text{topo}} = 1.0$。