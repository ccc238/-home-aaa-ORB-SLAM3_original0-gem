# Phase 2 v2.2 最终验收报告

**工程验证与Stage 1放行门槛通过，Stage 2完整执行；Phase 2封板及Phase 3启动等待用户最终确认。**

先更新数学规范2.2–2.3，再实现粗PnP回退门槛0.40/30内点/4度/0.18m、最小恢复帧龄4和严格>0.30实例合并；记录首次PnP比率，最多一次相邻帧回退。历史预选3度/0.12m、35%未知掩码熔断和所有物理残差阈值不变，M4全部参数与核心实现不变。默认补偿仍关闭，Full启用批准的v4参数。

ONNX Runtime与低内存选项开启，-j1单线程构建成功，CTest 3/3通过。所有新SLAM进程严格串行、SyncSemantic=1。Stage 1完成36次后自动放行Stage 2再完成36次，合计72次新完整运行；六TUM总表为54次新几何运行+36次只读复用M5控制组，另18次Bonn几何运行。全部108条记录共324项evo指标；保留所有原始试次、异常子图、缺帧和重复时间戳，不选择性替换。

## Full完整序列与跟踪状态

| 序列 | 三次ATE RMSE m | 中位数m | 跨重复SD m | state3帧数 | 新子图数 |
|---|---|---:|---:|---|---|
| bonn_moving_nonobstructing_box | 0.0217602 / 0.0227339 / 0.0247964 | 0.0227339 | 0.0012658 | 0 / 0 / 0 | 0 / 0 / 0 |
| bonn_balloon | 0.0285091 / 0.0269543 / 0.0280966 | 0.0280966 | 0.0006577 | 0 / 0 / 0 | 0 / 0 / 0 |
| tum_walking_halfsphere | 0.0254876 / 0.2485853 / 0.0252621 | 0.0254876 | 0.1052225 | 3 / 91 / 2 | 0 / 1 / 0 |
| tum_walking_rpy | 0.0314409 / 0.0465292 / 0.0275482 | 0.0314409 | 0.0081859 | 61 / 177 / 113 | 0 / 0 / 0 |
| tum_walking_xyz | 0.0144854 / 0.0142798 / 0.0148465 | 0.0144854 | 0.0002342 | 0 / 0 / 0 | 0 / 0 / 0 |
| tum_walking_static | 0.0093714 / 0.0080158 / 0.0082005 | 0.0082005 | 0.0006003 | 0 / 0 / 0 | 0 / 0 / 0 |
| tum_sitting_static | 0.0078161 / 0.0070408 / 0.0070786 | 0.0070786 | 0.0003569 | 0 / 0 / 0 | 0 / 0 / 0 |
| tum_sitting_xyz | 0.0091555 / 0.0095218 / 0.0091551 | 0.0091555 | 0.0001728 | 0 / 0 / 0 | 0 / 0 / 0 |

## Stage 1门槛与CPU耗时

| 序列 | Full中位数m | 严格上限m | 结果 |
|---|---:|---:|---|
| bonn_moving_nonobstructing_box | 0.0227339 | 0.030 | PASS |
| bonn_balloon | 0.0280966 | 0.032 | PASS |
| tum_walking_halfsphere | 0.0254876 | 0.035 | PASS |
| tum_walking_rpy | 0.0314409 | 0.045 | PASS |

halfsphere新增子图0/1/0，满足至少两次无新子图；第二次离群ATE约0.2486m及其91帧state3保留，不能宣称所有试次连续稳定或子图问题完全消失。其余状态见上表及轨迹覆盖审计。

| Full序列 | v2动态筛选均值ms | v2.2均值ms | 降幅 |
|---|---:|---:|---:|
| tum_walking_halfsphere | 149.726 | 80.432 | 46.28% |
| tum_walking_rpy | 189.571 | 78.492 | 58.60% |

两项均超过20%耗时降幅门槛。以上为VMware CPU/ONNX基线；语义worker时间不与等待墙钟重复相加，不代表RTX 5060 TensorRT最终实时FPS。

## 箱子350与halfsphere396同帧证据

箱子Full三次共2334帧，回退从v2.1的253帧降至20帧，面积熔断仍为0；平均帧龄由4.491恢复为4.883。

箱子第350帧首次PnP比率0.616562，参考age=5、回退=0、未知像素=52717、恢复实例=0、内点=372；相对v2.1的age1/unknown0/误恢复1，长基线与未知目标覆盖恢复。原生同帧红绿叠加图用于复核箱子/行人覆盖，不用掩码面积单独代替像素级真值召回率。

![箱子350 v2.1与v2.2](../../results/phase2_ablation_v2_2/plots/bonn_moving_nonobstructing_box_frame350_comparison.png)

halfsphere第396帧熔断前未知199960像素，熔断后0，内点336、state=2，保护仍生效。右图若无原生396截图，则使用同时间戳RGB及CSV确认的全零最终掩码重绘；不虚构特征坐标。

![halfsphere396](../../results/phase2_ablation_v2_2/plots/halfsphere_frame396_comparison.png)

## 性能边界

第350帧纸箱与行人被剔除，但人物上方墙面仍有局部未知掩码扩张，未做像素级真值标注，不能宣称背景误报全面消除。halfsphere第二次Full仍新建1个子图；rpy Full三次仍有61/177/113帧state3，导出唯一时间戳为807/695/760（各输入866帧）。主ATE按原生导出计算，保留重复时间戳；不把较低ATE等同于全帧连续定位，也不以去重轨迹替代主指标。

六TUM表中rpy Full中位数0.03144m与M5 A1的0.03040m接近，sitting_static Full也略高于A1；halfsphere Full中位数虽低于A1，其跨重复SD很大。模块增加不保证排序单调，不能宣称Full在全部配置/单次试验均最优。

## 论文交付与审计

[六TUM五组ATE](../../results/phase2_ablation_v2_2/phase2_ablation_ate.md) · [六TUM RPE](../../results/phase2_ablation_v2_2/phase2_ablation_rpe.md) · [六TUM耗时](../../results/phase2_ablation_v2_2/phase2_timing_fps.md) · [Bonn几何ATE](../../results/phase2_ablation_v2_2/bonn_geometry_phase2_ablation_ate.md) · [Bonn几何RPE](../../results/phase2_ablation_v2_2/bonn_geometry_phase2_ablation_rpe.md) · [Bonn几何耗时](../../results/phase2_ablation_v2_2/bonn_geometry_phase2_timing_fps.md) · [八序列Full RMSE/Mean/Median](../../results/phase2_ablation_v2_2/full_phase2_error_statistics.md)

[逐次状态/门槛](../../results/phase2_ablation_v2_2/stage1_report.md) · [原生轨迹覆盖](../../results/phase2_ablation_v2_2/trajectory_coverage.md) · [模块行为](../../results/phase2_ablation_v2_2/module_behavior.md) · [最终审计](../../results/phase2_ablation_v2_2/final_audit.json) · [控制组来源](../../results/phase2_ablation_v2_2/reused_controls.json)

plots/包含代表序列Baseline/Full的3D/XY/XZ轨迹与APE曲线，PNG 240dpi及PDF；选实际中位数试次，缺帧>100ms断线，不拼接、不插值。Bonn没有虚构Baseline/A1；几何三组独立实测。

原M5、v2、v2.1目录全部SHA256复核不变，正式实验期间原生代码/数学规范/YAML/模型/二进制manifest不变；M4数学规范2.4和四核心源码保持一致。A1与Baseline直接复用原M5，不改旧目录。详见final_audit.json与unchanged_m4_and_a1.json。

Stage 1的定量门槛通过并不代表所有消融排序单调或所有场景无跟踪丢失。全部三次原始值与跨重复SD均列出；在异步建图波动内不作统计显著性断言。当前结果等待用户审阅，不启动Phase 3。
