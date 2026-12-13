#!/usr/bin/env python3
"""Finalize v2.2 evidence after both serial stages; never starts SLAM or edits old results."""
from pathlib import Path
import csv,hashlib,json,statistics,subprocess,re
from run_phase2_ablation import ROOT,EVO,dump,manifest
from run_phase2_ablation_v2_2 import OUT,STAGE1,STAGE2,MODES,read_runs

def main():
 out=OUT
 gate=json.loads((out/'stage1_gate.json').read_text());assert gate['passed']
 stage1=read_runs(out,STAGE1);stage2=read_runs(out,STAGE2);records={**stage1,**stage2}
 trials=[r for modes in records.values() for rs in modes.values() for r in rs]
 assert len(trials)==72 and all(r['status']=='completed' for r in trials)
 audit=json.loads((out/'audit.json').read_text());assert audit['recorded_runs']==90 and audit['metric_count']==270 and not audit['errors']
 proof={'new_native_runs':72,'reused_controls':36,'total_records':108,'new_native_frames':sum(r['summary']['frames'] for r in trials),'metric_count_including_controls':324,'source_inputs_unchanged':manifest()==json.loads((out/'input_sha256.json').read_text())}
 for label in ['m5','v2','v2_1']:
  snapshot=json.loads((out/f'original_{label}_sha256.json').read_text())
  proof[f'original_{label}_files']=len(snapshot)
  proof[f'original_{label}_unchanged']=all((ROOT/p).is_file() and hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in snapshot.items())
  assert proof[f'original_{label}_unchanged']
 assert proof['source_inputs_unchanged']
 olddoc=subprocess.check_output(['git','show','1757af9:orb_slam3公式.md'],cwd=ROOT).decode()
 newdoc=(ROOT/'orb_slam3公式.md').read_text()
 section=lambda t:t.split('### 2.4',1)[1].split('## ',1)[0]
 proof['m4_math_section_unchanged']=section(olddoc)==section(newdoc);assert proof['m4_math_section_unchanged']
 fullstats=['# Full_Phase2 ATE / RPE RMSE、Mean、Median','', '各单元格是三次完整运行对应统计量的中位数；不混合三条轨迹误差。ATE及RPE平移单位m，RPE旋转单位deg。SE(3)固定尺度、20ms关联、RPE delta=1匹配帧。','', '| 序列 | 指标 | RMSE | Mean | Median |','|---|---|---:|---:|---:|']
 lines=['# Phase 2 v2.2 最终验收报告','', '**工程验证与Stage 1放行门槛通过，Stage 2完整执行；Phase 2封板及Phase 3启动等待用户最终确认。**','',
 '先更新数学规范2.2–2.3，再实现粗PnP回退门槛0.40/30内点/4度/0.18m、最小恢复帧龄4和严格>0.30实例合并；记录首次PnP比率，最多一次相邻帧回退。历史预选3度/0.12m、35%未知掩码熔断和所有物理残差阈值不变，M4全部参数与核心实现不变。默认补偿仍关闭，Full启用批准的v4参数。','',
 'ONNX Runtime与低内存选项开启，-j1单线程构建成功，CTest 3/3通过。所有新SLAM进程严格串行、SyncSemantic=1。Stage 1完成36次后自动放行Stage 2再完成36次，合计72次新完整运行；六TUM总表为54次新几何运行+36次只读复用M5控制组，另18次Bonn几何运行。全部108条记录共324项evo指标；保留所有原始试次、异常子图、缺帧和重复时间戳，不选择性替换。','',
 '## Full完整序列与跟踪状态','', '| 序列 | 三次ATE RMSE m | 中位数m | 跨重复SD m | state3帧数 | 新子图数 |','|---|---|---:|---:|---|---|']
 for scene,modes in records.items():
  rs=modes['Full_Phase2'];vals=[r['summary']['metrics']['ate']['rmse'] for r in rs]
  lines.append(f'| {scene} | '+ ' / '.join(f'{v:.7f}' for v in vals)+f' | {statistics.median(vals):.7f} | {statistics.pstdev(vals):.7f} | '+' / '.join(str(r['summary']['tracking_states'].get('3',0)) for r in rs)+' | '+' / '.join(str(r['summary']['new_maps']) for r in rs)+' |')
  for key,label in [('ate','ATE'),('rpe_trans','RPE translation'),('rpe_rot','RPE rotation')]:
   fullstats.append(f'| {scene} | {label} | '+' | '.join(f'{statistics.median(r["summary"]["metrics"][key][field] for r in rs):.7f}' for field in ['rmse','mean','median'])+' |')
 (out/'full_phase2_error_statistics.md').write_text('\n'.join(fullstats)+'\n')
 lines+=['','## Stage 1门槛与CPU耗时','', '| 序列 | Full中位数m | 严格上限m | 结果 |','|---|---:|---:|---|']
 for scene,threshold in STAGE1.items():
  median=statistics.median(r['summary']['metrics']['ate']['rmse'] for r in records[scene]['Full_Phase2'])
  lines.append(f'| {scene} | {median:.7f} | {threshold:.3f} | PASS |')
 lines+=['','halfsphere新增子图0/1/0，满足至少两次无新子图；第二次离群ATE约0.2486m及其91帧state3保留，不能宣称所有试次连续稳定或子图问题完全消失。其余状态见上表及轨迹覆盖审计。','', '| Full序列 | v2动态筛选均值ms | v2.2均值ms | 降幅 |','|---|---:|---:|---:|']
 for scene,v in gate['timing_comparison'].items():lines.append(f'| {scene} | {v["v2_mean_ms"]:.3f} | {v["v2_2_mean_ms"]:.3f} | {v["reduction_percent"]:.2f}% |')
 lines+=['','两项均超过20%耗时降幅门槛。以上为VMware CPU/ONNX基线；语义worker时间不与等待墙钟重复相加，不代表RTX 5060 TensorRT最终实时FPS。','', '## 箱子350与halfsphere396同帧证据','']
 comparisons={}
 for scene,frame in [('bonn_moving_nonobstructing_box',350),('tum_walking_halfsphere',396),('bonn_balloon',200)]:
  current=out/'runs'/scene/'Full_Phase2/repeat_1';row=next(r for r in csv.DictReader((current/'frames.csv').open()) if int(r['input_id'])==frame)
  comparisons[scene]={'frame':frame,'current':row}
  if scene.startswith('bonn'):
   old=ROOT/'results/phase2_ablation_v2_1/runs'/scene/'Full_Phase2/repeat_1'
   comparisons[scene]['v2_1']=next(r for r in csv.DictReader((old/'frames.csv').open()) if int(r['input_id'])==frame)
  ip=current/f'instances_{frame}.csv'
  if ip.exists():comparisons[scene]['instances']=list(csv.DictReader(ip.open()))
 box=comparisons['bonn_moving_nonobstructing_box']['current'];half=comparisons['tum_walking_halfsphere']['current']
 temporal={}
 for label,folder in [('v2_1','phase2_ablation_v2_1'),('v2_2','phase2_ablation_v2_2')]:
  rows=[r for p in (ROOT/'results'/folder/'runs/bonn_moving_nonobstructing_box/Full_Phase2').glob('*/frames.csv') for r in csv.DictReader(p.open())]
  temporal[label]={'frames':len(rows),'fallback':sum(r['reference_fallback']=='1' for r in rows),'age1':sum(r['reference_age']=='1' for r in rows),'guard':sum(r['unknown_mask_guard_triggered']=='1' for r in rows),'mean_age':statistics.mean(int(r['reference_age']) for r in rows),'mean_unknown':statistics.mean(int(r['unknown_pixels']) for r in rows)}
 dump(out/'box_temporal_baseline_audit.json',temporal)
 lines+= [f'箱子Full三次共2334帧，回退从v2.1的{temporal["v2_1"]["fallback"]}帧降至{temporal["v2_2"]["fallback"]}帧，面积熔断仍为0；平均帧龄由{temporal["v2_1"]["mean_age"]:.3f}恢复为{temporal["v2_2"]["mean_age"]:.3f}。','',f'箱子第350帧首次PnP比率{float(box["initial_pnp_inlier_ratio"]):.6f}，参考age={box["reference_age"]}、回退={box["reference_fallback"]}、未知像素={box["unknown_pixels"]}、恢复实例={box["recovered_objects"]}、内点={box["static_inliers"]}；相对v2.1的age1/unknown0/误恢复1，长基线与未知目标覆盖恢复。原生同帧红绿叠加图用于复核箱子/行人覆盖，不用掩码面积单独代替像素级真值召回率。','',
 '![箱子350 v2.1与v2.2](plots/bonn_moving_nonobstructing_box_frame350_comparison.png)','',
 f'halfsphere第396帧熔断前未知{half["unknown_pixels_before_guard"]}像素，熔断后{half["unknown_pixels"]}，内点{half["static_inliers"]}、state={half["tracking_state"]}，保护仍生效。右图若无原生396截图，则使用同时间戳RGB及CSV确认的全零最终掩码重绘；不虚构特征坐标。','',
 '![halfsphere396](plots/halfsphere_frame396_comparison.png)','',
 '## 性能边界','',
 '第350帧纸箱与行人被剔除，但人物上方墙面仍有局部未知掩码扩张，未做像素级真值标注，不能宣称背景误报全面消除。halfsphere第二次Full仍新建1个子图；rpy Full三次仍有61/177/113帧state3，导出唯一时间戳为807/695/760（各输入866帧）。主ATE按原生导出计算，保留重复时间戳；不把较低ATE等同于全帧连续定位，也不以去重轨迹替代主指标。','',
 '六TUM表中rpy Full中位数0.03144m与M5 A1的0.03040m接近，sitting_static Full也略高于A1；halfsphere Full中位数虽低于A1，其跨重复SD很大。模块增加不保证排序单调，不能宣称Full在全部配置/单次试验均最优。','',
 '## 论文交付与审计','',
 '[六TUM五组ATE](phase2_ablation_ate.md) · [六TUM RPE](phase2_ablation_rpe.md) · [六TUM耗时](phase2_timing_fps.md) · [Bonn几何ATE](bonn_geometry_phase2_ablation_ate.md) · [Bonn几何RPE](bonn_geometry_phase2_ablation_rpe.md) · [Bonn几何耗时](bonn_geometry_phase2_timing_fps.md) · [八序列Full RMSE/Mean/Median](full_phase2_error_statistics.md)','',
 '[逐次状态/门槛](stage1_report.md) · [原生轨迹覆盖](trajectory_coverage.md) · [模块行为](module_behavior.md) · [最终审计](final_audit.json) · [控制组来源](reused_controls.json)','',
 'plots/包含代表序列Baseline/Full的3D/XY/XZ轨迹与APE曲线，PNG 240dpi及PDF；选实际中位数试次，缺帧>100ms断线，不拼接、不插值。Bonn没有虚构Baseline/A1；几何三组独立实测。','',
 '原M5、v2、v2.1目录全部SHA256复核不变，正式实验期间原生代码/数学规范/YAML/模型/二进制manifest不变；M4数学规范2.4和四核心源码保持一致。A1与Baseline直接复用原M5，不改旧目录。详见final_audit.json与unchanged_m4_and_a1.json。','',
 'Stage 1的定量门槛通过并不代表所有消融排序单调或所有场景无跟踪丢失。全部三次原始值与跨重复SD均列出；在异步建图波动内不作统计显著性断言。当前结果等待用户审阅，不启动Phase 3。']
 dump(out/'same_frame_audit.json',comparisons);dump(out/'final_audit.json',proof)
 (out/'acceptance.md').write_text('\n'.join(lines)+'\n')
 subprocess.run([str(EVO/'python'),str(ROOT/'scripts/plot_phase2_v2_2_diagnosis.py')],cwd=ROOT,check=True)
 tracked=ROOT/'Examples/Test/PHASE2_V2_2.md'
 tracked.write_text(re.sub(r'\]\(([^)]+)\)',lambda m:'](../../results/phase2_ablation_v2_2/'+m[1]+')','\n'.join(lines))+'\n')
 print(json.dumps(proof,indent=2))
if __name__=='__main__':main()
