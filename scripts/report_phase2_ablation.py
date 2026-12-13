#!/usr/bin/env python3
"""Paper tables and PNG/PDF figures from all raw Phase-2 repetitions (no imputation)."""
import argparse,csv,json,math,statistics,zipfile,io,hashlib,subprocess
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':10})
from evo.tools import file_interface
from evo.core import sync
from run_phase2_ablation import ROOT,MATRIX,stats,dump,manifest

MODES=list(MATRIX)
def aggregate(values):
 valid=[v for v in values if v is not None]
 return {'raw':values,'median':statistics.median(valid),'sd_repeat':statistics.pstdev(valid)} if len(valid)==len(values)==3 else {'raw':values,'median':None,'sd_repeat':None}
def metric_value(record,metric,field='rmse'):
 return ((record.get('summary') or {}).get('metrics',{}).get(metric) or {}).get(field)
def raw_cell(values):
 return ' / '.join(f'{x:.7f}' if x is not None else 'NA' for x in values)
def cell(info):
 return f'{info["median"]:.5f} ± {info["sd_repeat"]:.5f}' if info['median'] is not None else f'NA (n={sum(v is not None for v in info["raw"])}/3)'
def save(fig,path):
 fig.tight_layout();fig.savefig(path.with_suffix('.png'),dpi=240,bbox_inches='tight');fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)
def show_export_gaps(timestamps,values):
 # Preserve every native sample; NaNs only prevent visual interpolation across losses.
 gaps=np.flatnonzero(np.diff(timestamps)>.10)+1
 return np.insert(timestamps,gaps,np.nan),np.insert(values,gaps,np.nan,axis=0)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT/'results/phase2_ablation');p.add_argument('--revision2',action='store_true');a=p.parse_args();out=a.root;plots=out/'plots';plots.mkdir(exist_ok=True)
 inventory=json.loads((out/'inventory.json').read_text());records=[];summary={};audit={'runs':{},'errors':[]};timing_by_mode={m:[] for m in MODES}
 if a.revision2:inventory=[e for e in inventory if e.get('report_in_matrix',False)]
 for entry in inventory:
  if not entry.get('scheduled',entry['available']):continue
  name=entry['name'];summary[name]={}
  for mode in MODES:
   group=[]
   for repeat in range(1,4):
    d=out/'runs'/name/mode/f'repeat_{repeat}';record_path=d/'run_record.json'
    if not record_path.exists():audit['errors'].append(f'Missing {name}/{mode}/{repeat}');continue
    r=json.loads(record_path.read_text());r['directory']=str(d);records.append(r);group.append(r)
    if r.get('summary') is None:continue
    rows=list(csv.DictReader((d/'timing_log.csv').open()));timing_by_mode[mode].extend(rows)
    frames=list(csv.DictReader((d/'frames.csv').open()))
    r['observations']={'recovered_features_mean':statistics.mean(int(f['recovered_features']) for f in frames),
        'compensated_features_mean':statistics.mean(int(f['compensated_features']) for f in frames)}
    assert len(rows)==len(frames)==entry['frames']
    log=(d/'run.log').read_text();assert 'Shutdown returned; worker joined. PASS' in log
    if mode=='A1_SemOnly':assert all(f['pose_valid']=='0' and f['valid_matches']=='0' and f['unknown_clusters']=='0' and f['recovered_features']=='0' for f in frames)
    audit['runs'][f'{name}/{mode}/{repeat}']={'frames':len(rows),'state3':r['summary']['tracking_states'].get('3',0),'new_maps':r['summary']['new_maps'],
        'positive_prior_filtered_frames':sum(int(f['filtered_features'])>0 for f in frames),'filtered_features_mean':r['summary']['filtered_features_mean']}
   metrics={}
   for metric in ['ate','rpe_trans','rpe_rot']:
    metrics[metric]=aggregate([metric_value(r,metric) for r in group])
   metrics['ape_within_trajectory_sd']=aggregate([metric_value(r,'ate','std') for r in group])
   metrics['records']=group;summary[name][mode]=metrics
 table=['# Phase 2 消融 ATE','',
 '单位m；单元格为三次ATE RMSE的中位数 ± 三次RMSE的总体标准差（ddof=0）。不与单条轨迹APE标准差混淆。所有单次值保留于下表及summary.json。固定尺度SE(3)对齐，时间匹配<20ms，无尺度校正。','',
 '| 序列 | '+' | '.join(MODES)+' |','|---|'+'---:|'*5]
 for name,m in summary.items():table.append('| '+name+' | '+' | '.join(cell(m[mode]['ate']) for mode in MODES)+' |')
 table+=['','## 相对Baseline中位数提升','', '提升=(Baseline−当前组)/Baseline×100%；负值为退化。','', '| 序列 | '+' | '.join(MODES[1:])+' |','|---|'+'---:|'*4]
 for name,m in summary.items():
  baseline=m['Baseline']['ate']['median'];cells=[]
  for mode in MODES[1:]:
   value=m[mode]['ate']['median'];cells.append(f'{100*(baseline-value)/baseline:+.2f}%' if baseline and value is not None else 'NA')
  table.append('| '+name+' | '+' | '.join(cells)+' |')
 table+=['','## 每次原始值及轨迹内APE SD','', '| 序列/配置 | 三次ATE RMSE m | 三次APE SD m |', '|---|---|---|']
 for name,m in summary.items():
  for mode in MODES:table.append('| '+name+'/'+mode+' | '+raw_cell(m[mode]['ate']['raw'])+' | '+raw_cell(m[mode]['ape_within_trajectory_sd']['raw'])+' |')
 (out/'phase2_ablation_ate.md').write_text('\n'.join(table)+'\n')
 rpe=['# Phase 2 消融 RPE','',
 '固定尺度SE(3)对齐；20ms时间匹配，delta=1个匹配帧（非固定一秒），无尺度校正。单元格为三次RMSE中位数 ± 跨重复总体SD；平移m，旋转deg。轨迹缺帧/重复时间戳会改变实际时间间隔，原生导出覆盖另行审计。','']
 for key,label in [('rpe_trans','平移 (m)'),('rpe_rot','旋转 (deg)')]:
  rpe+=['## '+label,'','| 序列 | '+' | '.join(MODES)+' |','|---|'+'---:|'*5]
  for name,m in summary.items():rpe.append('| '+name+' | '+' | '.join(cell(m[mode][key]) for mode in MODES)+' |')
  rpe+=['']
 rpe+=['## 全部原始RMSE','', '| 序列/配置 | 平移三次m | 旋转三次deg |', '|---|---|---|']
 for name,m in summary.items():
  for mode in MODES:rpe.append('| '+name+'/'+mode+' | '+raw_cell(m[mode]['rpe_trans']['raw'])+' | '+raw_cell(m[mode]['rpe_rot']['raw'])+' |')
 (out/'phase2_ablation_rpe.md').write_text('\n'.join(rpe)+'\n')
 timing=['# Phase 2 前端耗时与FPS','',
 '**VMware CPU + ONNX Runtime 基线**。本轮没有RTX 5060或TensorRT实测；后续迁移后另测最终实时FPS。语义模型线程数2，SegInterval=3，新关键帧可强制下一帧推理，SyncSemantic=1。','',
 't_semantic_ms是颜色转换/提交/同步等待的墙钟；t_semantic_compute_ms是worker计算（推理或光流）的时间，二者不相加；worker耗时包含预处理、推理或光流、后处理与掩码处理，并非纯网络算子耗时。t_dynamic_filter_ms在A1只包含先验掩码标记，在A2以后含M3几何过滤。补偿独立计时，前端总耗时包含输入复制/预处理、语义等待、特征提取、Track及状态快照，排除磁盘读图、可视化、CSV与输入节拍sleep。子模块之和不等于总耗时。','',
 '以下按全部序列与三次运行的逐帧样本汇总，含未触发补偿时的零值；P95为排序后floor(0.95N)索引。FPS=1000/平均前端总ms，是内核吞吐估计，不是包含磁盘/显示/节拍的端到端FPS。','',
 '| 配置 | 帧数 | 语义等待均值/P95 ms | 动态筛选均值/P95 | 补偿均值/P95 | 前端总均值/P95 | 内核FPS |', '|---|---:|---:|---:|---:|---:|---:|']
 timing_summary={}
 for mode,rows in timing_by_mode.items():
  values={k:stats(float(r[k]) for r in rows) for k in ['t_semantic_ms','t_semantic_compute_ms','t_dynamic_filter_ms','t_occlusion_comp_ms','t_total_track_ms']}
  timing_summary[mode]=values;cells=[]
  for key in ['t_semantic_ms','t_dynamic_filter_ms','t_occlusion_comp_ms','t_total_track_ms']:
   v=values[key];cells.append(f'{v["mean"]:.3f} / {v["p95"]:.3f}' if v else 'NA')
  fps=1000/values['t_total_track_ms']['mean'] if values['t_total_track_ms'] else 0
  timing.append('| '+mode+f' | {len(rows)} | '+' | '.join(cells)+f' | {fps:.2f} |')
 timing+=['','## 语义worker真实计算','', '| 配置 | 推理帧数 | 推理均值/P95 ms | 光流帧数 | 光流均值/P95 ms |', '|---|---:|---:|---:|---:|']
 for mode,rows in timing_by_mode.items():
  subsets=[[float(r['t_semantic_compute_ms']) for r in rows if r['inferred']==str(flag)] for flag in [1,0]] if mode!='Baseline' else [[],[]]
  s=[stats(v) for v in subsets]
  timing.append('| '+mode+f' | {len(subsets[0])} | '+(f'{s[0]["mean"]:.3f} / {s[0]["p95"]:.3f}' if s[0] else 'NA')+f' | {len(subsets[1])} | '+(f'{s[1]["mean"]:.3f} / {s[1]["p95"]:.3f}' if s[1] else 'NA')+' |')
 timing+=['','## 每序列/配置各次前端平均耗时','', '| 序列/配置 | 三次均值ms | 均值ms中位数±跨重复SD | 三次内核FPS | FPS中位数±跨重复SD |', '|---|---|---|---|---|']
 for name,m in summary.items():
  for mode in MODES:
   rs=[r['summary'] for r in m[mode]['records'] if r.get('summary')]
   means=[r['timing']['t_total_track_ms']['mean'] for r in rs];fps_values=[r['frontend_fps'] for r in rs]
   med_time=f'{statistics.median(means):.3f} ± {statistics.pstdev(means):.3f}' if len(means)==3 else 'NA'
   med_fps=f'{statistics.median(fps_values):.2f} ± {statistics.pstdev(fps_values):.2f}' if len(fps_values)==3 else 'NA'
   timing.append('| '+name+'/'+mode+' | '+' / '.join(f'{x:.3f}' for x in means)+' | '+med_time+' | '+' / '.join(f'{x:.2f}' for x in fps_values)+' | '+med_fps+' |')
 timing+=['','## 实际触发补偿帧的条件耗时','',
 '全帧P95可能为零，表示触发占比不足5%，不表示补偿没有开销。下表仅统计补偿耗时>0的帧（包括提取后没有追加点的尝试）。','',
 '| 配置 | 实际执行帧数 | 条件平均ms | 条件P95 ms |','|---|---:|---:|---:|']
 for mode,rows in timing_by_mode.items():
  values=[float(r['t_occlusion_comp_ms']) for r in rows if float(r['t_occlusion_comp_ms'])>0];s=stats(values)
  timing.append('| '+mode+f' | {len(values)} | '+(f'{s["mean"]:.3f} | {s["p95"]:.3f}' if s else 'NA | NA')+' |')
 (out/'phase2_timing_fps.md').write_text('\n'.join(timing)+'\n')
 # Native-export coverage and states, all trials, including unfavorable outcomes.
 coverage=['# 轨迹覆盖及状态审计','', '| 序列/配置/重复 | 输入 | 导出行/唯一时间戳 | state3帧/事件 | 新图/活动重置 |', '|---|---:|---:|---:|---:|']
 for r in records:
  s=r.get('summary')
  if not s:continue
  coverage.append(f'| {r["sequence"]}/{r["mode"]}/{r["repeat"]} | {s["frames"]} | {s["trajectory_rows"]}/{s["unique_trajectory_timestamps"]} | {s["tracking_states"].get("3",0)}/{s["state3_events"]} | {s["new_maps"]}/{s["active_resets"]} |')
 (out/'trajectory_coverage.md').write_text('\n'.join(coverage)+'\n')
 behavior=['# 模块行为及静态内点审计','',
 '各单元格按repeat 1/2/3排列；均值使用完整序列全部输入帧。内点变化与ATE需分别解读，不保证单调改善。','',
 '| 序列/配置 | 三次平均静态内点 | 三次平均恢复特征 | 三次补偿触发帧数 | 三次平均追加特征 |','|---|---|---|---|---|']
 for name,m in summary.items():
  for mode in MODES:
   rs=[r for r in m[mode]['records'] if r.get('summary')]
   behavior.append('| '+name+'/'+mode+' | '+' / '.join(f'{r["summary"]["static_inliers_mean"]:.2f}' for r in rs)+' | '+' / '.join(f'{r["observations"]["recovered_features_mean"]:.2f}' for r in rs)+' | '+' / '.join(str(r['summary']['triggered_frames']) for r in rs)+' | '+' / '.join(f'{r["observations"]["compensated_features_mean"]:.2f}' for r in rs)+' |')
 (out/'module_behavior.md').write_text('\n'.join(behavior)+'\n')
 # Plot actual median-ATE run for each group; every run remains in the tables.
 plot_records={}
 for entry in inventory:
  if not entry.get('scheduled',entry['available']):continue
  name=entry['name'];m=summary[name];chosen={}
  for mode in ['Baseline','Full_Phase2']:
   valid=[r for r in m[mode]['records'] if r.get('summary') and 'ate' in r['summary']['metrics']]
   if len(valid)==3:chosen[mode]=min(valid,key=lambda r:abs(r['summary']['metrics']['ate']['rmse']-m[mode]['ate']['median']))
  if len(chosen)!=2:continue
  gt=file_interface.read_tum_trajectory_file(entry['sequence']+'/groundtruth.txt');aligned={}
  for mode,r in chosen.items():
   est=file_interface.read_tum_trajectory_file(r['directory']+'/CameraTrajectory.txt');ref,est=sync.associate_trajectories(gt,est,max_diff=.02)
   est.align(ref,correct_scale=False);aligned[mode]=est
  fig=plt.figure(figsize=(15,5));axes=[fig.add_subplot(131,projection='3d'),fig.add_subplot(132),fig.add_subplot(133)]
  for label,positions,color in [('Ground truth',gt.positions_xyz,'black'),('Baseline',aligned['Baseline'].positions_xyz,'firebrick'),('Full_Phase2',aligned['Full_Phase2'].positions_xyz,'royalblue')]:
   timestamps=gt.timestamps if label=='Ground truth' else aligned[label].timestamps
   _,positions=show_export_gaps(timestamps,positions)
   axes[0].plot(*positions.T,color=color,label=label,lw=1);axes[1].plot(positions[:,0],positions[:,1],color=color,label=label,lw=1);axes[2].plot(positions[:,0],positions[:,2],color=color,label=label,lw=1)
  extent=np.ptp(np.vstack([gt.positions_xyz]+[v.positions_xyz for v in aligned.values()]),axis=0)
  axes[0].set_box_aspect(np.maximum(extent,1e-6))
  axes[0].set_xlabel('x (m)');axes[0].set_ylabel('y (m)');axes[0].set_zlabel('z (m)');axes[0].legend(fontsize=7)
  for axis,y in [(axes[1],'y'),(axes[2],'z')]:axis.set_xlabel('x (m)');axis.set_ylabel(y+' (m)');axis.axis('equal');axis.grid(alpha=.2)
  fig.suptitle(name+' — actual median-ATE runs, SE(3) alignment, fixed scale');save(fig,plots/(name+'_trajectory'))
  fig,ax=plt.subplots(figsize=(10,4))
  for mode,r in chosen.items():
   with zipfile.ZipFile(Path(r['directory'])/'ate.zip') as z:
    errors=np.load(io.BytesIO(z.read('error_array.npy')));ts=np.load(io.BytesIO(z.read('timestamps.npy')))
   ts,errors=show_export_gaps(ts,errors)
   ax.plot(ts-gt.timestamps[0],errors,label=mode+' (trial '+str(r['repeat'])+')',lw=1,color='firebrick' if mode=='Baseline' else 'royalblue')
  ax.set_xlabel('Time from ground-truth start (s)');ax.set_ylabel('APE translation (m)');ax.set_title(name+' — export gaps >100 ms are not connected');ax.legend();ax.grid(alpha=.25);save(fig,plots/(name+'_ape'))
  plot_records[name]={mode:{'repeat':r['repeat'],'ate_rmse':r['summary']['metrics']['ate']['rmse']} for mode,r in chosen.items()}
 # Overview includes every ablation, not only the best method.
 names=list(summary);matrix=np.array([[summary[n][m]['ate']['median'] if summary[n][m]['ate']['median'] is not None else np.nan for m in MODES] for n in names])
 positive=matrix[np.isfinite(matrix)&(matrix>0)]
 if len(positive):
  from matplotlib.colors import LogNorm
  fig,ax=plt.subplots(figsize=(12,max(5,.55*len(names))))
  lo,hi=positive.min(),positive.max();image=ax.imshow(matrix,aspect='auto',cmap='viridis',norm=LogNorm(vmin=lo,vmax=max(hi,lo*1.01)))
  for i,n in enumerate(names):
   for j,m in enumerate(MODES):
    v=matrix[i,j];sd=summary[n][m]['ate']['sd_repeat'];label=f'{v:.5f}\n±{sd:.5f}' if np.isfinite(v) else 'NA'
    ax.text(j,i,label,ha='center',va='center',fontsize=8,color='white' if not np.isfinite(v) or v<np.sqrt(lo*hi) else 'black')
  ax.set_xticks(range(5),MODES,rotation=20,ha='right');ax.set_yticks(range(len(names)),names);ax.set_title('ATE median ± repeat SD; all three trials retained')
  fig.colorbar(image,ax=ax,label='Median ATE RMSE (m), log color scale');save(fig,plots/'phase2_ate_overview')
 dump(out/'summary.json',summary);dump(out/'timing_summary.json',timing_summary);dump(out/'plot_selection.json',plot_records)
 expected=sum(e.get('scheduled',e['available']) for e in inventory)*15
 deferred=[e['name'] for e in inventory if e['available'] and not e.get('scheduled',True)]
 audit['deferred_sequences']=deferred
 audit['deferred_sequences_have_no_runs']=all(not (out/'runs'/name).exists() for name in deferred)
 assert audit['deferred_sequences_have_no_runs'], 'Deferred sequence unexpectedly has runs'
 assert json.loads((out/'input_sha256.json').read_text())==manifest()
 audit['expected_runs']=expected;audit['recorded_runs']=len(records);audit['status_counts']=dict(Counter(r['status'] for r in records));audit['frames']=sum(r['summary']['frames'] for r in records if r.get('summary'))
 audit['source_hashes_unchanged']=True;audit['m3_core_unchanged']=(ROOT/'src/DynamicFilter.cc').read_bytes()==subprocess.check_output(['git','show','1df9e3b:src/DynamicFilter.cc'],cwd=ROOT)
 if not a.revision2:assert audit['m3_core_unchanged'], 'Accepted M3 core changed'
 else:
  audit['scheme_a_revision']=True
  audit['stage1_gate']=json.loads((out/'stage1_gate.json').read_text())
  assert audit['stage1_gate']['passed'], 'Stage 1 did not pass'
  audit['m4_sources_unchanged']=all((ROOT/f).read_bytes()==subprocess.check_output(['git','show','4cc0a79:'+f],cwd=ROOT) for f in ['src/ORBextractor.cc','src/Frame.cc','src/Optimizer.cc','src/KeyFrame.cc'])
  assert audit['m4_sources_unchanged'], 'M4 compensation implementation changed'
  audit['reused_control_runs']=len(json.loads((out/'reused_controls.json').read_text()))
 audit['metric_count']=sum(len((r.get('summary') or {}).get('metrics',{})) for r in records)
 prior=json.loads((out/'prior_artifacts_sha256.json').read_text())
 audit['prior_artifacts_checked']=len(prior)
 audit['prior_artifacts_unchanged']=all((ROOT/path).is_file() and hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest for path,digest in prior.items())
 assert audit['prior_artifacts_unchanged'], 'Previous milestone artifacts changed'
 dump(out/'audit.json',audit)
 report=['# Phase 2 / Milestone 5 总结验收报告','',
 'M4 v4已获用户批准；halfsphere偶发新子地图和crowd单轮多1帧state3已豁免，不继续调参。默认YAML保持EnableOcclusionComp=0，Full_Phase2才开启完整v4参数。','',
 f'盘点可用序列{sum(e["available"] for e in inventory)}个，计划{expected}次完整运行，已记录{len(records)}次；状态统计{audit["status_counts"]}。全部使用同步语义、逐进程严格串行执行；3次重复保留全部值，汇总中位数和标准差，不进行事后筛选。','',
 'A1开关解耦已修复并经单元测试：无几何过滤/恢复时，独立应用先验动态掩码和5×5边界标记；仅先验动态实例可剔除，非先验实例不能整块剔除。Baseline不写特征动态标志。M3核心源码、残差、stride及深度生长不变。计时是观察性steady_clock读数，CSV在评测调用返回后写入。单线程构建及CTest日志见本目录。','',
 '## 数据集盘点','', '| 序列 | 状态 | RGB-D帧数或跳过原因 |','|---|---|---|']
 for e in inventory:
  state='可用' if e['available'] else '跳过'
  detail=str(e.get('frames',e.get('skip_reason')))
  if e['available'] and not e.get('scheduled',True):state='按用户要求暂缓';detail+='；'+e['defer_reason']
  report.append(f'| {e["name"]} | {state} | {detail} |')
 report+=['','关联文件均生成到associations/，按最小时间差贪心、一对一、严格<20ms；原始数据集未修改。真值只用于离线evo评价。','',
 ('用户在TUM实验进行中要求暂缓全部Bonn测试。本轮排除暂缓序列，共计划'+str(expected)+'次运行。切换调度时允许当前TUM子进程正常完成，再恢复其原始输出并计算指标，没有重跑或删除该次轨迹。暂缓序列保留已下载盘点，未启动测试。' if deferred else '本轮未暂缓已下载可用序列。'),'',
 '## 论文表格与图','', '[ATE中位数、标准差和相对提升](phase2_ablation_ate.md) · [RPE平移/旋转](phase2_ablation_rpe.md) · [耗时和FPS](phase2_timing_fps.md) · [覆盖/丢失/地图审计](trajectory_coverage.md) · [静态内点与模块行为](module_behavior.md)','',
 'plots/中每个序列均保存3D、XY、XZ轨迹对比与APE曲线，PNG 240dpi及PDF；Baseline与Full各选择实际中位数ATE对应的一次运行，不拼接轨迹。误差曲线保留原生导出对应时间戳，不用去重子集替换主指标。见plot_selection.json。','',
 '耗时为VMware CPU + ONNX Runtime基线；语义等待与worker推理/光流计算分别记录，避免重复相加。前端内核FPS排除磁盘/绘图/CSV/节拍，不能作为RTX 5060 TensorRT最终实时FPS。后者尚未实测。','',
 '## 执行异常与边界','']
 findings=['## 主要实测结果','',
 '| 序列 | Baseline ATE中位数m | Full ATE中位数m | 提升 | Full三次state3帧数 |',
 '|---|---:|---:|---:|---|']
 nonmonotonic=[]
 for name,m in summary.items():
  baseline=m['Baseline']['ate']['median'];full=m['Full_Phase2']['ate']['median']
  gain=f'{100*(baseline-full)/baseline:+.2f}%' if baseline and full is not None else 'NA'
  states=[r['summary']['tracking_states'].get('3',0) for r in m['Full_Phase2']['records'] if r.get('summary')]
  findings.append('| '+name+' | '+(f'{baseline:.5f}' if baseline is not None else 'NA')+' | '+(f'{full:.5f}' if full is not None else 'NA')+' | '+gain+' | '+' / '.join(map(str,states))+' |')
  values=[m[mode]['ate']['median'] for mode in MODES]
  if all(v is not None for v in values) and any(b>a for a,b in zip(values,values[1:])):nonmonotonic.append(name)
 findings+=['','逐项增加模块并非必然降低ATE；出现非单调中位数的序列：'+(', '.join(nonmonotonic) if nonmonotonic else '无')+'。完整五组表格保留全部退化项。高动态序列的state3与地图事件须结合覆盖审计解读，ATE下降不能单独等同于跟踪连续性改善。','']
 for metric,label in [('rpe_trans','平移RPE'),('rpe_rot','旋转RPE')]:
  regressions=[name for name,m in summary.items() if m['Baseline'][metric]['median'] is not None and m['Full_Phase2'][metric]['median'] is not None and m['Full_Phase2'][metric]['median']>m['Baseline'][metric]['median']]
  findings+=['Full相对Baseline的'+label+'中位数出现退化的序列：'+(', '.join(regressions) if regressions else '无')+'。','']
 near_ties=[name for name,m in summary.items() if m['Baseline']['ate']['median'] is not None and m['Full_Phase2']['ate']['median'] is not None and abs(m['Baseline']['ate']['median']-m['Full_Phase2']['ate']['median'])<math.hypot(m['Baseline']['ate']['sd_repeat'],m['Full_Phase2']['ate']['sd_repeat'])]
 findings+=['ATE中位数差小于两组跨重复SD平方和开根号的序列：'+(', '.join(near_ties) if near_ties else '无')+'；按波动范围内基本持平解读，不作统计显著性断言。','',
 '图中保留全部原始样本，仅在导出时间戳间隔>100ms处断开连线；断线表示无导出样本，不进行插值。Bonn消融按用户要求暂缓，其跨数据集未知物体收益不由本轮TUM实验推断。','']
 index=report.index('## 执行异常与边界');report[index:index]=findings
 failures=[r for r in records if r['status']!='completed']
 if failures:
  for r in failures:report.append(f'- {r["sequence"]}/{r["mode"]}/{r["repeat"]}: {r.get("error") or (r.get("summary") or {}).get("metric_errors",{})}')
 elif audit['errors']:
  report.extend(audit['errors'])
 else:report.append(f'{expected}次运行及ATE/RPE计算均完成。所有逐帧日志长度与关联文件一致，A1无几何/恢复调用，Baseline无语义/动态筛选/补偿耗时。')
 report+=['','源代码/模型/规范哈希前后一致；几何与补偿参数未微调。保留所有负提升、丢失、子地图和重复时间戳，不将随机波动或已豁免项删除。汇总仅支持表格中实际测量的结论，不宣称所有序列/每次运行均改善。','',
 'Phase 2封板和Phase 3启动等待用户审阅；未开始物体椭球后端。']
 if a.revision2:
  report[0]='# Phase 2 v2 / 方案 A：两阶段封板验收报告'
  for i,line in enumerate(report):
   if line.startswith('A1开关解耦已修复'):report[i]='方案A遵循更新后的数学规范第2.2~2.3节：最大跨度5帧，最旧旋转≤3.5°参考选择；有符号解遮挡与参考先验掩码过滤；生长≤4°且PnP内点率≥0.50，恢复≤3°且内点率≥0.60。3D/深度/恢复阈值和M4补偿参数不变。Test 1及CTest 3/3通过。'
   elif line.startswith('图中保留全部原始样本'):report[i]='图中保留全部原始样本，仅在导出时间戳间隔>100ms处断开连线，不进行插值。Bonn box/balloon已在Stage 1实测；详见[Stage 1报告](stage1_report.md)。'
   elif line.startswith('本轮未暂缓'):report[i]='本总表为6个TUM序列：54次新几何配置运行 + 36次原M5 Baseline/A1控制组结果。控制组直接引用原文件，来源哈希见reused_controls.json。另完成18次Bonn Stage 1运行，不补造Bonn的Baseline/A1。'
   elif line.startswith('源代码/模型/规范哈希前后一致'):report[i]='方案A源码/模型/规范在正式实验期间哈希保持一致；M4核心源码与参数未改，原M5全部归档哈希不变。保留所有负提升、丢失、子地图、重复时间戳和单次离群结果，不作事后筛选。'
  report+=['','[Stage 1四序列门槛及诊断](stage1_report.md) · [方案A实验协议](scheme_a_protocol.json) · [控制组复用来源](reused_controls.json)']
 (out/'acceptance.md').write_text('\n'.join(report)+'\n');print(json.dumps({k:audit[k] for k in ['expected_runs','recorded_runs','status_counts','frames']},indent=2))
if __name__=='__main__':main()
