#!/usr/bin/env python3
"""Report every Scheme-A Stage-1 trial, including a failed performance gate."""
import argparse, csv, hashlib, io, json, statistics, subprocess, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evo.tools import file_interface
from evo.core import sync
from run_phase2_ablation import ROOT, dump, manifest, stats
from run_phase2_ablation_v2_2 import STAGE1, MODES, OUT, OLD, read_runs, stage1_report
from report_phase2_ablation import save, show_export_gaps

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=OUT)
 out=parser.parse_args().root;plots=out/'plots';plots.mkdir(exist_ok=True)
 records=read_runs(out,STAGE1);passed=stage1_report(out,records)
 assert all(len(rs)==3 for m in records.values() for rs in m.values())
 summary={};selection={};timings=[]
 ate=['# v2.2 Stage 1 ATE','', '单位m；全部三次原始RMSE、中位数、跨重复总体SD（ddof=0）。APE SD是单条轨迹误差标准差，另列，不与跨重复SD混用。固定尺度SE(3)、20ms关联，无尺度校正。','', '| 序列/配置 | 三次RMSE | 中位数 | 跨重复SD | 三次APE SD |','|---|---|---:|---:|---|']
 rpe=['# v2.2 Stage 1 RPE','', '固定尺度SE(3)、20ms关联，delta=1匹配帧；平移m、旋转deg。缺帧及重复时间戳保留原生导出。','', '| 序列/配置 | 平移三次RMSE | 平移中位数±跨重复SD | 旋转三次RMSE | 旋转中位数±跨重复SD |','|---|---|---|---|---|']
 timing=['# v2.2 Stage 1 CPU耗时','', 'VMware CPU + ONNX Runtime，不代表RTX 5060/TensorRT。逐帧汇总全部三次，均值/P95 ms；语义列为等待墙钟，worker计算单列，不重复相加。总耗时排除磁盘、绘图、CSV、节拍。','', '| 序列/配置 | 帧数 | 语义等待 | worker计算 | 动态筛选（含全部候选PnP） | 补偿 | 总跟踪 | 内核FPS |','|---|---:|---:|---:|---:|---:|---:|---:|']
 fullstats=['# Full_Phase2 ATE / RPE误差统计','', '每列为各自三次运行统计量的中位数，并非将三条轨迹误差混合。RPE平移m、旋转deg；ATE m。','', '| 序列 | 指标 | RMSE | Mean | Median |','|---|---|---:|---:|---:|']
 fmt=lambda xs:' / '.join(f'{x:.7f}' for x in xs)
 for scene,modes in records.items():
  summary[scene]={}
  for mode,rs in modes.items():
   if not all(r['status']=='completed' for r in rs):continue
   metrics={}
   for key in ['ate','rpe_trans','rpe_rot']:
    vals=[r['summary']['metrics'][key]['rmse'] for r in rs]
    metrics[key]={'raw':vals,'median':statistics.median(vals),'sd_repeat':statistics.pstdev(vals)}
   summary[scene][mode]=metrics;a=metrics['ate'];t=metrics['rpe_trans'];r=metrics['rpe_rot']
   ate.append(f'| {scene}/{mode} | {fmt(a["raw"])} | {a["median"]:.7f} | {a["sd_repeat"]:.7f} | '+fmt([v['summary']['metrics']['ate']['std'] for v in rs])+' |')
   rpe.append(f'| {scene}/{mode} | {fmt(t["raw"])} | {t["median"]:.7f} ± {t["sd_repeat"]:.7f} | {fmt(r["raw"])} | {r["median"]:.7f} ± {r["sd_repeat"]:.7f} |')
   rows=[row for v in rs for row in csv.DictReader((Path(v['directory'])/'timing_log.csv').open())]
   keys=['t_semantic_ms','t_semantic_compute_ms','t_dynamic_filter_ms','t_occlusion_comp_ms','t_total_track_ms']
   ss={k:stats(float(row[k]) for row in rows) for k in keys}
   timings.append({'scene':scene,'mode':mode,'samples':len(rows),'timing':ss})
   timing.append(f'| {scene}/{mode} | {len(rows)} | '+' | '.join(f'{ss[k]["mean"]:.3f}/{ss[k]["p95"]:.3f}' for k in keys)+f' | {1000/ss[keys[-1]]["mean"]:.2f} |')
   if mode=='Full_Phase2':
    for key,label in [('ate','ATE'),('rpe_trans','RPE translation'),('rpe_rot','RPE rotation')]:
     fullstats.append(f'| {scene} | {label} | '+' | '.join(f'{statistics.median(v["summary"]["metrics"][key][field] for v in rs):.7f}' for field in ['rmse','mean','median'])+' |')
  if 'Full_Phase2' not in summary[scene]:continue
  # A real median trial; do not splice trajectories or choose the prettiest one.
  chosen=sorted(modes['Full_Phase2'],key=lambda r:r['summary']['metrics']['ate']['rmse'])[1]
  compare={'v2.2 Full':chosen}
  if scene.startswith('tum_'):
   for mode,label in [('Baseline','M5 Baseline'),('A1_SemOnly','M5 A1'),('Full_Phase2','M5 Full')]:
    old=[]
    for d in (OLD/'runs'/scene/mode).glob('repeat_*'):
     f=d/'run_record.json'
     if f.exists():
      rec=json.loads(f.read_text());rec['directory']=str(d)
      if rec['status']=='completed':old.append(rec)
    if len(old)==3:compare[label]=sorted(old,key=lambda r:r['summary']['metrics']['ate']['rmse'])[1]
  previous=[]
  for d in (ROOT/'results/phase2_ablation_v2/runs'/scene/'Full_Phase2').glob('repeat_*'):
   rec=json.loads((d/'run_record.json').read_text());rec['directory']=str(d);previous.append(rec)
  if len(previous)==3:compare['Scheme A v2 Full']=sorted(previous,key=lambda r:r['summary']['metrics']['ate']['rmse'])[1]
  seq=next(e['sequence'] for e in json.loads((out/'inventory.json').read_text()) if e['name']==scene)
  gt=file_interface.read_tum_trajectory_file(seq+'/groundtruth.txt');selection[scene]={}
  fig=plt.figure(figsize=(15,5));axes=[fig.add_subplot(131,projection='3d'),fig.add_subplot(132),fig.add_subplot(133)]
  colors=['royalblue','black','seagreen','firebrick','darkorange']
  for label,rec in compare.items():
   est=file_interface.read_tum_trajectory_file(rec['directory']+'/CameraTrajectory.txt');ref,est=sync.associate_trajectories(gt,est,max_diff=.02);est.align(ref,correct_scale=False)
   _,p=show_export_gaps(est.timestamps,est.positions_xyz);color=colors[list(compare).index(label)]
   axes[0].plot(*p.T,label=label,lw=1,color=color);axes[1].plot(p[:,0],p[:,1],label=label,lw=1,color=color);axes[2].plot(p[:,0],p[:,2],label=label,lw=1,color=color)
   selection[scene][label]={'repeat':rec['repeat'],'directory':rec['directory'],'rmse':rec['summary']['metrics']['ate']['rmse']}
  p=gt.positions_xyz
  axes[0].plot(*p.T,color='gray',ls=':',lw=1,label='Ground truth')
  for ax,i in [(axes[1],1),(axes[2],2)]:ax.plot(p[:,0],p[:,i],color='gray',ls=':',lw=1);ax.set_xlabel('x (m)');ax.set_ylabel(('y' if i==1 else 'z')+' (m)');ax.axis('equal');ax.grid(alpha=.2)
  axes[0].set_xlabel('x (m)');axes[0].set_ylabel('y (m)');axes[0].set_zlabel('z (m)');axes[0].legend(fontsize=7);fig.suptitle(scene+' — actual median trials, fixed-scale SE(3)');save(fig,plots/(scene+'_stage1_trajectory'))
  fig,ax=plt.subplots(figsize=(11,4))
  for color,(label,rec) in zip(colors,compare.items()):
   with zipfile.ZipFile(Path(rec['directory'])/'ate.zip') as z:
    ts=np.load(io.BytesIO(z.read('timestamps.npy')));err=np.load(io.BytesIO(z.read('error_array.npy')))
   ts,err=show_export_gaps(ts,err);ax.plot(ts-gt.timestamps[0],err,label=label,lw=1,color=color)
  ax.set_xlabel('Time from ground-truth start (s)');ax.set_ylabel('APE translation (m)');ax.set_title(scene+' — gaps >100ms not joined');ax.legend();ax.grid(alpha=.2);save(fig,plots/(scene+'_stage1_ape'))
 for filename,lines in [('phase2_ablation_ate.md',ate),('phase2_ablation_rpe.md',rpe),('phase2_timing_fps.md',timing),('full_phase2_error_statistics.md',fullstats)]:
  (out/filename).write_text('\n'.join(lines)+'\n')
 original=json.loads((out/'original_m5_sha256.json').read_text())
 audit={'stage1_passed':passed,'stage2_started':any((out/'runs'/s).exists() for s in ['tum_walking_xyz','tum_walking_static','tum_sitting_static','tum_sitting_xyz']),
        'records':sum(len(rs) for m in records.values() for rs in m.values()),'source_inputs_unchanged':manifest()==json.loads((out/'input_sha256.json').read_text()),
        'original_m5_files':len(original),'original_m5_unchanged':all((ROOT/p).exists() and hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in original.items()),
        'm4_sources_unchanged':all((ROOT/p).read_bytes()==subprocess.check_output(['git','show','4cc0a79:'+p],cwd=ROOT) for p in ['src/ORBextractor.cc','src/Frame.cc','src/Optimizer.cc','src/KeyFrame.cc']),
        'interrupted_attempts':[str(p) for p in (out/'interrupted_attempts').rglob('interruption.json')]}
 prior_v2=json.loads((out/'original_v2_sha256.json').read_text())
 audit['original_v2_files']=len(prior_v2)
 audit['original_v2_unchanged']=all((ROOT/p).is_file() and hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in prior_v2.items())
 assert audit['original_v2_unchanged']
 prior_v21=json.loads((out/'original_v2_1_sha256.json').read_text())
 audit['original_v2_1_files']=len(prior_v21)
 audit['original_v2_1_unchanged']=all((ROOT/p).is_file() and hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in prior_v21.items())
 assert audit['original_v2_1_unchanged']
 assert audit['source_inputs_unchanged'] and audit['original_m5_unchanged'] and audit['m4_sources_unchanged']
 dump(out/'stage1_summary.json',summary);dump(out/'stage1_timing.json',timings);dump(out/'stage1_plot_selection.json',selection);dump(out/'stage1_audit.json',audit)
 for name in ['phase2_ablation_ate.md','phase2_ablation_rpe.md','phase2_timing_fps.md']:
  text=(out/name).read_text();lines=text.splitlines();selected=[line for line in lines if not line.startswith('| tum_')]
  (out/('bonn_geometry_'+name)).write_text('\n'.join(selected)+'\n')
 print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
