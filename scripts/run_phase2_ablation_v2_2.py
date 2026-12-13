#!/usr/bin/env python3
"""Scheme A: serial Stage 1, a hard accuracy gate, then Stage 2 and v2.2 reporting."""
import argparse,csv,hashlib,json,math,shutil,statistics,subprocess,sys
from pathlib import Path
from run_phase2_ablation import ROOT,MATRIX,EVO,dump,manifest

MODES=['A2_Sem3D','A3_Sem3DRec','Full_Phase2']
STAGE1={'bonn_moving_nonobstructing_box':.030,'bonn_balloon':.032,
        'tum_walking_halfsphere':.035,'tum_walking_rpy':.045}
STAGE2=['tum_walking_xyz','tum_walking_static','tum_sitting_static','tum_sitting_xyz']
OUT=ROOT/'results/phase2_ablation_v2_2'
OLD=ROOT/'results/phase2_ablation'

def read_runs(out,scenes):
 records={}
 for scene in scenes:
  records[scene]={}
  for mode in MODES:
   group=[]
   for repeat in range(1,4):
    directory=out/'runs'/scene/mode/f'repeat_{repeat}'
    r=json.loads((directory/'run_record.json').read_text());r['directory']=str(directory)
    group.append(r)
    if r['status']!='completed':continue
    rows=list(csv.DictReader((directory/'frames.csv').open()))
    for f in rows:
     valid=f['pose_valid']=='1';rotation=float(f['reference_rotation_deg']);ratio=float(f['pnp_inlier_ratio'])
     assert 0<=ratio<=1
     initial=float(f['initial_pnp_inlier_ratio']);assert 0<=initial<=1
     if int(f['reference_trials'])==1:assert initial==ratio
     assert bool(int(f['depth_grow_allowed']))==(valid and rotation<=4 and ratio>=.50)
     assert bool(int(f['recovery_allowed']))==(valid and rotation<=3 and ratio>=.60 and int(f['reference_age'])>=4)
     if int(f['growth_pixels']):assert f['depth_grow_allowed']=='1'
     if int(f['recovered_objects']):assert f['recovery_allowed']=='1' and mode!='A2_Sem3D'
     if valid:assert math.isfinite(rotation) and int(f['pnp_candidates'])>=8
     assert 0<=int(f['reference_age'])<=5 and 0<=int(f['reference_trials'])<=2
     assert bool(int(f['reference_fallback']))==(int(f['reference_trials'])==2)
     if int(f['reference_fallback']):assert int(f['reference_age'])==1
     if int(f['unknown_mask_guard_triggered']):
      assert int(f['unknown_pixels'])==0 and int(f['recovered_objects'])==0 and int(f['recovered_features'])==0
     assert bool(int(f['unknown_mask_guard_triggered']))==(float(f['unknown_mask_ratio'])>0.35)
     if int(f['pre_reference_age'])>1:
      assert float(f['pre_reference_rotation_deg'])<=3 and float(f['pre_reference_translation_m'])<=.12
     if int(f['reference_age'])>1 and valid:assert rotation<=4.0 and ratio>=.40 and int(f['pose_inliers'])>=30 and float(f['reference_translation_m'])<=.18
    valid_rows=[f for f in rows if f['pose_valid']=='1']
    r['scheme_a_audit']={
      'unknown_guard_frames':sum(f['unknown_mask_guard_triggered']=='1' for f in rows),
      'fallback_frames':sum(f['reference_fallback']=='1' for f in rows),
      'mean_reference_trials':statistics.mean(int(f['reference_trials']) for f in rows),
      'reference_age_histogram':{str(k):sum(int(f['reference_age'])==k for f in rows) for k in range(6)},
      'mean_reference_rotation_deg':statistics.mean(float(f['reference_rotation_deg']) for f in valid_rows) if valid_rows else None,
      'mean_pnp_ratio':statistics.mean(float(f['pnp_inlier_ratio']) for f in valid_rows) if valid_rows else None,
      'growth_gated_frames':sum(f['depth_grow_allowed']=='0' for f in rows),
      'recovery_gated_frames':sum(f['recovery_allowed']=='0' for f in rows),
      'disocclusion_skipped':sum(int(f['disocclusion_skipped']) for f in rows),
      'unknown_pixels_mean':statistics.mean(int(f['unknown_pixels']) for f in rows),
      'growth_pixels_mean':statistics.mean(int(f['growth_pixels']) for f in rows)}
   records[scene][mode]=group
 return records

def stage1_report(out,records):
 gates={};lines=['# Phase 2 v2.2：Stage 1 靶向验收','',
 '四序列 × 三配置 × 三次完整运行，全部串行，SyncSemantic=1。evo固定尺度SE(3)对齐、20ms容差；RPE delta=1匹配帧。三次ATE原始值全部保留，中位数使用三次完整结果，不筛选运行。','',
 '| 序列 | 配置 | 三次ATE RMSE m | 中位数m | Full严格上限m | 状态 |','|---|---|---|---:|---:|---|']
 for scene,m in records.items():
  for mode,rs in m.items():
   values=[(r.get('summary') or {}).get('metrics',{}).get('ate',{}).get('rmse') for r in rs]
   valid=all(r['status']=='completed' and v is not None and math.isfinite(v) for r,v in zip(rs,values))
   median=statistics.median(values) if valid else None
   if mode=='Full_Phase2':gates[scene]=valid and median<STAGE1[scene]
   result=('PASS' if gates.get(scene) else 'FAIL') if mode=='Full_Phase2' else ('已完成' if valid else '运行/评测异常')
   lines.append('| '+scene+' | '+mode+' | '+' / '.join(f'{v:.7f}' if v is not None else 'NA' for v in values)+' | '+(f'{median:.7f}' if median is not None else 'NA')+f' | {STAGE1[scene] if mode=="Full_Phase2" else "—"} | {result} |')
 lines+=['','## 每次跟踪状态与方案 A 诊断','',
 '| 序列/配置/重复 | state3帧/事件 | 新子图 | 参考帧龄0/1/2/3/4/5 | 生长/恢复关闭帧 | 解遮挡跳过点数 | 平均未知/生长像素 |','|---|---|---:|---|---|---:|---|']
 for scene,m in records.items():
  for mode,rs in m.items():
   for r in rs:
    s=r.get('summary');a=r.get('scheme_a_audit')
    if not s or not a:continue
    lines.append(f'| {scene}/{mode}/{r["repeat"]} | {s["tracking_states"].get("3",0)}/{s["state3_events"]} | {s["new_maps"]} | '+ '/'.join(str(a['reference_age_histogram'][str(k)]) for k in range(6))+f' | {a["growth_gated_frames"]}/{a["recovery_gated_frames"]} | {a["disocclusion_skipped"]} | {a["unknown_pixels_mean"]:.1f}/{a["growth_pixels_mean"]:.1f} |')
 lines+=['','## v2.2预选与熔断审计','', '| 序列/配置/重复 | 熔断帧数 | 回退帧数 | 平均LK/PnP尝试 |','|---|---:|---:|---:|']
 for scene,m in records.items():
  for mode,rs in m.items():
   for r in rs:
    a=r.get('scheme_a_audit')
    if a:lines.append(f'| {scene}/{mode}/{r["repeat"]} | {a["unknown_guard_frames"]} | {a["fallback_frames"]} | {a["mean_reference_trials"]:.3f} |')
 full=records['tum_walking_halfsphere']['Full_Phase2']
 maps_gate=sum((r.get('summary') or {}).get('new_maps',999)==0 for r in full)>=2
 timing_gates={};timing_comparison={}
 for scene in ['tum_walking_halfsphere','tum_walking_rpy']:
  measurements=[r['summary']['timing']['t_dynamic_filter_ms']['mean'] for r in records[scene]['Full_Phase2'] if r.get('summary')]
  current=statistics.mean(measurements) if len(measurements)==3 else None
  prior=json.loads((ROOT/'results/phase2_ablation_v2/stage1_records.json').read_text())[scene]['Full_Phase2']
  previous=statistics.mean(r['summary']['timing']['t_dynamic_filter_ms']['mean'] for r in prior)
  timing_gates[scene]=current is not None and current<=0.8*previous
  timing_comparison[scene]={'v2_mean_ms':previous,'v2_2_mean_ms':current,'reduction_percent':100*(1-current/previous) if current is not None else None,'required_reduction_percent':20}
 all_runs=all(r['status']=='completed' for m in records.values() for rs in m.values() for r in rs)
 passed=all_runs and len(gates)==4 and all(gates.values()) and maps_gate and all(timing_gates.values())
 lines+=['','## 子图与耗时放行条件','',f'halfsphere三次至少两次无新增子图：{maps_gate}。耗时明显下降在运行前定义为Full平均DynamicFilter耗时比v2下降至少20%。','',json.dumps(timing_comparison,ensure_ascii=False,indent=2)]
 lines+=['','Stage 1结论：'+('四项Full中位数门槛全部通过，允许自动进入Stage 2。' if passed else '未通过。按用户分步验收要求，停止，不启动Stage 2，不调整阈值或选择性重跑。'),'',
 '以上表格是定量门槛；未知掩码/解遮挡白墙效果另以同帧调试图复核，不把掩码面积减少直接等同于真实动态目标召回提升。']
 (out/'stage1_report.md').write_text('\n'.join(lines)+'\n')
 dump(out/'stage1_records.json',records);dump(out/'stage1_gate.json',{'passed':passed,'thresholds':STAGE1,'gates':gates,'all_runs_completed':all_runs,'halfsphere_maps_gate':maps_gate,'timing_gates':timing_gates,'timing_comparison':timing_comparison})
 return passed

def run_stage(out,scenes):
 for scene in scenes:
  ordered=['Full_Phase2','A2_Sem3D','A3_Sem3DRec'] if scene=='bonn_moving_nonobstructing_box' else MODES
  command=[sys.executable,str(ROOT/'scripts/run_phase2_ablation.py'),'--output',str(out),'--resume','--configs',*ordered,'--scenes',scene]
  subprocess.run(command,cwd=ROOT,check=True)
 protocol=json.loads((out/'experiment_protocol.json').read_text())
 protocol.update(scheduled_sequences=list(scenes),configs=MODES,native_jobs_per_stage=len(scenes)*9)
 dump(out/'experiment_protocol.json',protocol)
 inventory=json.loads((out/'inventory.json').read_text())
 for entry in inventory:
  entry['scheduled']=entry['available'] and entry['name'] in scenes
  if entry['available'] and not entry['scheduled']:
   entry['defer_reason']='Outside this stage; Stage 2 requires a passing Stage 1.'
 dump(out/'inventory.json',inventory)

def reuse_controls(out):
 inventory=json.loads((out/'inventory.json').read_text());proof={}
 for e in inventory:
  e['report_in_matrix']=e['dataset']=='TUM' and e['available']
  e['scheduled']=e['report_in_matrix']
  if not e['report_in_matrix']:continue
  for mode in ['Baseline','A1_SemOnly']:
   for repeat in range(1,4):
    source=OLD/'runs'/e['name']/mode/f'repeat_{repeat}'
    record=json.loads((source/'run_record.json').read_text());assert record['status']=='completed'
    target=out/'runs'/e['name']/mode/f'repeat_{repeat}';target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():target.symlink_to(source,target_is_directory=True)
    assert target.resolve()==source.resolve()
    proof[str(target)]={'source':str(source),'source_commit':'4cc0a798dbf7e4a8e2fdaddb1171f24f46f1437b','record_sha256':hashlib.sha256((source/'run_record.json').read_bytes()).hexdigest()}
 dump(out/'inventory.json',inventory);dump(out/'reused_controls.json',proof)
 shutil.copyfile(out/'original_m5_sha256.json',out/'prior_artifacts_sha256.json')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--stage1-only',action='store_true');a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
 dump(out/'scheme_a_protocol.json',{'stage1':STAGE1,'stage2':STAGE2,'configs':MODES,'repeats':3,'max_pre_ref_rotation_deg':3.0,'max_pre_ref_translation_m':.12,'max_ref_translation_m':.18,'max_pnp_attempts':2,'max_unknown_mask_ratio':.35,'unknown_instance_merge_ratio':.30,'timing_min_reduction_percent':20,'halfsphere_min_zero_map_trials':2,'max_ref_rotation_deg':4.0,'fallback_min_pnp_ratio':.40,'fallback_min_inliers':30,'min_recovery_reference_age':4,'max_grow_rotation_deg':4.0,'max_recovery_rotation_deg':3.0,'growth_min_pnp_ratio':.50,'recovery_min_pnp_ratio':.60,'m4_parameters':'unchanged from approved v4','stage2_requires':'all four Stage 1 Full median ATE bounds and all 36 executions pass','reuse':'TUM Baseline/A1 original M5 raw outputs, no reruns'})
 run_stage(out,list(STAGE1));passed=stage1_report(out,read_runs(out,STAGE1))
 print('STAGE1_GATE',passed,flush=True)
 subprocess.run([str(EVO/'python'),str(ROOT/'scripts/report_phase2_stage1_v2_2.py'),'--root',str(out)],cwd=ROOT,check=True)
 if not passed or a.stage1_only:return
 run_stage(out,STAGE2);stage2=read_runs(out,STAGE2);dump(out/'stage2_records.json',stage2)
 if not all(r['status']=='completed' for m in stage2.values() for rs in m.values() for r in rs):raise RuntimeError('Stage 2 execution/metrics failed; raw outcomes retained')
 reuse_controls(out)
 subprocess.run([str(EVO/'python'),str(ROOT/'scripts/report_phase2_ablation.py'),'--root',str(out),'--revision2'],cwd=ROOT,check=True)
 subprocess.run([str(EVO/'python'),str(ROOT/'scripts/report_phase2_v2_2.py')],cwd=ROOT,check=True)
 print('STAGE2_COMPLETE: TUM matrix = 54 new geometry runs + 36 reused controls; Bonn Stage 1 = 18 runs.',flush=True)
if __name__=='__main__':main()
