#!/usr/bin/env python3
"""Serial Phase-2 ablations. Three full trials; raw failures are retained, never retried implicitly."""
import argparse,csv,hashlib,json,math,re,statistics,subprocess,time,zipfile
from collections import Counter
from pathlib import Path
from associate_rgbd import associate

ROOT=Path(__file__).resolve().parents[1]
MATRIX={'Baseline':(0,0,0,0),'A1_SemOnly':(1,0,0,0),'A2_Sem3D':(1,1,0,0),
        'A3_Sem3DRec':(1,1,1,0),'Full_Phase2':(1,1,1,1)}
PREFERRED={'TUM':['walking_xyz','walking_halfsphere','walking_rpy','walking_static','sitting_static'],
           'BONN':['balloon','crowd','moving_nonobstructing_box','person_tracking']}
EVO=Path('/home/aaa/.venvs/orbslam-evo/bin')

def dump(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

def manifest():
 files=['orb_slam3公式.md','gem1.md','weights/yolo11s-seg.onnx','lib/libORB_SLAM3.so','Examples/Test/test_semantic_rgbd',
        'Examples/Test/test_semantic_rgbd.cc','include/SemanticMask.h','include/DynamicFilter.h','include/Tracking.h',
        'include/Frame.h','include/ORBextractor.h','src/Tracking.cc','src/System.cc','src/DynamicFilter.cc','src/ORBextractor.cc',
        'src/Frame.cc','src/Optimizer.cc','src/KeyFrame.cc','Examples/RGB-D/TUM3.yaml','Examples/RGB-D/Bonn.yaml']
 return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}

def inventory(datasets,output):
 entries=[];found={}
 for dataset in ['TUM','BONN']:
  folder=datasets/dataset
  for sequence in sorted(folder.iterdir()) if folder.exists() else []:
   if not sequence.is_dir():continue
   prefix='rgbd_dataset_freiburg3_' if dataset=='TUM' else 'rgbd_bonn_'
   name=sequence.name.removeprefix(prefix);key=('tum_' if dataset=='TUM' else 'bonn_')+name
   entry={'name':key,'dataset':dataset,'sequence':str(sequence),'short_name':name,'available':False}
   missing=[f for f in ['rgb.txt','depth.txt','groundtruth.txt'] if not (sequence/f).exists()]
   if missing:entry['skip_reason']='Missing '+', '.join(missing)
   elif not sequence.name.startswith(prefix):entry['skip_reason']='No matching calibrated YAML'
   else:
    association=output/'associations'/(key+'.txt');association.parent.mkdir(parents=True,exist_ok=True)
    if not association.exists():associate(sequence,association)
    rows=[r.split() for r in association.read_text().splitlines() if r.strip() and not r.startswith('#')]
    assert len({r[0] for r in rows})==len(rows)==len({r[2] for r in rows})
    assert all(abs(float(r[0])-float(r[2]))<.02 for r in rows)
    missing_files=sum(not (sequence/r[i]).is_file() for r in rows for i in [1,3])
    if missing_files:entry['skip_reason']=f'{missing_files} associated image files missing'
    elif not rows:entry['skip_reason']='No RGB/depth pairs under 20ms'
    else:entry.update(available=True,association=str(association),frames=len(rows),association_sha256=hashlib.sha256(association.read_bytes()).hexdigest())
   entries.append(entry);found[(dataset,name)]=True
 for dataset,names in PREFERRED.items():
  for name in names:
   if (dataset,name) not in found:entries.append({'name':('tum_' if dataset=='TUM' else 'bonn_')+name,'dataset':dataset,'short_name':name,'available':False,'skip_reason':'Not downloaded'})
 entries.sort(key=lambda e:(e['short_name'] not in PREFERRED[e['dataset']], ['TUM','BONN'].index(e['dataset']), PREFERRED[e['dataset']].index(e['short_name']) if e['short_name'] in PREFERRED[e['dataset']] else 999, e['name']))
 dump(output/'inventory.json',entries);return entries

def yaml_text(dataset,mode):
 text=(ROOT/('Examples/RGB-D/TUM3.yaml' if dataset=='TUM' else 'Examples/RGB-D/Bonn.yaml')).read_text()
 values=dict(zip(['EnableSemantic','Enable3DDepthCluster','EnableStaticRecovery','EnableOcclusionComp'],MATRIX[mode]))
 values.update(SyncSemantic=1,RefFrameStride=5,EnableDepthRegionGrow=1,DepthGrowDownsample=4,DepthGrowMaxRadius=80,
    SceneFlowTh=.08,DepthResidualTh=.10,StaticRecoveryTh=.03,OcclusionRatioTh=.35,MinStaticFeatures=250,
    OccTriggerStaticTh=350,CompTargetStatic=380,CompMaskMargin=14,MaxCompOcclusionRatio=.75,CompInfoWeight=.5)
 for key,value in values.items():
  text,n=re.subn(r'(?m)^(Dynamic\.'+key+r':)\s*[^\n#]+',lambda m:m[1]+' '+str(value),text);assert n==1,(key,n)
 return text

def evo_metric(directory,sequence,metric,relation):
 output=directory/(metric+'.zip');output.unlink(missing_ok=True)
 exe='evo_ape' if metric=='ate' else 'evo_rpe'
 command=[str(EVO/exe),'tum',str(sequence/'groundtruth.txt'),str(directory/'CameraTrajectory.txt'),
          '--align','--t_max_diff','0.02','--pose_relation',relation,'--save_results',str(output),'--no_warnings']
 if exe=='evo_rpe':command+=['--delta','1','--delta_unit','f']
 with (directory/(metric+'.log')).open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
 with zipfile.ZipFile(output) as z:return json.loads(z.read('stats.json'))

def stats(values):
 values=list(values)
 return {'mean':statistics.mean(values),'p95':sorted(values)[min(len(values)-1,int(.95*len(values)))],
         'std':statistics.pstdev(values),'median':statistics.median(values)} if values else None

def evaluate(directory,entry,mode):
 rows=list(csv.DictReader((directory/'frames.csv').open()));timing=list(csv.DictReader((directory/'timing_log.csv').open()))
 assert len(rows)==len(timing)==entry['frames']
 assert [int(r['input_id']) for r in rows]==list(range(len(rows)))
 semantic,cluster,recovery,comp=MATRIX[mode]
 for r,t in zip(rows,timing):
  assert all(math.isfinite(float(t[k])) and float(t[k])>=0 for k in ['t_semantic_ms','t_semantic_compute_ms','t_dynamic_filter_ms','t_occlusion_comp_ms','t_total_track_ms'])
  assert float(t['t_total_track_ms'])>0
  if not semantic:assert int(r['filtered_features'])==0 and float(t['t_semantic_ms'])==float(t['t_dynamic_filter_ms'])==0
  if not cluster:assert int(r['unknown_clusters'])==int(r['unknown_pixels'])==0
  if not recovery:assert int(r['recovered_objects'])==int(r['recovered_features'])==0
  if not comp:assert int(r['compensated_features'])==0 and float(t['t_occlusion_comp_ms'])==0
  else:
   ratio=float(r['occlusion_ratio']);n=int(r['static_before'])
   assert bool(int(r['compensation_triggered']))==(ratio<=.75 and (n<250 or (ratio>.35 and n<350)))
   assert int(r['compensation_margin'])==14 and int(r['compensated_features'])<=max(0,380-n)
   assert int(r['compensation_ini'])>=12 and int(r['compensation_min'])>=7
  if mode=='A1_SemOnly':assert r['pose_valid']=='0' and r['valid_matches']=='0' and int(r['compensation_triggered'])==0
 summary={'frames':len(rows),'tracking_states':dict(Counter(r['tracking_state'] for r in rows)),
   'state3_events':sum(r['tracking_state']=='3' and (i==0 or rows[i-1]['tracking_state']!='3') for i,r in enumerate(rows)),
   'filtered_features_mean':statistics.mean(int(r['filtered_features']) for r in rows),
   'static_inliers_mean':statistics.mean(int(r['static_inliers']) for r in rows),
   'triggered_frames':sum(r['compensation_triggered']=='1' for r in rows),'timing':{},'metrics':{},'metric_errors':{}}
 log=(directory/'run.log').read_text();summary['new_maps']=max(0,len(re.findall('Creation of new map with id:',log))-1)
 summary['active_resets']=len(re.findall('LM: Active map reset recieved',log))
 for key in ['t_semantic_ms','t_semantic_compute_ms','t_dynamic_filter_ms','t_occlusion_comp_ms','t_total_track_ms']:
  summary['timing'][key]=stats(float(r[key]) for r in timing)
 summary['timing']['inference_compute_ms']=stats(float(r['t_semantic_compute_ms']) for r in timing if r['inferred']=='1') if semantic else None
 summary['timing']['flow_compute_ms']=stats(float(r['t_semantic_compute_ms']) for r in timing if r['inferred']=='0') if semantic else None
 summary['frontend_fps']=1000/summary['timing']['t_total_track_ms']['mean']
 lines=[l.split() for l in (directory/'CameraTrajectory.txt').read_text().splitlines() if l.strip() and not l.startswith('#')]
 summary['trajectory_rows']=len(lines);summary['unique_trajectory_timestamps']=len({r[0] for r in lines})
 for metric,relation in [('ate','trans_part'),('rpe_trans','trans_part'),('rpe_rot','angle_deg')]:
  try:summary['metrics'][metric]=evo_metric(directory,Path(entry['sequence']),metric,relation)
  except Exception as e:summary['metric_errors'][metric]=str(e)
 return summary

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results/phase2_ablation')
 p.add_argument('--datasets',type=Path,default=Path('/home/aaa/Datasets'));p.add_argument('--configs',nargs='+',choices=list(MATRIX),default=list(MATRIX))
 p.add_argument('--defer-dataset',action='append',choices=['TUM','BONN'],help='Persist a dataset deferral in this experiment directory')
 p.add_argument('--scenes',nargs='+');p.add_argument('--resume',action='store_true');p.add_argument('--inventory-only',action='store_true');p.add_argument('--evaluate-only',action='store_true')
 a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True);entries=inventory(a.datasets,a.output)
 policy_path=a.output/'scheduling_policy.json'
 policy=json.loads(policy_path.read_text()) if policy_path.exists() else {}
 if a.defer_dataset:
  policy={'deferred_datasets':sorted(set(policy.get('deferred_datasets',[]))|set(a.defer_dataset)),
      'reason':'用户要求暂缓该数据集；已下载状态保留，不计入本轮计划。'}
  dump(policy_path,policy)
 deferred=set(policy.get('deferred_datasets',[]))
 for entry in entries:
  entry['scheduled']=entry['available'] and entry['dataset'] not in deferred
  if entry['available'] and not entry['scheduled']:entry['defer_reason']=policy.get('reason','Deferred by user')
 dump(a.output/'inventory.json',entries)
 if a.inventory_only:return
 inputs=manifest();path=a.output/'input_sha256.json'
 if path.exists():assert json.loads(path.read_text())==inputs,'Executable/source inputs changed; use a fresh output directory'
 else:dump(path,inputs)
 dump(a.output/'experiment_protocol.json',{'matrix':MATRIX,'repeats':3,'SyncSemantic':1,'reference_stride':5,
      'scheduling_policy':policy,'scheduled_sequences':[e['name'] for e in entries if e['scheduled']],
      'order':'sequence, repetition, five configs rotated by repetition; all serial',
      'rpe_delta':1,'rpe_delta_unit':'matched frames','association_max_diff_seconds':.02,
      'alignment':'SE(3), fixed scale, no --correct_scale','missing_metrics':'NA, never imputed'})
 jobs=0
 for entry in entries:
  if not entry['scheduled'] or (a.scenes and entry['name'] not in a.scenes):continue
  for repeat in range(1,4):
   modes=a.configs[repeat-1:]+a.configs[:repeat-1]
   for mode in modes:
    directory=a.output/'runs'/entry['name']/mode/f'repeat_{repeat}';directory.mkdir(parents=True,exist_ok=True)
    target=directory/'settings.yaml';text=yaml_text(entry['dataset'],mode);record_path=directory/'run_record.json';jobs+=1
    if (a.resume or a.evaluate_only) and record_path.exists():
     assert target.read_text()==text
     if a.resume and not a.evaluate_only:print('KEEP',entry['name'],mode,repeat,flush=True);continue
    elif target.exists():assert target.read_text()==text
    else:target.write_text(text)
    record={'sequence':entry['name'],'mode':mode,'repeat':repeat,'status':'failed','summary':None}
    print('RUN',entry['name'],mode,repeat,flush=True)
    try:
     completed_raw=a.resume and (directory/'run.log').exists() and 'Shutdown returned; worker joined. PASS' in (directory/'run.log').read_text()
     if completed_raw:print('RECOVER completed raw output after scheduler interruption',entry['name'],mode,repeat,flush=True)
     if not a.evaluate_only and not completed_raw:
      with (directory/'run.log').open('w') as log:
       result=subprocess.run([str(ROOT/'Examples/Test/test_semantic_rgbd'),str(ROOT/'Vocabulary/ORBvoc.txt'),str(target),
            entry['sequence'],entry['association'],str(directory),'0','0'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=2400)
      record['exit_code']=result.returncode
      if result.returncode:raise RuntimeError('SLAM exit '+str(result.returncode))
     summary=evaluate(directory,entry,mode);record['summary']=summary;record['status']='completed' if not summary['metric_errors'] else 'metric_failed'
     print('DONE',entry['name'],mode,repeat,{k:v['rmse'] for k,v in summary['metrics'].items()},flush=True)
    except Exception as e:
     record['error']=str(e);print('FAILED',entry['name'],mode,repeat,str(e),flush=True)
    dump(record_path,record)
 assert inputs==manifest(),'Inputs changed during experiment'
 print('FINISHED scheduled jobs=',jobs,flush=True)
if __name__=='__main__':main()
