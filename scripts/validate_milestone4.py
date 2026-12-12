#!/usr/bin/env python3
"""Full synchronous M4 paired runs; no ground truth is supplied to SLAM."""
import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import threading
from pathlib import Path
from associate_rgbd import associate
from validate_milestone3 import ROOT, settings, evaluate

SCENES = {
 'bonn_balloon': ('BONN', 'rgbd_bonn_balloon'),
 'walking_xyz': ('TUM', 'rgbd_dataset_freiburg3_walking_xyz'),
 'bonn_crowd': ('BONN', 'rgbd_bonn_crowd'),
 'walking_halfsphere': ('TUM', 'rgbd_dataset_freiburg3_walking_halfsphere'),
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/milestone4_v4')
    p.add_argument('--datasets',type=Path,default=Path('/home/aaa/Datasets'))
    p.add_argument('--scenes',nargs='+',choices=list(SCENES),default=list(SCENES))
    p.add_argument('--switches',nargs='+',type=int,choices=[0,1],default=[0,1])
    p.add_argument('--evaluate-only',action='store_true')
    p.add_argument('--max-frames',type=int,default=0)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    evo=Path('/home/aaa/.venvs/orbslam-evo/bin/evo_ape')
    manifest={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
        ['orb_slam3公式.md','gem1.md','weights/yolo11s-seg.onnx','src/ORBextractor.cc','src/Frame.cc','src/Tracking.cc','src/Optimizer.cc','src/DynamicFilter.cc',
         'include/Frame.h','include/ORBextractor.h','include/KeyFrame.h','src/KeyFrame.cc','include/StaticBoW.h','Examples/Test/test_semantic_rgbd.cc',
         'Examples/RGB-D/TUM3.yaml','Examples/RGB-D/Bonn.yaml','lib/libORB_SLAM3.so','Examples/Test/test_semantic_rgbd']}
    (a.output/'input_sha256.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    for scene in a.scenes:
        dataset,name=SCENES[scene];sequence=a.datasets/dataset/name
        if not sequence.is_dir():
            print('UNAVAILABLE',scene,sequence,flush=True);continue
        association=sequence/('associate.txt' if dataset=='TUM' else 'associations.txt')
        if not association.exists():
            association=a.output/(scene+'_associations.txt');associate(sequence,association)
        for switch in a.switches:
            directory=a.output/(scene+('_on' if switch else '_off'));directory.mkdir(parents=True,exist_ok=True)
            if not a.evaluate_only:
                target=directory/'settings.yaml'
                settings(ROOT/('Examples/RGB-D/Bonn.yaml' if dataset=='BONN' else 'Examples/RGB-D/TUM3.yaml'),target,1,1,1,5,1)
                text=target.read_text().replace('Dynamic.EnableOcclusionComp: 0','Dynamic.EnableOcclusionComp: '+str(switch))
                target.write_text(text)
                command=[str(ROOT/'Examples/Test/test_semantic_rgbd'),str(ROOT/'Vocabulary/ORBvoc.txt'),str(target),
                         str(sequence),str(association),str(directory),str(a.max_frames),'0']
                print('RUN',directory.name,flush=True)
                with (directory/'run.log').open('w') as log:
                    with subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
                        deadline=threading.Timer(2400,process.kill);deadline.start()
                        try:
                            for line in process.stdout:
                                log.write(line);log.flush()
                                if 'Processed RGB-D frames:' in line:print(directory.name,line.strip(),flush=True)
                            code=process.wait()
                            if code:raise subprocess.CalledProcessError(code,command)
                        finally:deadline.cancel();deadline.join()
            summary=evaluate(directory,sequence,evo)
            rows=list(csv.DictReader((directory/'frames.csv').open()))
            triggered=[row for row in rows if row['compensation_triggered']=='1']
            def mean(data,key):return statistics.mean(float(row[key]) for row in data) if data else 0
            summary['compensation']={
                'triggered_frames':len(triggered),'added_total':sum(int(row['compensated_features']) for row in rows),
                'all_mean':{k:mean(rows,k) for k in ['static_before','static_after','static_inliers','compensated_features','compensation_ms']},
                'triggered_mean':{k:mean(triggered,k) for k in ['static_before','static_after','static_inliers','compensated_features','compensation_ms']},
                'p95_ms':sorted(float(row['compensation_ms']) for row in triggered)[min(len(triggered)-1,int(.95*len(triggered)))] if triggered else 0,
                'frame200':rows[200] if len(rows)>200 else None,
            }
            for row in rows:
                ratio=float(row['occlusion_ratio']);n=int(row['static_before'])
                assert (row['compensation_triggered']=='1')==bool(switch and ratio<=.75 and (n<250 or (ratio>.35 and n<350)))
                assert int(row['static_after'])==n+int(row['compensated_features'])
                assert int(row['compensation_budget'])==max(0,380-n)
                assert int(row['compensated_features'])<=max(0,380-n)
                assert int(row['compensation_margin'])==14
                assert float(row['compensation_weight'])==.5
                if row['compensation_triggered']=='0':assert float(row['compensation_ms'])==0 and int(row['compensated_features'])==0
            (directory/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
            print(directory.name,'ATE=',summary['ate']['rmse'],'inliers=',summary['static_inliers']['mean'],
                  'states=',summary['tracking_states'],'triggers=',len(triggered),flush=True)
    summaries={d.name:json.loads((d/'metrics.json').read_text()) for d in a.output.iterdir() if d.is_dir() and (d/'metrics.json').exists()}
    comparisons={}
    for scene in SCENES:
        if scene+'_off' not in summaries or scene+'_on' not in summaries:continue
        off,on=summaries[scene+'_off'],summaries[scene+'_on']
        off_rows=list(csv.DictReader((a.output/(scene+'_off')/'frames.csv').open()))
        on_rows=list(csv.DictReader((a.output/(scene+'_on')/'frames.csv').open()))
        ids=[int(r['input_id']) for r in on_rows if r['compensation_triggered']=='1']
        matched_off=[off_rows[i] for i in ids if i<len(off_rows)]
        effective_ids=[int(r['input_id']) for r in on_rows if r['compensation_triggered']=='1'
                       and int(r['compensated_features'])>0 and r['tracking_state']=='2']
        effective_on=[on_rows[i] for i in effective_ids]
        effective_off=[off_rows[i] for i in effective_ids]
        effective={
            'definition':'ON trigger, actual additions >0, tracking_state=2; OFF at identical input ids',
            'frames':len(effective_ids),
            'off_mean_inliers':statistics.mean(float(r['static_inliers']) for r in effective_off) if effective_ids else 0,
            'on_mean_inliers':statistics.mean(float(r['static_inliers']) for r in effective_on) if effective_ids else 0,
            'before_mean_static':statistics.mean(float(r['static_before']) for r in effective_on) if effective_ids else 0,
            'after_mean_static':statistics.mean(float(r['static_after']) for r in effective_on) if effective_ids else 0,
        }
        comparisons[scene]={
            'effective_triggers':effective,
            'off_rmse':off['ate']['rmse'],'on_rmse':on['ate']['rmse'],
            'ate_non_degrading':on['ate']['rmse']<=off['ate']['rmse'],
            'all_inlier_gain_fraction':on['static_inliers']['mean']/off['static_inliers']['mean']-1,
            'on_trigger_ids_off_mean_static':statistics.mean(float(r['static_after']) for r in matched_off) if matched_off else 0,
            'on_trigger_ids_off_mean_inliers':statistics.mean(float(r['static_inliers']) for r in matched_off) if matched_off else 0,
            'on_trigger_mean_inliers':on['compensation']['triggered_mean']['static_inliers'],
            'on_recently_lost_frames':on['tracking_states'].get('3',0),'on_lost_frames':on['tracking_states'].get('4',0),
        }
    (a.output/'validation.json').write_text(json.dumps({'runs':summaries,'comparisons':comparisons},indent=2)+'\n')

if __name__=='__main__':main()
