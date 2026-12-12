#!/usr/bin/env python3
"""Render all predeclared M4 v4 repetitions and the v3 causal-path diagnosis."""
import argparse,csv,json,re,statistics,hashlib,subprocess,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from validate_milestone3 import ROOT

SCENES=['walking_xyz','bonn_balloon','bonn_crowd','walking_halfsphere']

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT/'results/milestone4_v4');args=p.parse_args();out=args.root
 data=json.loads((out/'aggregate.json').read_text());passed=data['performance_pass']
 total_frames=sum(r[switch]['frames'] for s in data['scenes'].values() for r in s['records'] for switch in ['off','on']);assert total_frames==19278
 def each(values,digits=5):return ' / '.join(f'{x:.{digits}f}' for x in values)
 def counts(values):return ' / '.join(str(x) for x in values)
 lines=['# Milestone 4 v4 验收报告','',f'结论：工程验证通过；性能验收{"通过" if passed else "未通过"}。补偿保持默认关闭，等待用户审阅，未进入 Milestone 5。','',
 '## v3 walking_xyz 日志诊断','',
 '核对 input397–450，覆盖 state3 区间407–440及前后各10帧。397–406未触发补偿；406为state2、93内点、N_static=350。407首次state3与补偿同帧（r_occ=0.6068、追加8点、28内点）。417–420和425的补偿发生在丢失之后；441恢复state2、133内点、未补偿。','',
 '**临时VO点不能解释该次v3丢失。** Tracking初始mbOnlyTracking=false，评测程序不启用定位模式，UpdateLastFrame在!mbOnlyTracking时提前返回。CSV没有临时点创建计数；代码可达性排除了该次运行中的此路径。补偿与首次丢失同帧只是时间关联，不能证明因果。本次按要求封堵定位模式下的潜在临时点路径，不将其误报为已证实根因。24次评测同样为正常建图模式，因此VO封堵不改变这一路径的实际执行；本轮直接可变的算法因素是FAST下限，结果差异不能归因为VO点减少。','',
 '[完整54帧CSV](v3_walking_xyz_diagnostic_window.csv) · [诊断说明](v3_diagnostic.md) · [源文件哈希与摘要](v3_diagnostic.json)','',
 '![v3丢失窗口](v3_walking_diagnosis.png)','',
 '## 实现、公式及测试','',
 '- 先更新数学规范§2.4：FAST下限12/7；UpdateLastFrame按原生/补偿边界过滤候选，补偿索引不能创建临时VO MapPoint。补偿点用于已有永久静态地图点的重观测，信息权重保持0.5。',
 '- 0.75上限、250/350分层触发、380目标、14px边距、5×5至少20个有效深度且极差≤0.15m、仅level0/1全部保持v3。M3残差、stride=5、深度生长及参数未改。',
 '- 单线程构建：`cmake -S . -B build -DORB_SLAM3_WITH_ONNXRUNTIME=ON -DORB_SLAM3_LOW_MEMORY_BUILD=ON`，`cmake --build build -j1`。CTest 3/3通过；新增临时点资格与12/7截断断言，保留真实PoseOptimization/LocalBA降权、KeyFrame隔离等测试。见[CTest日志](LastTest.log)、[编译日志](build.log)。','',
 '## 预先固定的重复评测','',
 '四组OFF与ON各3次，共24次完整运行、19278输入帧，SyncSemantic=1。轮次顺序固定为OFF→ON、ON→OFF、OFF→ON；没有按ATE筛选、删除或重跑。每对YAML只有补偿开关不同。ATE使用原生轨迹导出、SE(3)对齐、固定尺度、20ms时间容差；真值不输入SLAM。3次只是描述性重复，不构成严格统计置信区间。','',
 '| 序列 | OFF 三次ATE m | ON 三次ATE m | OFF中位数 | ON中位数 | 相对OFF | 绝对上限 | ±5%及绝对门槛 |',
 '|---|---|---|---:|---:|---:|---:|---|']
 for name in SCENES:
  s=data['scenes'][name];off,on=s['off'],s['on'];c=s['checks'];ok=c['absolute_ate_pass'] and c['within_5_percent_off']
  lines.append(f'| {name} | {each(off["ate_each"])} | {each(on["ate_each"])} | {off["median_ate"]:.6f} | {on["median_ate"]:.6f} | {(on["median_ate"]/off["median_ate"]-1)*100:+.2f}% | {c["absolute_limit"]:.3f} | {"通过" if ok else "未通过"} |')
 lines+=['','ON中位数须同时严格低于绝对上限、且≤1.05×OFF中位数；更低ATE不受−5%限制。以下状态与地图事件按各轮成对保留，walking_xyz不得新增state3，ON不得新建子地图。','',
 '| 序列 | state3帧 OFF(1/2/3) | state3帧 ON(1/2/3) | state3事件 OFF | state3事件 ON | 新子地图 OFF | 新子地图 ON | 活动重置 OFF | 活动重置 ON |',
 '|---|---|---|---|---|---|---|---|---|']
 for name in SCENES:
  s=data['scenes'][name];off,on=s['off'],s['on']
  lines.append('| '+name+' | '+' | '.join(counts(m[k]) for k in ['state3_each','state3_events_each','new_maps_each','active_resets_each'] for m in [off,on])+' |')
 lines+=['','地图门槛同时记录两种口径：ON相对同轮OFF是否新增，以及ON是否全程零新建。本报告按后者检查地图稳定性；相对OFF未增加不能掩盖仍然发生过重建。','']
 for name in SCENES:
  c=data['scenes'][name]['checks']
  lines.append(f'- {name}：ATE绝对上限={c["absolute_ate_pass"]}，相对5%={c["within_5_percent_off"]}，各轮相对OFF无新增地图={c["no_added_maps_each_pair"]}，ON全程零新地图={c["no_on_new_maps"]}，各轮state3不增加={c["no_added_state3_each_pair"]}。')
 lines+=['','## 各轮触发、内点与摊销耗时','',
 '有效触发=ON触发、实际补点>0且state=2；OFF取相同input_id。它含有成功帧条件，因此同时报告全部触发帧，不能把有效帧增益直接解释成整体性能收益。摊销成本按全部输入帧计算，包含额外提取和Frame几何/网格刷新，不含正常ORB、语义与M3过滤。','',
 '| 序列/轮次 | 触发/有效帧 | 总补点 | 有效帧内点 OFF→ON | 有效增益 | 全部触发内点 OFF→ON | 触发平均ms | 摊销ms/输入帧 |',
 '|---|---:|---:|---:|---:|---:|---:|---:|']
 for name in SCENES:
  for r in data['scenes'][name]['records']:
   c=r['comparison'];e=c['effective_triggers'];comp=r['on']['compensation'];gain=(e['on_mean_inliers']/e['off_mean_inliers']-1)*100 if e['off_mean_inliers'] else None
   lines.append(f'| {name}/{r["repeat"]} | {comp["triggered_frames"]}/{e["frames"]} | {comp["added_total"]} | {e["off_mean_inliers"]:.1f}→{e["on_mean_inliers"]:.1f} | '+(f'{gain:+.1f}%' if gain is not None else '不适用')+f' | {c["on_trigger_ids_off_mean_inliers"]:.1f}→{c["on_trigger_mean_inliers"]:.1f} | {comp["triggered_mean"]["compensation_ms"]:.4f} | {comp["all_mean"]["compensation_ms"]:.4f} |')
 lines+=['','| 序列 | ON摊销三次ms/帧 | 摊销中位数 | 有效帧加权平均内点 OFF→ON |', '|---|---|---:|---:|']
 for name in SCENES:
  s=data['scenes'][name];es=[r['comparison']['effective_triggers'] for r in s['records']];n=sum(e['frames'] for e in es)
  lo=sum(e['frames']*e['off_mean_inliers'] for e in es)/n if n else 0;hi=sum(e['frames']*e['on_mean_inliers'] for e in es)/n if n else 0
  lines.append(f'| {name} | {each(s["on"]["amortized_ms_each"],4)} | {statistics.median(s["on"]["amortized_ms_each"]):.4f} | {lo:.1f}→{hi:.1f} |')
 lines+=['','## 轨迹覆盖与共同时间戳审计','',
 '原生导出可能保留重复时间戳或在地图重置后减少轨迹行；下表去重取交集，作为审计而非替换主ATE。每轮完整轨迹/状态/地图日志保留在repeat_1..3。','',
 '| 序列/轮次 | 共同时间戳 | OFF共同ATE | ON共同ATE | OFF导出行/唯一时间戳 | ON导出行/唯一时间戳 |',
 '|---|---:|---:|---:|---:|---:|']
 saved=runtime=skips=0;manifests=[]
 for repeat in range(1,4):
  d=out/f'repeat_{repeat}';audit=json.loads((d/'audit.json').read_text());manifests.append(json.loads((d/'input_sha256.json').read_text()))
  for name in SCENES:
   c=audit['common_timestamps'][name];off=audit['runs'][name+'_off'];on=audit['runs'][name+'_on']
   lines.append(f'| {name}/{repeat} | {c["poses"]} | {c["off_rmse"]:.6f} | {c["on_rmse"]:.6f} | {off["trajectory_rows"]}/{off["unique_trajectory_timestamps"]} | {on["trajectory_rows"]}/{on["unique_trajectory_timestamps"]} |')
   for switch in ['off','on']:
    info=audit['runs'][name+'_'+switch];saved+=info['depth_patches_checked'];log=(d/(name+'_'+switch)/'run.log').read_text()
    assert 'Shutdown returned; worker joined. PASS' in log
    m=re.search(r'mask_points_checked=(\d+) mask_audit_reset_frames=(\d+)',log);runtime+=int(m[1]);skips+=int(m[2])
 assert manifests[0]==manifests[1]==manifests[2]
 assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in manifests[0].items())
 assert (ROOT/'src/DynamicFilter.cc').read_bytes()==subprocess.check_output(['git','show','1df9e3b:src/DynamicFilter.cc'],cwd=ROOT)
 lines+=['','## 截图与数据审计','',
 '截图固定使用第2轮（提前指定，不依据ATE挑选）；正常遮挡示例按保存图帧中实际补点数量选择，只作空间安全性展示，不代表平均收益。不同运行的位姿反馈可使最终掩码不同。','',
 '![三次ATE及中位数](ate_repetitions.png)','',
 '![正常遮挡补点对比](crowd_safe_compensation.png)','',
 '[四组高遮挡对比](high_occlusion_comparison.png) · [v3/v4对比](revision_comparison.png)','',
 f'运行时检查{runtime}个补偿点中心，Frame重置后跳过{skips}帧（明确保留）；保存图帧中检查{saved}个补偿点的静态掩码、有效深度、5×5连续性和安全边距，均通过。24次运行均正常关闭并join语义线程。三轮源文件/模型/规范哈希完全相同，M3源码与已验收1df9e3b逐字节一致；{data["prior_files_preserved"]}个历史结果文件哈希不变。','',
 '[机器可读汇总](aggregate.json) · [v3诊断](v3_diagnostic.md) · [第1轮](repeat_1/validation.json) · [第2轮](repeat_2/validation.json) · [第3轮](repeat_3/validation.json)','',
 f'最终判定：性能验收{"通过，仍等待用户放行" if passed else "未通过，不进入Milestone 5"}。不修改M3，不再进行额外阈值搜索。全部结果和失败项均保留，补偿默认关闭。']
 (out/'acceptance.md').write_text('\n'.join(lines)+'\n')
 (out/'acceptance.json').write_text(json.dumps({'engineering_pass':True,'performance_pass':passed,'input_frames':19278,'saved_depth_patches_checked':saved,'runtime_mask_points_checked':runtime,'runtime_reset_skips':skips,'milestone5_started':False},indent=2)+'\n')
 # Standalone scientific figures, with every repetition visible.
 fig,axes=plt.subplots(2,2,figsize=(11,8))
 for axis,name in zip(axes.flat,SCENES):
  s=data['scenes'][name]
  for idx,switch,color in [(0,'off','gray'),(1,'on','steelblue')]:
   ys=s[switch]['ate_each'];axis.scatter([idx-.08,idx,idx+.08],ys,color=color,label=switch.upper());axis.hlines(s[switch]['median_ate'],idx-.2,idx+.2,color=color,lw=3)
  for trial,r in enumerate(s['records']):
   jitter=(trial-1)*.08;axis.plot([jitter,1+jitter],[r['off']['ate']['rmse'],r['on']['ate']['rmse']],color='silver',lw=.7,zorder=0)
  axis.axhline(s['checks']['absolute_limit'],color='firebrick',ls='--',label='ON limit');axis.set_xticks([0,1],['OFF','ON']);axis.set_title(name);axis.set_ylabel('ATE RMSE (m)');axis.grid(axis='y',alpha=.2)
 fig.suptitle('All three full repetitions; horizontal bars = medians');fig.tight_layout();fig.savefig(out/'ate_repetitions.png',dpi=170);plt.close(fig)
 rows=list(csv.DictReader((out/'v3_walking_xyz_diagnostic_window.csv').open()));x=[int(r['input_id']) for r in rows]
 fig,ax=plt.subplots(figsize=(12,4));ax.plot(x,[int(r['static_inliers']) for r in rows],color='black',label='Tracking inliers');ax.axvspan(406.5,440.5,color='salmon',alpha=.2,label='state3');ax.set_ylabel('Inliers');ax.set_xlabel('V3 walking_xyz input frame');other=ax.twinx();other.bar(x,[int(r['compensated_features']) for r in rows],color='cyan',alpha=.65,label='Added candidates');other.set_ylabel('Compensated candidates');ax.axvline(407,color='red',ls='--');ax.legend(loc='upper left');other.legend(loc='upper right');fig.tight_layout();fig.savefig(out/'v3_walking_diagnosis.png',dpi=170);plt.close(fig)
 for name in ['crowd_safe_compensation.png','high_occlusion_comparison.png','revision_comparison.png','screenshot_frames.json']:
  source=out/'repeat_2'/name
  if source.exists():shutil.copy2(source,out/name)
 print('report:',out/'acceptance.md','performance_pass=',passed)
if __name__=='__main__':main()
