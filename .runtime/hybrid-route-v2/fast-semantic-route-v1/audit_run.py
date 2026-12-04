"""Post-run evidence accounting only; no model, robot or outcome reinterpretation."""
from pathlib import Path
import argparse, hashlib, json, time

def read(path):return json.loads(path.read_text())
def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args()
    root=args.run.resolve();trial=root/'trial'
    result=read(trial/'result.json')
    assert (root/'finished.json').exists(),'Do not audit an unconfirmed live trial as terminal'
    source=root/'source-root';manifest=read(root/'source-sha256.json')
    for name,expected in manifest.items():
        assert hashlib.sha256((source/name).read_bytes()).hexdigest()==expected,name
    receipts=[]
    for path in sorted((trial/'agent_public/receipts').glob('sketch_*.json')):
        row=read(path);r=row['receipt'];origin=row['dispatch_origin']
        B=isinstance(origin,dict) and origin.get('kind')=='experimental_local_recovery'
        receipts.append(dict(batch=row['batch'],source_step=r.get('source_step'),
            origin='B_program_child'if B else 'same_A',complete=r.get('commands_completed'),
            failed_index=r.get('failed_step_index'),failure=r.get('failure'),
            compile_rejected=r.get('binding_failure')is not None,
            actions=[dict(primitive=s.get('primitive'),intent=s.get('intent'),
                converged=s.get('result',{}).get('converged'),physical_steps=s.get('result',{}).get('actions'),
                position_error_m=s.get('result',{}).get('position_error_m'))for s in r.get('steps',[])]))
    cases=[]
    for folder in sorted((trial/'experimental_local_recovery').glob('*')):
        case=dict(case=folder.name)
        for filename,key in [('model-choice.json','choice'),('summary.json','result'),
            ('defer.json','not_offered'),('proposals/fast-preparation-timing.json','preparation')]:
            if(folder/filename).exists():case[key]=read(folder/filename)
        cases.append(case)
    first_success_wall=None;last_physics=None;timeline=[]
    first=result.get('official_success_first_step')
    for line in(trial/'events.jsonl').open():
        row=json.loads(line)
        if row.get('event')=='physics_step':
            last_physics={k:row.get(k)for k in ['step','wall_elapsed_s']}
            if row['step']==first:first_success_wall=row['wall_elapsed_s']
        elif row.get('event')in ['single_a_actions_finished','experimental_local_recovery_finished']:
            timeline.append({k:row.get(k)for k in ['event','wall_elapsed_s','batch','source_step','commands_completed']})
    gens=[r['choice']for r in cases if r.get('choice',{}).get('generation_attempted')is True]
    audit=dict(recorded_at=time.time(),status=result['status'],official_final=result['official_task_success'],
        official_first_step=first,official_first_wall_s=first_success_wall,last_physics=last_physics,
        raw_wall_s=result['wall_s'],wall_with_accounting_s=result['wall_with_accounting_s'],
        network_pause_s=result['api_operator_pause_wall_s'],deductions_s=0,
        high_A_batches=sum(r['origin']=='same_A'for r in receipts),
        B_child_batches=sum(r['origin']=='B_program_child'for r in receipts),
        B_generation_calls=len(gens),B_generation_s=sum(r.get('generation_s',0)for r in gens),
        B_selected=sum(r.get('decision')=='select'for r in gens),
        B_deferred=sum(r.get('decision')=='defer'for r in gens),
        B_original_failed_goals_restored=sum(c.get('result',{}).get('original_parent_goal_reached')is True for c in cases),
        B_entire_child_sequences_completed=sum(c.get('result',{}).get('commands_completed')is True for c in cases),
        A_api_attempts=result['usage_accounting']['total_requests'],
        async_dispatched=result['async_planning']['program_continuations'],
        async_complete=result['async_planning']['program_continuations_completed'],
        source_files_verified=len(manifest),receipts=receipts,local_recoveries=cases,timeline=timeline,
        interpretation='B参与选择并恢复原路点不证明优于程序排名或稳定减少整任务重画；局部命令到位与官方任务成功分开记录。')
    (root/'result-audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob('*')if p.is_file()and p.name not in ['all-files-sha256.json','post-run-verification.json']}
    (root/'all-files-sha256.json').write_text(json.dumps(files,sort_keys=True,indent=2)+'\n')
    for name,expected in files.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
    summary={k:v for k,v in audit.items()if k not in ['receipts','local_recoveries','timeline']}
    summary.update(verified_files=len(files),all_original_evidence_kept=True)
    (root/'post-run-verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
