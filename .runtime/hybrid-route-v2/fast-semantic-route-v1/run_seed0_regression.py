"""Authorized regression order: validate 3/9, ordinary 0..9, then swap 0..9.

Sequential native single-A trials, fixed source fingerprint, no silent retry or
provider change. Validation failure stops before the two complete suites.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,time,sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ARTIFACTS=Path('/media/wsqlab/Expansion/wsqlab_home/sketchik-artifacts')


def code_manifest():
    base=HERE.parent
    paths=set((ROOT/'src').rglob('*.py'))|set((ROOT/'prompts').glob('*.md'))|set(base.glob('*.py'))
    for name in ('live_recovery','unified-t2-v1','fast-semantic-route-v1','effect-followthrough-v1'):
        paths.update((base/name).glob('*.py'))
    paths.add(ROOT/'.runtime/libero_pro/config.yaml')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(paths)}


def trial_summary(path):
    result=json.loads((path/'trial/result.json').read_text())
    return dict(path=str(path),status=result.get('status'),official_task_success=result.get('official_task_success'),
        actions=result.get('actions'),raw_wall_s=result.get('wall_s'),
        network_excluded_wall_s=result.get('network_excluded_wall_s'),
        effective_wall_s=result.get('effective_wall_s'))


def registered_process_live(record):
    stat=Path('/proc')/str(record['pid'])/'stat'
    if not stat.exists():return False
    fields=stat.read_text().split()
    return fields[2]!='Z'and fields[21]==record['start_ticks']


def supervise_existing(path,save):
    """Reattach only to the registered process; never recreate its simulator."""
    processes=json.loads((path/'processes.json').read_text())
    record=processes['trial']
    sys.path[:0]=[str(ROOT/'src'),str(HERE.parent/'live_recovery')]
    from network_supervision import NetworkSupervisor
    if registered_process_live(record):
        argv=(Path('/proc')/str(record['pid'])/'cmdline').read_bytes().split(b'\0')
        argv=[a.decode()for a in argv if a]
        if argv!=record['argv']:raise ValueError('Registered trial argv differs; no adoption')
    supervisor=NetworkSupervisor(path/'trial',ROOT/'.runtime/hkust-aigc.env')
    while registered_process_live(record):
        supervisor.tick()
        save('adopted-process.json',dict(path=str(path),pid=record['pid'],start_ticks=record['start_ticks'],
            simulator_restarted=False,actions_replayed=False,observed_at=time.time()))
        time.sleep(2)
    return 0 if(path/'trial/result.json').exists()else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--resume',action='store_true',help='Continue registered cases/processes; never replay or start an existing case again')
    parser.add_argument('--validation-order',choices=('3,9','9,3'),default='3,9')
    args=parser.parse_args()
    if Path(args.name).name!=args.name or args.name in ('.','..'):parser.error('Single output name required')
    out=ARTIFACTS/args.name;out.mkdir(exist_ok=args.resume)
    def save(name,value):
        target=out/name;temporary=target.with_suffix(target.suffix+'.tmp')
        temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(target)
    baseline=code_manifest()
    if args.resume:
        previous=json.loads((out/'source-before.json').read_text())
        changed=[p for p in set(previous)|set(baseline)if previous.get(p)!=baseline.get(p)]
        allowed={str(HERE.relative_to(ROOT)/p)for p in ('launch_campus_recovery.py','run_seed0_regression.py')}
        if any(p not in allowed and not Path(p).name.startswith('test_')for p in changed):
            raise ValueError('Execution/planning source changed; refuse mixed-source queue resume')
        save('resume-source.json',dict(manifest=baseline,orchestration_or_test_changes_only=changed,
            original_execution_process_preserved=True))
    else:save('source-before.json',baseline)
    plan=[dict(phase='validation',suite='libero_10',task=int(i))for i in args.validation_order.split(',')]
    plan.extend(dict(phase='ordinary',suite='libero_10',task=i)for i in range(10))
    plan.extend(dict(phase='swap',suite='libero_10_swap',task=i)for i in range(10))
    registration=dict(plan=plan,seed=0,init_state_id=0,source_fingerprint=hashlib.sha256(
        json.dumps(baseline,sort_keys=True).encode()).hexdigest(),A='gpt-6.1-sol low',B='gpt-4o',
        provider='existing campus Responses native tools',subagents=False,automatic_provider_fallback=False,
        observation_size=512,adaptive_scan=True,async_planning=True,unified_t2=True,transit_routes=True,
        network_policy='Exact live request recovery only; raw/effective times remain separate',
        success_policy='Official private outcome; no controller/model substitution',created_at=time.time())
    if args.resume:
        if json.loads((out/'registration.json').read_text())['plan']!=plan:raise ValueError('Registered case order differs')
    else:save('registration.json',registration)
    completed=json.loads((out/'results.json').read_text())if args.resume and(out/'results.json').exists()else[]
    if any(case['phase']=='validation'and case['official_task_success']is not True for case in completed):
        save('status.json',dict(status='validation_needs_review',completed=completed,
            whole_regression_suites_started=False));return
    for index,item in list(enumerate(plan))[len(completed):]:
        if (out/'STOP').exists():save('status.json',dict(status='stopped_before_next_trial',completed=completed));return
        if code_manifest()!=baseline:save('status.json',dict(status='source_changed',completed=completed));return
        name=f'{args.name}-{index:02d}-{item["phase"]}-task{item["task"]}'
        path=ARTIFACTS/name
        argv=[str(ROOT/'.venv-grasp/bin/python'),str(HERE/'launch_campus_recovery.py'),
            '--unified-t2','--transit-routes','--suite',item['suite'],'--task',str(item['task']),'--run-name',name]
        if path.exists():
            if not args.resume:raise FileExistsError('Existing case is not automatically overwritten or repeated')
            save('status.json',dict(status='supervising_existing_trial',index=index,case=item,
                path=str(path),completed=completed,observed_at=time.time()))
            returncode=supervise_existing(path,save)
        else:
            with (out/f'{index:02d}-launcher.log').open('xb')as log:
                process=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                while process.poll()is None:
                    save('status.json',dict(status='running',index=index,case=item,
                        launcher_pid=process.pid,path=str(path),completed=completed,observed_at=time.time()))
                    time.sleep(5)
            returncode=process.returncode
        if returncode!=0 or not(path/'trial/result.json').exists():
            save('status.json',dict(status='trial_process_failed',index=index,case=item,
                returncode=returncode,path=str(path),completed=completed));return
        result=trial_summary(path);completed.append({**item,**result});save('results.json',completed)
        if item['phase']=='validation'and result['official_task_success']is not True:
            save('status.json',dict(status='validation_needs_review',completed=completed,
                whole_regression_suites_started=False));return
        raw=json.loads((path/'trial/result.json').read_text())
        # Do not turn an ended authentication/transport failure into a new
        # task, simulator or request. The child owns live-network recovery.
        if any(word in str(raw.get('status','')).lower()for word in ('network','transport','api_error','model_error')):
            save('status.json',dict(status='infrastructure_needs_review',completed=completed));return
    save('status.json',dict(status='all_cases_finished',completed=completed,
        source_unchanged=code_manifest()==baseline,finished_at=time.time()))


if __name__=='__main__':main()
