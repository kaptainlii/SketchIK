"""Freeze sources, start one campus Task3, then one owned local 8B worker.

No subagent, automatic provider fallback, old task dialogue or prior trajectory
is supplied to either planner. Ordinary empty-GPU preflight precedes ML loading.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, shutil, subprocess, sys, time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=HERE.parent
GPU='GPU-d3ae1b42-968e-7d78-e774-7626c1233431'
OUT=Path('/media/wsqlab/Expansion/wsqlab_home/sketchik-artifacts/fresh-task3-campus-fast-route-20261201-v1')
PYTHON=ROOT/'.venv-grasp/bin/python'
MODEL_PYTHON=Path('/media/wsqlab/more/kaptainiii/projects/AsyncSketch/.venv-rpent/bin/python')

def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',type=int,choices=(3,9),default=3)
    args=parser.parse_args()
    OUT=Path('/media/wsqlab/Expansion/wsqlab_home/sketchik-artifacts')/f'fresh-task{args.task}-campus-fast-route-20261201-v1'
    OUT.mkdir(exist_ok=False)
    link=BASE/OUT.name
    link.symlink_to(OUT,target_is_directory=True)
    began=time.time()
    processes={}
    worker=None
    trial=None
    def start(name,argv,env,cwd):
        proc=subprocess.Popen([str(x)for x in argv],env=env,cwd=cwd,
            stdout=(OUT/(name+'.log')).open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
        processes[name]={'pid':proc.pid,'start_ticks':Path(f'/proc/{proc.pid}/stat').read_text().split()[21],
            'argv':[str(x)for x in argv],'started_at':time.time()}
        save('processes.json',processes)
        return proc
    try:
        spec=importlib.util.spec_from_file_location('source_packager',BASE/'focused-terminal-live-v1/prepare_sources.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        files=set(module.source_files())|set(HERE.glob('*.py'))
        files.update((ROOT/'src').rglob('*.py'))
        files.update((ROOT/'prompts').glob('*.md'))
        files.update([ROOT/'README.md',ROOT/'AGENTS.md',ROOT/'single_a_instructions_review.md'])
        source=OUT/'source-root'
        manifest={}
        for path in sorted(files):
            relative=path.relative_to(ROOT)
            assert path.suffix in ('.py','.sh','.md')
            target=source/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            data=path.read_bytes();target.write_bytes(data)
            manifest[str(relative)]=hashlib.sha256(data).hexdigest()
        config=ROOT/'.runtime/libero_pro/config.yaml'
        (source/'.runtime/libero_pro').mkdir(parents=True,exist_ok=True)
        shutil.copy2(config,source/'.runtime/libero_pro/config.yaml')
        save('source-sha256.json',manifest)
        save('registration-before-launch.json',dict(created_at=began,
            model='gpt-6.1-sol',reasoning='low',api='existing campus Responses; native tools',
            task=args.task,suite='libero_10',seed=0,init_state_id=0,
            source_files=len(manifest),source_manifest_sha256=hashlib.sha256((OUT/'source-sha256.json').read_bytes()).hexdigest(),
            mode='IK-only; T1 then two visual same-full-goal posture proposals selected by local Molmo2-8B; failed child returns same A',
            max_shown_candidates=2,numerical_budget_s=1.5,soft_evidence_budget_s=1.,
            old_dialogue_or_trajectory_given_to_models=False,task_specific_prompt_added=False,
            terminal_acceptance=False,new_release_authority=False,hard_point_cloud_gate=False,
            subagents=False,automatic_provider_fallback=False,
            evaluation='official private outcomes, actual child convergence, whole task and redraw accounting; do not claim general stability from one run'))
        save('gpu-before.json',{'query':subprocess.check_output(['nvidia-smi',
            '--query-gpu=uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)})
        env=os.environ.copy()
        for name in ('HTTP_PROXY','http_proxy','HTTPS_PROXY','https_proxy'):env[name]='http://127.0.0.1:18771'
        for name in ('ALL_PROXY','all_proxy','SKETCHIK_API_KEY','SKETCHIK_BASE_URL','SKETCHIK_MODEL','SKETCHIK_REASONING','SKETCHIK_API_FORMAT'):
            env.pop(name,None)
        env.update(PYTHONPATH=str(source/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
            MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',no_proxy='localhost,127.0.0.1,::1',
            NO_PROXY='localhost,127.0.0.1,::1')
        worker_dir=OUT/'molmo';worker_dir.mkdir()
        shutil.copy2(ROOT/'.runtime/molmo-local-single3090-v3/worker.py',worker_dir/'worker.py')
        argv=[PYTHON,source/'.runtime/hybrid-route-v2/fast-semantic-route-v1/run_trial.py',
            '--worker',worker_dir,'--bounded-measurement','--',
            '--suite','libero_10','--task',str(args.task),'--seed','0','--init-state','0','--gpu-uuid',GPU,
            '--observation-size','512','--adaptive-table-scan','--async-planning','--completion-diagnostic',
            '--max-episode-steps','9000','--max-turns','30','--max-tool-calls','100','--max-subtasks','20',
            '--max-route-points','6','--image-jpeg-quality','95','--reference-exact-images','--a-image-window',
            '--a-context-window','--api-max-tokens','65536','--api-timeout-s','180',
            '--env-file',ROOT/'.runtime/hkust-aigc.env','--output',OUT/'trial']
        trial=start('trial',argv,env,source)
        while not (OUT/'trial/metadata.json').exists():
            if trial.poll() is not None:raise RuntimeError('Trial stopped before metadata; inspect trial.log')
            time.sleep(.2)
        model_env=env.copy();model_env.update(CUDA_VISIBLE_DEVICES=GPU,CUDA_DEVICE_ORDER='PCI_BUS_ID')
        model_env.pop('MUJOCO_GL',None)
        worker=start('molmo',[MODEL_PYTHON,'-u',worker_dir/'worker.py'],model_env,ROOT)
        while True:
            if (worker_dir/'status.json').exists():
                state=json.loads((worker_dir/'status.json').read_text())
                if state['status']=='ready':break
                if state['status']=='failed':raise RuntimeError('Worker preflight/loading failed; trial remains independently recorded')
            if worker.poll() is not None:raise RuntimeError('Worker stopped while loading')
            time.sleep(.3)
        save('ready.json',dict(trial_pid=trial.pid,worker_pid=worker.pid,created_at=time.time(),
            no_other_processes_stopped=True,subagents=False))
        while trial.poll() is None:
            save('supervision.json',dict(trial_pid=trial.pid,worker_pid=worker.pid,
                trial_live=True,worker_live=worker.poll() is None,elapsed_s=time.time()-began,observed_at=time.time()))
            time.sleep(2)
        save('finished.json',dict(trial_returncode=trial.returncode,elapsed_s=time.time()-began,
            finished_at=time.time(),read_result='trial/result.json; no controller task-success inference'))
    except Exception as exc:
        save('controller-error.json',dict(error_type=type(exc).__name__,error=str(exc),
            time=time.time(),trial_live=trial is not None and trial.poll() is None))
        raise
    finally:
        # Only the worker started here is owned. Never terminate other jobs or
        # a still-running simulator because the supervisor encountered an error.
        if worker is not None and worker.poll() is None and (trial is None or trial.poll() is not None):
            (OUT/'molmo/stop').write_text('Owning trial ended; graceful worker shutdown.\n')

if __name__=='__main__':main()
