"""Explicit isolated launcher for an original-A failure cleanup experiment."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'src'),str(HERE.parent/'authored-cleanup-v1'),str(HERE)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',type=Path,required=True)
    p.add_argument('--a-state',type=Path,required=True,
        help='Actual persistent A supervisor state; B waits for verified idle')
    p.add_argument('--bounded-measurement',action='store_true')
    args,trial_args=p.parse_known_args()
    if trial_args[:1]==['--']:trial_args=trial_args[1:]
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ.setdefault(key,'1')
    from sketchik import runtime,task_trial
    original_configure=runtime.configure
    installed={}
    def configure_then_install(*pos,**kw):
        configured=original_configure(*pos,**kw)
        from sketchik import single_agent
        from authored_cleanup import install_failure_cleanup
        from authored_cleanup_coordinator import AuthoredCleanupCoordinator
        from local_choice import LocalChoice,write
        from contextlib import ExitStack
        original=single_agent.run_single_agent
        local_choice=LocalChoice(args.worker)
        def serialized_choice(request,folder,candidates):
            pending=Path(folder).parent/'waiting-for-A-idle.json'
            write(pending,dict(source='actual supervisor A state',state_path=str(args.a_state),
                robot_actions=0,model_calls=0))
            while True:
                try:
                    state=json.loads(args.a_state.read_text())
                except (OSError,ValueError):
                    state={}
                if state.get('busy') is False:
                    break
                time.sleep(.2)
            write(pending,dict(status='verified_idle',actual_supervisor_state=state,
                robot_actions=0,model_calls=0))
            return local_choice(request,folder,candidates)
        backend=AuthoredCleanupCoordinator(choose=serialized_choice)
        def run(*pos,**kw):
            if 'experimental_recovery' in kw:
                raise ValueError('An experimental backend already exists')
            kw['experimental_recovery']=backend
            with ExitStack() as stack:
                stack.enter_context(install_failure_cleanup(enabled=True))
                if args.bounded_measurement:
                    from bounded_measurement import bounded_measurement
                    hub=pos[0] if pos else kw['hub']
                    stack.enter_context(bounded_measurement(hub.executor,emit=hub.emit))
                return original(*pos,**kw)
        installed.update(module=single_agent,original=original)
        single_agent.run_single_agent=run
        return configured
    runtime.configure=configure_then_install
    previous=sys.argv
    try:
        sys.argv=['sketchik.task_trial',*trial_args]
        task_trial.main()
    finally:
        runtime.configure=original_configure
        if installed:
            installed['module'].run_single_agent=installed['original']
        sys.argv=previous


if __name__=='__main__':main()
