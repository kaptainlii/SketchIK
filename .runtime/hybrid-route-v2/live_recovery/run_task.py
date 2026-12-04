"""Explicit experiment wrapper around the sole sketchik.task_trial entry."""
from pathlib import Path
import argparse
import hashlib
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/'src'), str(HERE), str(HERE.parent)]


def main(*, backend_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path,
        help='Existing local Molmo GPU worker directory; never start a model implicitly')
    parser.add_argument('--depth-profile', type=Path)
    parser.add_argument('--depth-profile-sha256')
    parser.add_argument('--audit-budget-s',type=float,default=40.)
    parser.add_argument('--terminal-acceptance',action='store_true',
        help='Also offer an explicit model-reviewed actual-terminal C0 child')
    parser.add_argument('--direct-molmo',action='store_true',
        help='Experimental T2: Molmo directly revises remaining move poses; no program route pool')
    parser.add_argument('--direct-compile-recovery',action='store_true',
        help='Explicit direct-mode experiment: also offer bound zero-dispatch IK compile failures to B')
    parser.add_argument('--bounded-measurement',action='store_true',
        help='Explicit experiment: separate proven out-of-hard-limit measured q from legal seed/hold commands on the actual single-A executor')
    parser.add_argument('--unified-t2',action='store_true',help='One pre-failure T2 for current-effect acceptance or same-goal route repair')
    parser.add_argument('--transit-routes',action='store_true',help='Explicit unified T2 experiment: same-full-goal transit detours')
    parser.add_argument('--effect-acceptance',action='store_true',help='Explicit source-bound effect review before failure propagation; no A prompt change')
    parser.add_argument('--recovery-provider',choices=['campus','local'],default='campus')
    parser.add_argument('--recovery-model',default='gpt-4o')
    parser.add_argument('--recovery-env',type=Path)
    args, trial_args = parser.parse_known_args()
    if trial_args[:1] == ['--']:
        trial_args = trial_args[1:]
    if args.recovery_provider=='local' and args.worker is None:
        parser.error('Local recovery requires --worker')
    if args.unified_t2 and (args.effect_acceptance or args.direct_molmo or args.terminal_acceptance):
        parser.error('Unified T2 replaces legacy effect/direct/terminal recovery callbacks')
    if args.transit_routes and not args.unified_t2:
        parser.error('--transit-routes requires --unified-t2')
    if args.direct_compile_recovery and not args.direct_molmo:
        parser.error('--direct-compile-recovery requires --direct-molmo')
    if bool(args.depth_profile) != bool(args.depth_profile_sha256):
        parser.error('An explicit profile requires its separately verified SHA256')
    if args.depth_profile and hashlib.sha256(args.depth_profile.read_bytes()).hexdigest()!=args.depth_profile_sha256:
        parser.error('Depth profile bytes do not match the selected profile')
    # This explicit experiment process has not imported NumPy/the task yet.
    # Respect existing user settings, and require no optional control package.
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ.setdefault(key,'1')
    # The numerical backend imports MuJoCo. Keep it out until the standard GPU
    # preflight has bound EGL; importing it here would invalidate that preflight.
    from sketchik import runtime, task_trial
    original_configure = runtime.configure
    installed = {}

    def configure_then_install(*positional, **kwargs):
        configured = original_configure(*positional, **kwargs)
        if backend_factory is None:
            if args.direct_molmo:
                from direct_recovery import DirectCoordinator
                factory=DirectCoordinator
            else:
                from coordinator import Coordinator
                factory = Coordinator
        else:
            factory = backend_factory
        from sketchik import single_agent
        original = single_agent.run_single_agent
        options=dict(worker=args.worker,profile=args.depth_profile,
            profile_sha256=args.depth_profile_sha256,audit_budget_s=args.audit_budget_s,
            include_terminal=args.terminal_acceptance)
        if args.direct_molmo:
            options['allow_compile_failures']=args.direct_compile_recovery
        if backend_factory is not None:options['direct_molmo']=args.direct_molmo
        if args.recovery_provider=='campus':
            from campus_choice import CampusChoice
            from direct_recovery import decode
            options['choose']=CampusChoice(model=args.recovery_model,settings_path=args.recovery_env,decoder=decode if args.direct_molmo else None)
        coordinator = factory(**options)

        def enabled(*positional, **kwargs):
            if args.effect_acceptance:
                from effect_review_loader import make_effect_reviewer
                kwargs['experimental_effect_reviewer']=make_effect_reviewer(args.recovery_model,args.recovery_env)
            if 'experimental_recovery' in kwargs:
                raise ValueError('A recovery backend was already supplied')
            if args.unified_t2:
                folder=Path(__file__).resolve().parent.parent/'unified-t2-v1'
                if str(folder)not in sys.path:sys.path.insert(0,str(folder))
                from unified_t2 import UnifiedT2
                kwargs['experimental_t2']=UnifiedT2(coordinator,choose=options.get('choose'),transit_routes=args.transit_routes)
            if args.bounded_measurement:
                # Import only after normal GPU/EGL setup. This option belongs
                # to the actual executor scope, never the FileChoice factory.
                from bounded_measurement import bounded_measurement
                hub = positional[0] if positional else kwargs.get('hub')
                if hub is None or not hasattr(hub, 'executor'):
                    raise ValueError('--bounded-measurement requires the actual single-A hub.executor')
                with bounded_measurement(hub.executor, emit=hub.emit):
                    return original(*positional, **kwargs, **({}if args.unified_t2 else{'experimental_recovery':coordinator}))
            return original(*positional, **kwargs, **({}if args.unified_t2 else{'experimental_recovery':coordinator}))

        installed.update(module=single_agent, original=original)
        single_agent.run_single_agent = enabled
        return configured

    runtime.configure = configure_then_install
    previous_argv = sys.argv
    sys.argv = ['sketchik.task_trial', *trial_args]
    try:
        task_trial.main()
    finally:
        runtime.configure = original_configure
        if installed:
            installed['module'].run_single_agent = installed['original']
        sys.argv = previous_argv


if __name__=='__main__':
    main()
