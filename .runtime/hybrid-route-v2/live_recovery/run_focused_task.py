"""Separate explicit C0 launcher; default task_trial has no experimental backend."""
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
        help='Existing local worker or remote bridge status directory; no implicit model start')
    parser.add_argument('--focused-terminal-recovery', action='store_true', default=False)
    parser.add_argument('--direct-molmo', action='store_true')
    parser.add_argument('--direct-compile-recovery', action='store_true')
    parser.add_argument('--terminal-acceptance', action='store_true')
    parser.add_argument('--depth-profile', type=Path)
    parser.add_argument('--depth-profile-sha256')
    parser.add_argument('--audit-budget-s', type=float, default=40.)
    parser.add_argument('--bounded-measurement', action='store_true')
    parser.add_argument('--effect-acceptance',action='store_true',help='Explicit source-bound effect review before failure propagation; no A prompt change')
    parser.add_argument('--recovery-provider',choices=['campus','local'],default='campus')
    parser.add_argument('--recovery-model',default='gpt-4o')
    parser.add_argument('--recovery-env',type=Path)
    args, trial_args = parser.parse_known_args()
    if trial_args[:1]==['--']:
        trial_args = trial_args[1:]
    if args.focused_terminal_recovery and (args.direct_molmo or args.direct_compile_recovery):
        parser.error('--focused-terminal-recovery is mutually exclusive with --direct-molmo/--direct-compile-recovery')
    if args.focused_terminal_recovery and args.terminal_acceptance:
        parser.error('--focused-terminal-recovery already selects its sole C0; omit --terminal-acceptance')
    if args.direct_compile_recovery and not args.direct_molmo:
        parser.error('--direct-compile-recovery requires --direct-molmo')
    if args.recovery_provider=='local' and (args.focused_terminal_recovery or args.direct_molmo) and args.worker is None:
        parser.error('An explicit --worker is required for experimental recovery')
    if args.terminal_acceptance:
        parser.error('Use the original run_task.py for numerical-pool --terminal-acceptance')
    if bool(args.depth_profile)!=bool(args.depth_profile_sha256):
        parser.error('An explicit profile requires its separately verified SHA256')
    if args.depth_profile and hashlib.sha256(args.depth_profile.read_bytes()).hexdigest()!=args.depth_profile_sha256:
        parser.error('Depth profile bytes do not match the selected profile')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    # All conflicts above are rejected before importing/configuring runtime.
    from sketchik import runtime, task_trial
    original_configure = runtime.configure
    installed = {}

    def configure_then_install(*positional, **kwargs):
        configured = original_configure(*positional, **kwargs)
        recovery = None
        if args.focused_terminal_recovery or args.direct_molmo:
            if backend_factory is not None:
                factory = backend_factory
            elif args.focused_terminal_recovery:
                from focused_terminal import FocusedTerminalCoordinator
                factory = FocusedTerminalCoordinator
            else:
                from direct_recovery import DirectCoordinator
                factory = DirectCoordinator
            options = dict(worker=args.worker, profile=args.depth_profile,
                profile_sha256=args.depth_profile_sha256, audit_budget_s=args.audit_budget_s,
                include_terminal=False)
            if args.direct_molmo:
                options['allow_compile_failures'] = args.direct_compile_recovery
            if backend_factory is not None:
                options.update(focused_terminal_recovery=args.focused_terminal_recovery,
                    direct_molmo=args.direct_molmo)
            if args.recovery_provider=='campus':
                from campus_choice import CampusChoice
                from direct_recovery import decode
                options['choose']=CampusChoice(model=args.recovery_model,settings_path=args.recovery_env,decoder=decode if args.direct_molmo else None)
            recovery = factory(**options)
        if recovery is None and not args.bounded_measurement:
            return configured
        from sketchik import single_agent
        original = single_agent.run_single_agent

        def enabled(*positional, **kwargs):
            if args.effect_acceptance:
                from effect_review_loader import make_effect_reviewer
                kwargs['experimental_effect_reviewer']=make_effect_reviewer(args.recovery_model,args.recovery_env)
            if recovery is not None:
                if 'experimental_recovery' in kwargs:
                    raise ValueError('A recovery backend was already supplied')
                kwargs['experimental_recovery'] = recovery
            if args.bounded_measurement:
                from bounded_measurement import bounded_measurement
                hub = positional[0] if positional else kwargs.get('hub')
                if hub is None or not hasattr(hub, 'executor'):
                    raise ValueError('--bounded-measurement requires the actual single-A hub.executor')
                with bounded_measurement(hub.executor, emit=hub.emit):
                    return original(*positional, **kwargs)
            return original(*positional, **kwargs)

        installed.update(module=single_agent, original=original)
        single_agent.run_single_agent = enabled
        return configured

    runtime.configure = configure_then_install
    previous = sys.argv
    sys.argv = ['sketchik.task_trial', *trial_args]
    try:
        task_trial.main()
    finally:
        runtime.configure = original_configure
        if installed:
            installed['module'].run_single_agent = installed['original']
        sys.argv = previous


if __name__=='__main__':
    main()
