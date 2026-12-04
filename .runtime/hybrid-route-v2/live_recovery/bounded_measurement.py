"""Opt-in measured-q/seed/command separation on one MotionExecutor instance.

Never installs itself. In-range operations delegate unchanged. An out-of-range
entrance requires HoldCommands' existing bounded proof. Actual q/FK and semantic
targets stay unchanged; only the numerical seed and command trajectory entrance
use its legal projection. All compilation is motion-free. Use and dispatch only
inside this context on the robot-owning thread. Native gripper business logic
is retained; only its proven, frozen out-of-limit measured-q hold is adapted.
"""
from contextlib import contextmanager
from copy import deepcopy
import threading
from time import perf_counter
from types import MethodType

import numpy as np
from scipy.spatial.transform import Rotation

from hold_command import HoldCommands, _binding, _snapshot
from sketchik.kinematics import IKError, joint_trajectory, vector
from sketchik.motion_record import seal_motion, source_state, validate_motion, record_digest


DT = .05
MAX_VELOCITY = .6
MAX_ACCELERATION = 1.2


class BoundedMeasurementError(IKError):
    """Motion-free refusal suitable for explicit feedback to the same agent."""
    def __init__(self, code, reason):
        super().__init__(reason)
        self.feedback = {'event': 'bounded_measurement_rejected', 'code': code,
            'reason': reason, 'actions': 0, 'collision_checked': False,
            'scope': 'No action dispatched; no physical success inferred'}


def _reject(code, reason):
    raise BoundedMeasurementError(code, reason)


def _outside(ik, q):
    try:
        q = vector(q, 7, 'measured q')
        limits = np.asarray(ik.limits, float)
    except (AttributeError, TypeError, ValueError) as error:
        _reject('unknown_limits_or_measurement', str(error))
    if limits.shape != (7, 2) or not np.isfinite(limits).all():
        _reject('unknown_limits', 'Seven finite physical joint limits are required')
    return bool(np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]))


def _proof_identity(proof):
    """Keep the actual entrance/projection/static model; omit mutable IK q cache.

    Native numerical solves legitimately write ik.data.qpos. That cache is not
    the physical source and cannot be used as a stale dispatch prerequisite.
    """
    binding = {key: deepcopy(value) for key, value in proof['robot_binding'].items()
               if key != 'robot_only_qpos'}
    return {'source_state': proof['source_state'], 'robot_binding': binding,
        'measured_q_rad': proof['measured_q_rad'], 'joint_target_rad': proof['joint_target_rad'],
        'signed_correction_rad': proof['signed_correction_rad'],
        'measured_fk_pose': proof['measured_fk_pose'], 'command_fk_pose': proof['command_fk_pose'],
        'tolerances': proof['tolerances'], 'command_source': proof['command_source']}


def _command_checks(actual, commands, limits):
    commands = np.asarray(commands, float)
    if commands.ndim != 2 or commands.shape[1:] != (7,) or not len(commands) or not np.isfinite(commands).all():
        _reject('invalid_commands', 'A complete finite seven-joint command sequence is required')
    if np.any(commands < limits[:, 0]) or np.any(commands > limits[:, 1]):
        _reject('illegal_command', 'A rebuilt command exceeds strict physical limits')
    velocity = np.diff(np.vstack([actual, commands]), axis=0) / DT
    # Command rest-to-rest finite differences, including the true measured-q
    # entrance and final rest. These are not measured physical velocity limits.
    acceleration = np.diff(np.vstack([np.zeros(7), velocity, np.zeros(7)]), axis=0) / DT
    peak_v, peak_a = float(np.max(np.abs(velocity))), float(np.max(np.abs(acceleration)))
    if peak_v > MAX_VELOCITY:
        _reject('command_velocity_exceeded', 'Rebuilt trajectory exceeds existing .6 rad/s command bound')
    if peak_a > MAX_ACCELERATION:
        _reject('command_acceleration_exceeded', 'Rebuilt trajectory exceeds existing 1.2 rad/s² command bound')
    return {'dt_s': DT, 'maximum_velocity_rad_s': peak_v,
        'maximum_acceleration_rad_s2': peak_a, 'velocity_limit_rad_s': MAX_VELOCITY,
        'acceleration_limit_rad_s2': MAX_ACCELERATION,
        'scope': 'Rebuilt trajectory only, actual measured-q rest entrance (v0=0) and final rest; excludes handoff from preceding real setpoints and is not physical velocity/contact certification'}


class _Scope:
    def __init__(self, executor, emit):
        self.executor, self.emit = executor, emit
        self.owner = threading.get_ident()
        self.records = []
        self.consumed_gripper_holds = set()
        self.active_gripper_hold = False

    def record(self, event):
        self.records.append(deepcopy(event))
        if self.emit is not None:
            self.emit(deepcopy(event))

    def check_owner(self):
        if self.owner != threading.get_ident():
            _reject('wrong_thread', 'Requires the robot-owning execution thread')

    def proof(self):
        self.check_owner()
        result = HoldCommands(self.executor).compile(1)
        if not result['accepted']:
            _reject(result['code'], result['reason'])
        return result['artifact']

    def prepare(self, original, *args, **kwargs):
        state = source_state(self.executor.robot.state())
        if not _outside(self.executor.ik, state['q']):
            return original(*args, **kwargs)
        try:
            return self._prepare(original, state, *args, **kwargs)
        except BoundedMeasurementError as error:
            self.record(error.feedback)
            raise
        except Exception as error:
            refusal = BoundedMeasurementError('native_compilation_rejected', f'{type(error).__name__}: {error}')
            self.record(refusal.feedback)
            raise refusal from error

    def _prepare(self, original, state, *args, **kwargs):
        begin = perf_counter()
        proof = self.proof()
        if proof['source_state'] != state:
            _reject('entrance_changed', 'Source changed before numerical compilation')
        actual, projected = np.asarray(state['q']), np.asarray(proof['joint_target_rad'])
        limits = np.asarray(proof['robot_binding']['limits_rad'])
        projection_record = {'name': 'bounded measured-q to numeric-seed/command projection',
            'measurement_source': 'unchanged actual source_state.q',
            'raw_lower_hard_limit_violation_rad': np.maximum(limits[:, 0] - actual, 0.).tolist(),
            'raw_upper_hard_limit_violation_rad': np.maximum(actual - limits[:, 1], 0.).tolist(),
            'signed_projection_rad': (projected - actual).tolist(),
            'projected_q_rad': projected.tolist(), 'boundary_source': proof['robot_binding']['hold_projection_boundary_source'],
            'scope': 'Hypothesis within verified source FK and existing tolerances only; physical effect requires independent validation; no rebound/contact/safety classification'}
        ik, groups, calls, strict_solutions = self.executor.ik, [], [], {}
        original_solve, original_path = ik.solve, ik.cartesian_path

        def solve(this, position, orientation, seed):
            seed = vector(seed, 7, 'seed')
            numeric_seed = seed
            if _outside(ik, seed):
                if not np.array_equal(seed, actual):
                    _reject('unproved_seed', 'Only the exact bounded actual entrance may use a projected seed')
                numeric_seed = projected.copy()
            solution = original_solve(position, orientation, numeric_seed)
            solved = vector(solution.q, 7, 'IK solution')
            if _outside(ik, solved):
                _reject('illegal_solution', 'Native solve returned an out-of-limit joint solution')
            p, r = ik.fk(solved)
            pe = float(np.linalg.norm(p - np.asarray(position)))
            re = float((Rotation.from_matrix(r) * Rotation.from_quat(orientation).inv()).magnitude())
            if not pe < .0005 or not re < np.deg2rad(.5):
                _reject('strict_residual_failed', 'Native solution failed unchanged .5mm / .5deg FK recheck')
            calls.append({'position': np.asarray(position).tolist(),
                'quaternion_xyzw': np.asarray(orientation).tolist(),
                'original_seed_rad': seed.tolist(), 'numeric_seed_rad': numeric_seed.tolist(),
                'solution_q_rad': solved.tolist(), 'position_error_m': pe, 'rotation_error_rad': re})
            strict_solutions[id(solution)] = len(calls) - 1
            return solution

        def path(this, start_q, position, orientation, *path_args, **path_kwargs):
            # Deliberately pass actual start_q to the original path. Its first
            # FK, Cartesian interpolation and all targets retain that real pose.
            solutions = original_path(start_q, position, orientation, *path_args, **path_kwargs)
            if not solutions:
                _reject('empty_path', 'A complete original path is required')
            indices = []
            for solution in solutions:
                index = strict_solutions.get(id(solution))
                if index is None or not np.array_equal(solution.q, calls[index]['solution_q_rad']):
                    _reject('unverified_solution', 'Original path returned a solution without the unchanged strict FK check')
                indices.append(index)
            groups.append({'start_q_rad': np.asarray(start_q).tolist(),
                'position': np.asarray(position).tolist(),
                'quaternion_xyzw': np.asarray(orientation).tolist(),
                'solutions_q_rad': [vector(solution.q, 7, 'solution').tolist() for solution in solutions],
                'strict_solution_call_indices': indices})
            return solutions

        self.record({'event': 'bounded_measurement_source_proved',
            'projection_proof': proof, 'measurement_to_seed_command_projection': projection_record})
        with _temporary_methods(ik, {'solve': solve, 'cartesian_path': path}):
            original_artifact = original(*args, **kwargs)
        # Persist the original numerical artifact even if rebuilding is refused.
        self.record({'event': 'original_unmodified_motion_compiled_not_dispatched',
            'artifact': original_artifact, 'projection_proof': proof})
        validate_motion(original_artifact, self.executor.robot.state(), id(self.executor))
        if original_artifact['source_state'] != state or not groups:
            _reject('entrance_changed', 'Original compilation did not retain the actual entrance')
        if not np.array_equal(groups[0]['start_q_rad'], actual):
            _reject('path_source_changed', 'Original Cartesian path did not start at actual q')
        current, rebuilt = projected.copy(), []
        for group in groups:
            solutions = np.asarray(group['solutions_q_rad'])
            if any(_outside(ik, q) for q in solutions):
                _reject('illegal_solution', 'An original path solution exceeds physical limits')
            rebuilt.append(joint_trajectory(current, solutions))
            current = solutions[-1].copy()
        commands = np.concatenate(rebuilt)
        checks = _command_checks(actual, commands, limits)
        if source_state(self.executor.robot.state()) != state:
            _reject('entrance_changed', 'Source changed while rebuilding commands')
        fresh = self.proof()
        if _proof_identity(fresh) != _proof_identity(proof):
            _reject('projection_changed', 'Actual entrance/projection/static model changed during compilation')
        required = len(commands) + original_artifact['settle_steps']
        robot = self.executor.robot
        if required > robot.max_steps - robot.steps:
            _reject('insufficient_budget', 'Complete rebuilt trajectory and settling exceed physical budget')
        replacement = {key: deepcopy(value) for key, value in original_artifact.items() if key != 'artifact_id'}
        replacement['trajectory'] = commands.tolist()
        replacement['planned']['trajectory_steps'] = len(commands)
        replacement['bounded_measurement'] = {'projection_proof': proof,
            'measurement_to_seed_command_projection': projection_record,
            'original_undispatched_artifact': original_artifact, 'original_solution_groups': groups,
            'solve_calls': calls, 'command_checks': checks, 'adapter_wall_s': perf_counter() - begin,
            'scope': 'Same actual FK source, full semantic target and strict solutions; legal command entrance only; no collision/task certification'}
        replacement = seal_motion(replacement)
        validate_motion(replacement, self.executor.robot.state(), id(self.executor))
        self.record({'event': 'bounded_measurement_motion_compiled', 'artifact': replacement})
        return replacement

    def execute(self, original, prepared, *args, **kwargs):
        if 'bounded_measurement' not in prepared:
            return original(prepared, *args, **kwargs)
        self.check_owner()
        # Preserve native security failures as their original hard ValueError;
        # do not relabel changed source/artifact as recoverable numerical IK.
        validate_motion(prepared, self.executor.robot.state(), id(self.executor))
        try:
            old = prepared['bounded_measurement']['projection_proof']
            fresh = self.proof()
            if _proof_identity(old) != _proof_identity(fresh):
                _reject('projection_changed', 'Actual entrance/projection/static model differs before dispatch')
            _command_checks(np.asarray(prepared['source_state']['q']), prepared['trajectory'],
                            np.asarray(fresh['robot_binding']['limits_rad']))
            robot = self.executor.robot
            if len(prepared['trajectory']) + prepared['settle_steps'] > robot.max_steps - robot.steps:
                _reject('insufficient_budget', 'Prepared motion exceeds remaining physical budget')
        except Exception as error:
            refusal = error if isinstance(error, BoundedMeasurementError) else BoundedMeasurementError(
                'dispatch_preflight_rejected', f'{type(error).__name__}: {error}')
            self.record(refusal.feedback)
            raise refusal from error
        validate_motion(prepared, self.executor.robot.state(), id(self.executor))
        # Do not reinterpret an exception after entering the backend as zero
        # actions. Only the above motion-free preflight produces that feedback.
        return original(prepared, *args, **kwargs)

    def wait(self, original, *args, **kwargs):
        state = source_state(self.executor.robot.state())
        try:
            outside = _outside(self.executor.ik, state['q'])
        except BoundedMeasurementError as error:
            self.wait_refusal(error, state)
        if not outside:
            return original(*args, **kwargs)
        try:
            return self._wait(*args, **kwargs)
        except BoundedMeasurementError as error:
            self.wait_refusal(error, state)

    def wait_refusal(self, error, requested_state):
        self.preflight_refusal(error, requested_state, 'wait')

    def preflight_refusal(self, error, requested_state, primitive):
        # run_step's dispatch boundary consumes BindingUnavailable and returns
        # it to the same agent. This conversion is for proven zero-action
        # preflight failures only; backend uncertainty does not use this path.
        from sketchik.task_execution import BindingUnavailable
        actual = source_state(self.executor.robot.state())
        if actual['step'] != requested_state['step']:
            self.record({'event': f'bounded_{primitive}_source_advanced_failure',
                'actions': None, 'requested_source_state': requested_state,
                'actual_source_state': actual, 'error': str(error),
                'automatic_retry': False})
            raise RuntimeError('Bounded preflight failed after physical step identity advanced; action count is not zero') from error
        failure = {'failure_stage': 'bounded_measurement', 'executed': False,
            'actions': 0, 'code': error.feedback['code'], 'error': str(error),
            'requested_source_state': requested_state,
            'actual_source_state': actual,
            'collision_checked': False}
        self.record({'event': f'bounded_{primitive}_preflight_rejected', **failure})
        blocked = BindingUnavailable(str(error))
        blocked.failure = failure
        raise blocked from error

    def _wait(self, *args, **kwargs):
        self.check_owner()
        if len(args) > 1 or set(kwargs) - {'steps'} or (args and 'steps' in kwargs):
            _reject('invalid_wait_arguments', 'Expected the original wait(steps=10) signature')
        steps = args[0] if args else kwargs.get('steps', 10)
        hold = HoldCommands(self.executor)
        result = hold.compile(steps)
        self.record(result)
        if not result['accepted']:
            _reject(result['code'], result['reason'])
        outcome = hold.execute(result['artifact'])
        self.record(outcome)
        if not outcome['accepted']:
            # Backend uncertainty is already explicit in the HoldCommands
            # receipt and must not be relabelled as a zero-action preflight.
            if outcome.get('actions') != 0:
                raise RuntimeError(f'Bounded hold backend failure: {outcome}')
            _reject(outcome['code'], outcome['reason'])
        state = self.executor.robot.state()
        return {**state, 'episode_ended': True} if getattr(self.executor.robot, 'done', False) else state

    def set_gripper(self, original, *args, **kwargs):
        state = source_state(self.executor.robot.state())
        try:
            outside = _outside(self.executor.ik, state['q'])
        except BoundedMeasurementError as error:
            self.preflight_refusal(error, state, 'set_gripper')
        if not outside:
            return original(*args, **kwargs)
        try:
            return self._set_gripper(original, state, *args, **kwargs)
        except BoundedMeasurementError as error:
            # _set_gripper converts every after-dispatch guard failure to a
            # hard RuntimeError. Only proven zero-action preflight reaches here.
            self.preflight_refusal(error, state, 'set_gripper')

    def _set_gripper(self, original, state, *args, **kwargs):
        from inspect import signature
        dispatch = {'entered_backend': False, 'confirmed_calls': 0, 'active': False}
        robot = self.executor.robot
        try:
            self.check_owner()
            if self.active_gripper_hold:
                _reject('nested_gripper_hold', 'A native bounded gripper call is already active')
            try:
                bound = signature(original).bind(*args, **kwargs)
                bound.apply_defaults()
                command, steps = bound.arguments['command'], bound.arguments['steps']
            except (TypeError, KeyError) as error:
                _reject('invalid_gripper_arguments', str(error))
            if command not in ('open', 'close') or type(steps) is not int or not 1 <= steps <= 200:
                _reject('invalid_gripper_arguments', 'Expected native open/close and integer steps in 1..200')
            # These are the existing native set_gripper dwell/settling bounds,
            # not a replacement loop or a new physical policy. Native code
            # still decides every call, finger settling and emitted outcome.
            settle = bool(self.executor.settle_gripper)
            minimum = max(12, steps) if settle else steps
            remaining = robot.max_steps - robot.steps
            if minimum > remaining:
                _reject('insufficient_budget', 'Native gripper minimum exceeds remaining physical budget')
            maximum = min(remaining, max(minimum, 60)) if settle else steps
            hold = HoldCommands(self.executor)
            compiled = hold.compile(maximum)
            self.record({'event': 'bounded_gripper_hold_proof', 'native_command': command,
                         'requested_steps': steps, 'native_settle_gripper': settle, **compiled})
            if not compiled['accepted']:
                _reject(compiled['code'], compiled['reason'])
            proof = compiled['artifact']
            if proof['source_state'] != state:
                _reject('entrance_changed', 'Actual source changed before native gripper hold proof')
            frozen_q = np.asarray(state['q'], float)
            projected_q = np.asarray(proof['joint_target_rad'], float)
            native_gripper_command = -1 if command == 'open' else 1
            guard = seal_motion({'version': 1, 'kind': 'bounded_native_gripper_hold',
                'executor_identity': id(self.executor), 'scope_identity': id(self),
                'source_state': state, 'projection_proof': proof,
                'original_fixed_measured_q_rad': frozen_q.tolist(),
                'sealed_legal_command_q_rad': projected_q.tolist(),
                'native_command': command, 'native_gripper_command': native_gripper_command,
                'requested_steps': steps, 'native_settle_gripper': settle,
                'native_minimum_calls': minimum, 'native_maximum_calls': maximum,
                'source_max_steps': robot.max_steps,
                'scope': 'Only the original native method fixed source-q hold is replaced. Real state, target, native gripper loop/settling/feedback and existing proof tolerances are unchanged; no holding certification.'})
            self.record({'event': 'bounded_gripper_hold_compiled', 'artifact': guard})
            expected_state = deepcopy(state)
            original_step = robot.step
            consumed_here = False

            def checked_step(this, joints, gripper=None):
                nonlocal expected_state, consumed_here
                self.check_owner()
                if not dispatch['active'] or not self.active_gripper_hold:
                    _reject('expired_gripper_hold', 'The native gripper hold scope is no longer active')
                if dispatch['confirmed_calls'] >= maximum:
                    _reject('gripper_hold_budget_exhausted', 'Native method exceeded its sealed call bound')
                supplied = vector(joints, 7, 'native fixed measured-q hold')
                if not np.array_equal(supplied, frozen_q) or gripper != native_gripper_command:
                    _reject('unproved_gripper_step', 'Only this native fixed raw-q vector and exact gripper command may use the sealed projection')
                self.record({'event': 'bounded_gripper_step_dispatch_attempt',
                    'artifact_id': guard['artifact_id'], 'source_state': source_state(robot.state()),
                    'native_fixed_measured_q_rad': supplied.tolist(),
                    'sealed_joint_target_rad': projected_q.tolist(),
                    'gripper_command': gripper, 'confirmed_prior_calls': dispatch['confirmed_calls']})
                # Final guards run AFTER synchronous evidence emission, on the
                # owner thread, immediately before the original strict backend.
                if record_digest({k:v for k,v in guard.items() if k != 'artifact_id'}) != guard['artifact_id']:
                    _reject('changed_gripper_artifact', 'Sealed native gripper hold changed')
                current = _snapshot(self.executor)
                if current != expected_state:
                    _reject('entrance_changed', 'Actual state changed outside the native gripper dispatch')
                binding, _ = _binding(self.executor)
                binding.pop('robot_only_qpos', None)
                expected_binding = deepcopy(proof['robot_binding'])
                expected_binding.pop('robot_only_qpos', None)
                if binding != expected_binding:
                    _reject('model_changed', 'Robot mapping/model/limits changed before native gripper dispatch')
                if robot.max_steps != guard['source_max_steps'] or maximum-dispatch['confirmed_calls'] > robot.max_steps-robot.steps:
                    _reject('insufficient_budget', 'Native gripper physical budget changed before dispatch')
                if bool(self.executor.settle_gripper) != settle:
                    _reject('gripper_policy_changed', 'Native settling policy changed during its bounded call')
                if not consumed_here:
                    validate_motion(guard, robot.state(), id(self.executor))
                    if guard['artifact_id'] in self.consumed_gripper_holds:
                        _reject('already_consumed', 'A sealed native gripper hold is single-use')
                    self.consumed_gripper_holds.add(guard['artifact_id'])
                    consumed_here = True
                dispatch['entered_backend'] = True
                result = original_step(projected_q.copy(), gripper)
                dispatch['confirmed_calls'] += 1
                expected_state = source_state(robot.state())
                if expected_state['step'] != state['step'] + dispatch['confirmed_calls']:
                    raise RuntimeError('Native gripper backend physical step correspondence changed after dispatch')
                self.record({'event': 'bounded_gripper_step_confirmed',
                    'artifact_id': guard['artifact_id'], 'state': expected_state,
                    'joint_target_rad': projected_q.tolist(), 'gripper_command': gripper,
                    'confirmed_calls': dispatch['confirmed_calls']})
                return result

            self.active_gripper_hold = True
            dispatch['active'] = True
            try:
                # Preserve native command/steps/settling, event emission and
                # caller epoch/contact processing. No business loop is copied.
                with _temporary_methods(robot, {'step': checked_step}):
                    result = original(*args, **kwargs)
            finally:
                dispatch['active'] = False
                self.active_gripper_hold = False
            self.record({'event': 'bounded_native_gripper_finished',
                'artifact_id': guard['artifact_id'], 'actions': dispatch['confirmed_calls'],
                'source_state': state, 'state': source_state(robot.state()),
                'native_return_unchanged': True, 'holding_certified': False})
            return result
        except Exception as error:
            if dispatch['entered_backend'] or robot.steps != state['step']:
                self.record({'event': 'bounded_gripper_dispatch_failed',
                    'actions': None, 'actions_confirmed': dispatch['confirmed_calls'],
                    'observed_physical_step_delta': robot.steps-state['step'],
                    'backend_entered_by_this_hook': dispatch['entered_backend'],
                    'error_type': type(error).__name__, 'error': str(error),
                    'automatic_retry': False,
                    'scope': 'Backend was entered; failing dispatch may have taken effect. Never a zero-action preflight refusal.'})
                from sketchik.task_execution import BindingUnavailable
                if isinstance(error, (BoundedMeasurementError, BindingUnavailable)):
                    raise RuntimeError('Bounded native gripper guard failed after backend entry or physical step identity advance') from error
                raise
            refusal = error if isinstance(error, BoundedMeasurementError) else BoundedMeasurementError(
                getattr(error, 'code', 'native_gripper_preflight_rejected'), f'{type(error).__name__}: {error}')
            raise refusal from error


@contextmanager
def _temporary_methods(instance, functions):
    saved = {name: (name in vars(instance), vars(instance).get(name)) for name in functions}
    try:
        for name, function in functions.items():
            setattr(instance, name, MethodType(function, instance))
        yield
    finally:
        for name, (existed, value) in saved.items():
            if existed:
                setattr(instance, name, value)
            else:
                delattr(instance, name)


@contextmanager
def bounded_measurement(executor, *, emit=None):
    """Temporarily adapt only this executor. Normal operations delegate exactly.

    Records are available on the yielded scope and optionally forwarded to emit
    for durable evidence. No command/steps changes, state substitution or task policy.
    """
    scope = _Scope(executor, emit)
    originals = {name: getattr(executor, name) for name in
                 ['prepare_motion', 'execute_prepared_motion', 'wait', 'set_gripper']}

    def prepare(this, *args, **kwargs):
        return scope.prepare(originals['prepare_motion'], *args, **kwargs)

    def execute(this, *args, **kwargs):
        return scope.execute(originals['execute_prepared_motion'], *args, **kwargs)

    def wait(this, *args, **kwargs):
        return scope.wait(originals['wait'], *args, **kwargs)

    def set_gripper(this, *args, **kwargs):
        return scope.set_gripper(originals['set_gripper'], *args, **kwargs)

    with _temporary_methods(executor, {'prepare_motion': prepare,
            'execute_prepared_motion': execute, 'wait': wait, 'set_gripper': set_gripper}):
        yield scope
