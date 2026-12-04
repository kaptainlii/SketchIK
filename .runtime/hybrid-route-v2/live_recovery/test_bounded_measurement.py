"""CPU-only bounded source/seed/command contracts; no physics or model requests."""
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import bounded_measurement as adapter
from bounded_measurement import BoundedMeasurementError, bounded_measurement
from sketchik.kinematics import IKError, Solution, joint_trajectory
from sketchik.motion_record import source_state, validate_motion
from sketchik.primitives import MotionExecutor
from test_hold_command import MEASURED_Q, executor as robot_fixture


def motion(q=None):
    fixture = robot_fixture(MEASURED_Q if q is None else q)
    result = MotionExecutor.__new__(MotionExecutor)
    result.robot, result.ik = fixture.robot, fixture.ik
    result.emit, result.settle_gripper = lambda event: None, False
    return result


def goal_for(instance, q):
    p, r = instance.ik.fk(q)
    return {'position': p.tolist(), 'quaternion_xyzw': Rotation.from_matrix(r).as_quat().tolist()}


def deterministic(instance, goals=None):
    """Original native prepare, controlled exact full-pose solutions/path calls.

    This fixture makes the original illegal first command observable without
    depending on an optimizer's arbitrary redundant-joint solution choice.
    """
    actual = np.asarray(instance.robot.state()['q'])
    projected = actual.copy()
    projected[4] = instance.ik.upper[4]
    if goals is None:
        q = projected.copy()
        q[0] += .2
        goals = [q]
    waypoints = [goal_for(instance, q) for q in goals]
    source_fk, seeds = [], []

    def solve(this, position, orientation, seed):
        seeds.append(np.asarray(seed).copy())
        if adapter._outside(this, seed):
            raise IKError('Measured seed is outside joint limits')
        for q, pose in zip(goals, waypoints):
            if np.array_equal(position, pose['position']) and np.array_equal(orientation, pose['quaternion_xyzw']):
                return Solution(np.asarray(q).copy(), 0., 0., .001, 1)
        raise AssertionError('An original requested full target was changed')

    def path(this, start, position, orientation):
        p, r = this.fk(start)
        source_fk.append((np.asarray(start).copy(), p.copy(), r.copy()))
        return [this.solve(position, orientation, start)]

    instance.ik.solve = MethodType(solve, instance.ik)
    instance.ik.cartesian_path = MethodType(path, instance.ik)
    return waypoints, source_fk, seeds


def test_recorded_actual_q_compiles_legal_first_command_without_relabelling_source_or_fk():
    instance = motion()
    source = source_state(instance.robot.state())
    waypoints, starts, seeds = deterministic(instance)
    with bounded_measurement(instance) as scope:
        prepared = instance.prepare_motion(waypoints, settle_steps=0)
        validate_motion(prepared, instance.robot.state(), id(instance))
        assert source_state(instance.robot.state()) == source
        assert not instance.robot.sent
        proof = prepared['bounded_measurement']
        original = proof['original_undispatched_artifact']
        assert original['source_state'] == prepared['source_state'] == source
        assert starts[0][0].tolist() == source['q']
        np.testing.assert_allclose(starts[0][1], source['position'], atol=1e-12)
        assert (Rotation.from_matrix(starts[0][2]) * Rotation.from_quat(source['quaternion_xyzw']).inv()).magnitude() < 1e-12
        assert seeds[0][4] == instance.ik.upper[4]
        assert proof['solve_calls'][0]['original_seed_rad'] == source['q']
        assert original['trajectory'][0][4] > instance.ik.limits[4, 1]
        commands = np.asarray(prepared['trajectory'])
        assert np.all(commands >= instance.ik.limits[:, 0])
        assert np.all(commands <= instance.ik.limits[:, 1])
        assert prepared['planned']['target_position'] == original['planned']['target_position']
        assert prepared['planned']['target_quaternion_xyzw'] == original['planned']['target_quaternion_xyzw']
        assert prepared['planned']['waypoints'] == waypoints
        projection = proof['measurement_to_seed_command_projection']
        assert projection['raw_upper_hard_limit_violation_rad'][4] == pytest.approx(4.0366735288e-6)
        assert projection['raw_lower_hard_limit_violation_rad'] == [0.] * 7
        assert 'excludes handoff' in proof['command_checks']['scope']
        assert len(scope.records) == 3
        # Numerical FK cache changes must not stale the separate physical proof.
        instance.ik.fk(np.zeros(7))
        result = instance.execute_prepared_motion(prepared)
        assert result['actions'] == len(commands)
        np.testing.assert_array_equal(instance.robot.sent, commands)


def test_native_cartesian_path_still_uses_actual_fk_and_native_strict_solve():
    instance = motion()
    actual = np.asarray(instance.robot.state()['q'])
    target_q = actual.copy()
    target_q[4], target_q[0] = instance.ik.upper[4], target_q[0] + .02
    waypoint = goal_for(instance, target_q)
    real_fk, starts = instance.ik.fk, []

    def fk(q):
        starts.append(np.asarray(q).copy())
        return real_fk(q)

    instance.ik.fk = fk
    with bounded_measurement(instance):
        prepared = instance.prepare_motion([waypoint], settle_steps=0)
    assert np.array_equal(starts[0], actual)
    assert prepared['source_state']['q'] == actual.tolist()
    for call in prepared['bounded_measurement']['solve_calls']:
        assert call['position_error_m'] < .0005
        assert call['rotation_error_rad'] < np.deg2rad(.5)
        assert not adapter._outside(instance.ik, call['solution_q_rad'])


def test_all_original_waypoint_solution_groups_and_exact_quintic_nodes_preserved():
    instance = motion()
    q1 = MEASURED_Q.copy()
    q1[4], q1[0] = instance.ik.upper[4], q1[0] + .2
    q2 = q1.copy()
    q2[1] += .03
    waypoints, _, _ = deterministic(instance, [q1, q2])
    with bounded_measurement(instance):
        prepared = instance.prepare_motion(waypoints, settle_steps=2)
    record = prepared['bounded_measurement']
    groups = record['original_solution_groups']
    assert len(groups) == 2
    assert groups[0]['solutions_q_rad'] == [q1.tolist()]
    assert groups[1]['solutions_q_rad'] == [q2.tolist()]
    start = record['projection_proof']['joint_target_rad']
    expected = np.concatenate([joint_trajectory(start, [q1]), joint_trajectory(q1, [q2])])
    np.testing.assert_array_equal(prepared['trajectory'], expected)
    old = record['original_undispatched_artifact']
    assert prepared['settle_steps'] == old['settle_steps'] == 2
    assert prepared['position_tolerance_m'] == old['position_tolerance_m']
    assert prepared['planned']['joint_target_final'] == old['planned']['joint_target_final'] == q2.tolist()


def test_inside_limits_all_original_methods_delegate_exactly_without_proof(monkeypatch):
    q = MEASURED_Q.copy()
    q[4] = 2.8973  # even outside the numerical inset, a valid physical measurement
    instance = motion(q)
    calls, sentinel = [], object()
    for name in ('prepare_motion', 'execute_prepared_motion', 'wait'):
        def original(*args, method=name, **kwargs):
            calls.append((method, args, kwargs))
            return sentinel
        setattr(instance, name, original)
    monkeypatch.setattr(adapter.HoldCommands, 'compile', lambda *a, **k: pytest.fail('In-range call must not build proof'))
    with bounded_measurement(instance) as scope:
        assert instance.prepare_motion(['original'], settle_steps=7) is sentinel
        assert instance.execute_prepared_motion({'ordinary': True}, stop_condition='original') is sentinel
        assert instance.wait(3) is sentinel
        assert not scope.records
    assert calls == [('prepare_motion', (['original'],), {'settle_steps': 7}),
                     ('execute_prepared_motion', ({'ordinary': True},), {'stop_condition': 'original'}),
                     ('wait', (3,), {})]


@pytest.mark.parametrize('failure', ['large_projection', 'fk', 'mapping', 'budget', 'source_drift'])
def test_invalid_or_changed_source_is_structured_zero_action_refusal(failure):
    instance = motion()
    waypoints, _, _ = deterministic(instance)
    if failure == 'large_projection':
        q = MEASURED_Q.copy()
        q[4] = 2.93
        instance.robot.set_q(q)
    elif failure == 'fk':
        instance.robot.pose_offset[0] = .001
    elif failure == 'mapping':
        instance.ik.model.jnt_axis[0] = [1., 0., 0.]
    elif failure == 'budget':
        instance.robot.max_steps = instance.robot.steps + 1
    else:
        original = instance.ik.solve
        def drift(*args, **kwargs):
            solution = original(*args, **kwargs)
            instance.robot.gripper_command = 1.
            return solution
        instance.ik.solve = drift
    with bounded_measurement(instance) as scope:
        with pytest.raises(BoundedMeasurementError) as failed:
            instance.prepare_motion(waypoints, settle_steps=0)
        assert failed.value.feedback['actions'] == 0
        assert scope.records[-1]['actions'] == 0
    assert not instance.robot.sent


@pytest.mark.parametrize('kind', ['velocity', 'acceleration'])
def test_rebuilt_trajectory_internal_measured_rest_bounds_reject(kind, monkeypatch):
    instance = motion()
    waypoints, _, _ = deterministic(instance)
    def bad(start, targets):
        first = np.asarray(start).copy()
        first[0] += .04 if kind == 'velocity' else .01
        return np.vstack([first, joint_trajectory(first, targets)])
    monkeypatch.setattr(adapter, 'joint_trajectory', bad)
    with bounded_measurement(instance) as scope:
        with pytest.raises(BoundedMeasurementError) as failed:
            instance.prepare_motion(waypoints, settle_steps=0)
        assert failed.value.feedback['code'] == 'command_' + kind + '_exceeded'
        assert any(row['event'] == 'original_unmodified_motion_compiled_not_dispatched' for row in scope.records)
    assert not instance.robot.sent


def test_rebuilt_budget_rechecked_even_if_original_native_artifact_fit(monkeypatch):
    instance = motion()
    waypoints, _, _ = deterministic(instance)
    original = adapter.joint_trajectory
    def expanded(start, targets):
        output = original(start, targets)
        return np.vstack([output, np.tile(output[-1], (500, 1))])
    monkeypatch.setattr(adapter, 'joint_trajectory', expanded)
    with bounded_measurement(instance):
        with pytest.raises(BoundedMeasurementError) as failure:
            instance.prepare_motion(waypoints, settle_steps=0)
    assert failure.value.feedback['code'] == 'insufficient_budget'
    assert not instance.robot.sent


@pytest.mark.parametrize('change', ['source', 'model', 'budget', 'artifact'])
def test_dispatch_rechecks_source_static_model_budget_and_seal(change):
    instance = motion()
    waypoints, _, _ = deterministic(instance)
    with bounded_measurement(instance):
        prepared = instance.prepare_motion(waypoints, settle_steps=0)
        if change == 'source':
            instance.robot.gripper_command = 1.
        elif change == 'model':
            instance.ik.model.jnt_axis[0] = [1., 0., 0.]
        elif change == 'budget':
            instance.robot.max_steps = instance.robot.steps + 1
        else:
            prepared['trajectory'][0][0] += .001
        expected_error = ValueError if change in ('source', 'artifact') else BoundedMeasurementError
        with pytest.raises(expected_error) as error:
            instance.execute_prepared_motion(prepared)
        if change in ('source', 'artifact'):
            assert not isinstance(error.value, IKError)
        else:
            assert error.value.feedback['actions'] == 0
    assert not instance.robot.sent


def test_methods_restore_on_success_failure_and_original_instance_overrides():
    instance = motion()
    waypoints, _, _ = deterministic(instance)
    names = ['prepare_motion', 'execute_prepared_motion', 'wait']
    before = {name: getattr(instance, name) for name in names}
    ik_before = {name: getattr(instance.ik, name) for name in ['solve', 'cartesian_path']}
    with pytest.raises(RuntimeError, match='exit scope'):
        with bounded_measurement(instance):
            instance.prepare_motion(waypoints, settle_steps=0)
            for name in ik_before:
                assert getattr(instance.ik, name) == ik_before[name]
            raise RuntimeError('exit scope')
    for name in names:
        assert getattr(instance, name) == before[name]
        assert name not in vars(instance)
    for name in ik_before:
        assert getattr(instance.ik, name) == ik_before[name]


def test_solver_methods_restore_when_native_compilation_raises():
    instance = motion()
    waypoints, _, _ = deterministic(instance)
    original_path = instance.ik.cartesian_path
    def fail(*args, **kwargs):
        raise IKError('Original solver refused this target')
    instance.ik.solve = fail
    with bounded_measurement(instance):
        with pytest.raises(BoundedMeasurementError):
            instance.prepare_motion(waypoints, settle_steps=0)
        assert instance.ik.solve is fail
        assert instance.ik.cartesian_path == original_path


def test_wait_uses_existing_fixed_hold_without_adding_motion_acceleration_policy():
    instance = motion()
    with bounded_measurement(instance) as scope:
        result = instance.wait(30)
    assert instance.robot.steps == 2612
    assert result['step'] == 2612
    artifact = scope.records[0]['artifact']
    assert artifact['steps'] == 30
    assert all(np.array_equal(q, artifact['joint_target_rad']) for q in instance.robot.sent)
    assert len(instance.robot.sent) == 30
    assert 'command_checks' not in artifact
    assert instance.robot.gripper_command == -1.


def test_actual_to_first_command_is_included_in_internal_measured_rest_check():
    q = MEASURED_Q.copy()
    q[4] = 2.9073
    instance = motion(q)
    waypoints, _, _ = deterministic(instance)
    with bounded_measurement(instance) as scope:
        with pytest.raises(BoundedMeasurementError) as failure:
            instance.prepare_motion(waypoints, settle_steps=0)
        assert failure.value.feedback['code'] == 'command_acceleration_exceeded'
        proof = next(row['projection_proof'] for row in scope.records if 'projection_proof' in row)
        assert proof['max_joint_correction_rad'] < .02
        assert proof['position_correction_m'] < .005
        assert proof['rotation_correction_rad'] < np.deg2rad(3.)
    assert not instance.robot.sent


@pytest.mark.parametrize('kind', ['illegal_solution', 'strict_residual_failed', 'unverified_solution', 'unproved_seed'])
def test_unknown_or_invalid_numeric_results_are_not_executable(kind):
    instance = motion()
    waypoints, _, _ = deterministic(instance)
    if kind in ('illegal_solution', 'strict_residual_failed'):
        q = MEASURED_Q.copy() if kind == 'illegal_solution' else np.zeros(7)
        instance.ik.solve = lambda *args: Solution(q.copy(), 0., 0., .001, 1)
    elif kind == 'unverified_solution':
        q = MEASURED_Q.copy()
        q[4] = instance.ik.upper[4]
        instance.ik.cartesian_path = lambda *args: [Solution(q.copy(), 0., 0., .001, 1)]
    else:
        def bad_path(start, position, orientation):
            different_seed = np.asarray(start).copy()
            different_seed[0] += .001
            return [instance.ik.solve(position, orientation, different_seed)]
        instance.ik.cartesian_path = bad_path
    with bounded_measurement(instance):
        with pytest.raises(BoundedMeasurementError) as failure:
            instance.prepare_motion(waypoints, settle_steps=0)
    assert failure.value.feedback['code'] == kind
    assert failure.value.feedback['actions'] == 0
    assert not instance.robot.sent


def test_wait_zero_action_refusal_flows_through_real_run_step_back_to_same_agent(tmp_path):
    from sketchik.step_recovery import run_step
    from sketchik.task_execution import BindingUnavailable

    instance = motion()
    instance.robot.max_steps = instance.robot.steps + 1
    source = source_state(instance.robot.state())
    events = []
    hub = SimpleNamespace(robot=instance.robot, executor=instance, emit=events.append)
    grounder = SimpleNamespace(compile_step=lambda *args: {'parameters': {'steps': 30}})
    stage = {'source_step': instance.robot.steps,
        'plan': {'steps': [{'primitive': 'wait', 'target_id': 'fixture'}]}}
    description = {'source_step': instance.robot.steps}
    with bounded_measurement(instance):
        with pytest.raises(BindingUnavailable) as stopped:
            run_step(hub, grounder, stage, 0, description, [], tmp_path / 'wait-step')
    failure = stopped.value.failure
    assert failure['failure_stage'] == 'bounded_measurement'
    assert failure['code'] == 'insufficient_budget'
    assert failure['executed'] is False and failure['actions'] == 0
    assert failure['actual_source_state'] == failure['requested_source_state'] == source
    assert stopped.value.recovery[-1]['decision'] == 'return_to_A'
    assert events[-1]['event'] == 'step_recovery'
    assert events[-1]['decision'] == 'return_to_A'
    assert not instance.robot.sent and instance.robot.steps == source['step']


def test_wait_unknown_backend_error_does_not_become_zero_action_binding_failure():
    from sketchik.task_execution import BindingUnavailable

    instance = motion()
    def entered_backend(q):
        instance.robot.sent.append(np.asarray(q).copy())
        raise RuntimeError('Entered backend; dispatch is uncertain')
    instance.robot.step = entered_backend
    with bounded_measurement(instance) as scope:
        with pytest.raises(RuntimeError, match='Bounded hold backend failure') as failed:
            instance.wait(30)
    assert not isinstance(failed.value, BindingUnavailable)
    assert len(instance.robot.sent) == 1
    assert scope.records[-1]['event'] == 'hold_dispatch_failed'
    assert scope.records[-1]['actions'] is None
