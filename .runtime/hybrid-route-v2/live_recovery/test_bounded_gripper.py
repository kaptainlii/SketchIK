"""Native-loop gripper hold adaptation; CPU FK contracts, never physics/models."""
from copy import deepcopy
from threading import Thread

import mujoco
import numpy as np
import pytest

import bounded_measurement as adapter
from bounded_measurement import bounded_measurement, BoundedMeasurementError
from sketchik.motion_record import source_state
from sketchik.primitives import MotionExecutor
from sketchik.task_execution import BindingUnavailable
from test_bounded_measurement import motion
from test_hold_command import MEASURED_Q, arrays


def fixture(q=None, settle=False):
    q = MEASURED_Q.copy() if q is None else np.asarray(q).copy()
    instance = motion(q)
    instance.settle_gripper = settle
    instance.robot.gripper_command = 1.
    sent_gripper, native_events = [], []
    old_step = instance.robot.step
    def step(joints, gripper=None):
        # Fake backend only records commands and refreshes CPU position FK.
        ranges = instance.ik.limits
        if np.any(np.asarray(joints) < ranges[:, 0]) or np.any(np.asarray(joints) > ranges[:, 1]):
            raise ValueError('Joint limit violation; no action sent')
        old_step(joints)
        if gripper is not None: instance.robot.gripper_command = float(gripper)
        sent_gripper.append(gripper)
        return instance.robot.state()
    instance.robot.step = step
    instance.emit = native_events.append
    return instance, sent_gripper, native_events


def test_2319_micro_limit_wait40_and_native_close15_are_proven_fixed_holds():
    q = MEASURED_Q.copy(); q[4] = 2.8973070168
    for primitive, steps in [('wait', 40), ('set_gripper', 15)]:
        instance, gripper, events = fixture(q)
        source = source_state(instance.robot.state()); old_cache = arrays(instance.ik.data)
        with pytest.raises(ValueError, match='Joint limit violation'):
            instance.wait(steps) if primitive == 'wait' else instance.set_gripper('close', steps)
        assert not instance.robot.sent and source_state(instance.robot.state()) == source
        with bounded_measurement(instance) as scope:
            result = instance.wait(steps) if primitive == 'wait' else instance.set_gripper('close', steps)
        assert result['step'] == source['step'] + steps and len(instance.robot.sent) == steps
        assert all(q[4] == instance.ik.upper[4] for q in instance.robot.sent)
        assert source['q'][4] == 2.8973070168
        assert instance.robot.gripper_command == 1.  # continuing +1, not holding proof
        assert all(np.array_equal(getattr(instance.ik.data, key), value, equal_nan=True) for key, value in old_cache.items())
        if primitive == 'set_gripper':
            assert gripper == [1] * 15
            assert events[-1]['event'] == 'gripper_finished' and events[-1]['actions'] == 15
            assert events[-1]['requested_steps'] == 15 and events[-1]['finger_state_settled'] is None
            guard = next(r['artifact'] for r in scope.records if r['event'] == 'bounded_gripper_hold_compiled')
            assert guard['projection_proof']['source_state'] == source
            assert guard['projection_proof']['signed_correction_rad'][4] == pytest.approx(instance.ik.upper[4]-source['q'][4])
            assert len(scope.consumed_gripper_holds) == 1


def test_normal_full_hard_limit_gripper_delegates_exactly_without_proof(monkeypatch):
    q = MEASURED_Q.copy(); q[4] = 2.8973
    instance, _, _ = fixture(q)
    calls, sentinel = [], object()
    def original(*args, **kwargs): calls.append((args, kwargs)); return sentinel
    instance.set_gripper = original
    monkeypatch.setattr(adapter.HoldCommands, 'compile', lambda *a, **k: pytest.fail('No proof on legal q'))
    with bounded_measurement(instance) as scope:
        assert instance.set_gripper('open', steps=19) is sentinel
        assert scope.records == []
    assert instance.set_gripper is original and calls == [(('open',), {'steps': 19})]


@pytest.mark.parametrize('command', ['open', 'close'])
def test_native_settling_loop_and_native_event_are_preserved(command):
    instance, gripper, events = fixture(settle=True)
    before_step = instance.robot.step
    with bounded_measurement(instance) as scope:
        result = instance.set_gripper(command, 1)
    assert instance.robot.step is before_step
    assert len(instance.robot.sent) == 12  # native minimum, stable fake fingers
    assert gripper == ([-1] if command == 'open' else [1]) * 12
    assert result['gripper_command'] == (-1 if command == 'open' else 1)
    assert events[-1]['actions'] == 12 and events[-1]['requested_steps'] == 1
    assert events[-1]['finger_state_settled'] is True
    guard = next(row['artifact'] for row in scope.records if row['event'] == 'bounded_gripper_hold_compiled')
    assert guard['native_maximum_calls'] == 60 and guard['native_minimum_calls'] == 12


@pytest.mark.parametrize('args,kwargs', [((), {}), (('wrong',), {}), (('close', 0), {}),
    (('close', 201), {}), (('close', True), {}), (('close',), {'unknown': 3}),
    (('close', 15), {'steps': 15})])
def test_invalid_gripper_arguments_are_zero_action_same_A_feedback(args, kwargs):
    instance, _, _ = fixture(); before = instance.robot.step
    with bounded_measurement(instance) as scope:
        with pytest.raises(BindingUnavailable) as failed: instance.set_gripper(*args, **kwargs)
        assert failed.value.failure['actions'] == 0 and failed.value.failure['executed'] is False
    assert instance.robot.step is before and not instance.robot.sent
    assert scope.records[-1]['event'] == 'bounded_set_gripper_preflight_rejected'


@pytest.mark.parametrize('failure', ['large_projection', 'fk', 'model', 'budget'])
def test_gripper_uses_existing_model_FK_projection_and_budget_refusals(failure):
    instance, _, _ = fixture()
    if failure == 'large_projection':
        q = MEASURED_Q.copy(); q[4] = 2.93; instance.robot.set_q(q)
    elif failure == 'fk': instance.robot.pose_offset[0] = .001
    elif failure == 'model': instance.ik.model.jnt_axis[0] = [1., 0., 0.]
    else: instance.robot.max_steps = instance.robot.steps + 14
    before = instance.robot.step
    with bounded_measurement(instance):
        with pytest.raises(BindingUnavailable) as error: instance.set_gripper('close', 15)
    assert error.value.failure['actions'] == 0 and not instance.robot.sent
    assert instance.robot.step is before


@pytest.mark.parametrize('change', ['source', 'model', 'budget', 'hash'])
def test_final_pre_dispatch_guards_and_hook_restore(change, monkeypatch):
    instance, _, _ = fixture(); before = instance.robot.step
    def emit(row):
        if row['event'] == 'bounded_gripper_step_dispatch_attempt':
            if change == 'source': instance.robot.gripper_command = -1.
            elif change == 'model': instance.ik.model.jnt_axis[0] = [1., 0., 0.]
            elif change == 'budget': instance.robot.max_steps -= 1
    if change == 'hash':
        original = adapter.seal_motion
        def corrupt(value):
            sealed = original(value); sealed['native_maximum_calls'] += 1; return sealed
        monkeypatch.setattr(adapter, 'seal_motion', corrupt)
    with bounded_measurement(instance, emit=emit):
        with pytest.raises(BindingUnavailable) as error: instance.set_gripper('close', 15)
    assert error.value.failure['actions'] == 0 and not instance.robot.sent
    assert instance.robot.step is before


@pytest.mark.parametrize('mismatch', ['q', 'command'])
def test_hook_never_clips_an_arbitrary_call(mismatch):
    instance, _, _ = fixture(); raw = instance.robot.state()['q']; before = instance.robot.step
    def wrong(command, steps=15):
        q = np.asarray(raw).copy()
        if mismatch == 'q': q[0] += .001
        instance.robot.step(q, 1 if mismatch == 'q' else -1)
    instance.set_gripper = wrong
    with bounded_measurement(instance):
        with pytest.raises(BindingUnavailable) as error: instance.set_gripper('close', 15)
    assert error.value.failure['code'] == 'unproved_gripper_step'
    assert not instance.robot.sent and instance.robot.step is before


def test_native_backend_error_preserves_uncertainty_and_restores_instance_hook():
    instance, _, _ = fixture(); entered = []
    error = RuntimeError('Backend entered; call may have taken effect')
    def failing(q, gripper=None): entered.append((np.asarray(q).copy(), gripper)); raise error
    instance.robot.step = failing
    with bounded_measurement(instance) as scope:
        with pytest.raises(RuntimeError) as failed: instance.set_gripper('close', 15)
        assert failed.value is error and instance.robot.step is failing
    assert len(entered) == 1
    assert scope.records[-1]['event'] == 'bounded_gripper_dispatch_failed'
    assert scope.records[-1]['actions'] is None and scope.records[-1]['actions_confirmed'] == 0
    assert not any(r['event'] == 'bounded_set_gripper_preflight_rejected' for r in scope.records)


def test_after_first_step_guard_failure_is_hard_not_zero_action():
    instance, _, _ = fixture(); before = instance.robot.step
    def emit(row):
        if row['event'] == 'bounded_gripper_step_confirmed': instance.robot.max_steps -= 1
    with bounded_measurement(instance, emit=emit) as scope:
        with pytest.raises(RuntimeError, match='after backend entry'): instance.set_gripper('close', 15)
    assert len(instance.robot.sent) == 1 and instance.robot.step is before
    assert scope.records[-1]['actions'] is None and scope.records[-1]['actions_confirmed'] == 1


def test_scope_is_owner_bound_and_expired_hold_cannot_be_reused():
    instance, _, _ = fixture(); errors = []; captured = []
    before = instance.robot.step
    def native(command, steps=15):
        captured.append(instance.robot.step)
        return MotionExecutor.set_gripper(instance, command, steps)
    instance.set_gripper = native
    with bounded_measurement(instance) as scope:
        def other_thread():
            try: instance.set_gripper('close', 15)
            except Exception as error: errors.append(error)
        thread = Thread(target=other_thread); thread.start(); thread.join()
        assert len(errors) == 1 and isinstance(errors[0], BindingUnavailable)
        assert not instance.robot.sent
        instance.set_gripper('close', 15)
        with pytest.raises(BoundedMeasurementError, match='no longer active'):
            captured[0](MEASURED_Q, 1)
        assert len(instance.robot.sent) == 15 and len(scope.consumed_gripper_holds) == 1
    assert instance.robot.step is before and instance.set_gripper is native


def test_gripper_proof_calls_no_IK_or_hidden_physics(monkeypatch):
    instance, _, _ = fixture()
    def forbidden(*args, **kwargs): pytest.fail('No hidden physics or IK')
    monkeypatch.setattr(mujoco, 'mj_step', forbidden)
    instance.ik.solve = forbidden; instance.ik.cartesian_path = forbidden
    with bounded_measurement(instance): instance.set_gripper('close', 15)
    assert len(instance.robot.sent) == 15


def test_native_method_cannot_reuse_hold_beyond_its_sealed_maximum():
    instance, _, _ = fixture(); before = instance.robot.step
    raw = instance.robot.state()['q']
    def excessive(command, steps=15):
        for _ in range(steps+1): instance.robot.step(raw, 1)
    instance.set_gripper = excessive
    with bounded_measurement(instance) as scope:
        with pytest.raises(RuntimeError, match='after backend entry'): instance.set_gripper('close', 15)
    assert len(instance.robot.sent) == 15 and instance.robot.step is before
    assert scope.records[-1]['actions'] is None and scope.records[-1]['actions_confirmed'] == 15


def test_gripper_preflight_binding_failure_reaches_same_A_without_dispatch(tmp_path):
    from types import SimpleNamespace
    from sketchik.step_recovery import run_step
    instance, _, _ = fixture(); instance.robot.max_steps=instance.robot.steps+14
    events=[];hub=SimpleNamespace(robot=instance.robot,executor=instance,emit=events.append)
    grounder=SimpleNamespace(compile_step=lambda *a:{'parameters':{'command':'close','steps':15}})
    stage={'source_step':instance.robot.steps,'plan':{'steps':[{'primitive':'set_gripper','target_id':'fixture','command':'close'}]}}
    with bounded_measurement(instance):
        with pytest.raises(BindingUnavailable) as error:
            run_step(hub,grounder,stage,0,{'source_step':instance.robot.steps},[],tmp_path/'grip')
    assert error.value.failure['actions']==0 and error.value.failure['executed'] is False
    assert error.value.recovery[-1]['decision']=='return_to_A' and not instance.robot.sent


def test_backend_binding_exception_after_entry_is_never_zero_action_feedback():
    instance, _, _ = fixture()
    def backend(q, gripper=None): raise BindingUnavailable('Callback failure after backend entered')
    instance.robot.step=backend
    with bounded_measurement(instance) as scope:
        with pytest.raises(RuntimeError,match='after backend entry'):instance.set_gripper('close',15)
    assert scope.records[-1]['event']=='bounded_gripper_dispatch_failed'
    assert scope.records[-1]['actions'] is None


def test_source_step_advance_before_first_backend_cannot_be_labelled_zero_action():
    instance, _, _ = fixture()
    def emit(row):
        if row['event']=='bounded_gripper_step_dispatch_attempt':instance.robot.steps+=1
    with bounded_measurement(instance,emit=emit) as scope:
        with pytest.raises(RuntimeError,match='after backend entry'):instance.set_gripper('close',15)
    assert not instance.robot.sent
    assert scope.records[-1]['actions'] is None
    assert scope.records[-1]['backend_entered_by_this_hook'] is False
    assert scope.records[-1]['observed_physical_step_delta']==1
