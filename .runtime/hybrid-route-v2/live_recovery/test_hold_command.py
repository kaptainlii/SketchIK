"""CPU FK/command contracts only; no physics steps, model API requests or task data."""
from pathlib import Path
import re
import threading
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hold_command import HoldCommands
from sketchik.kinematics import RobotIK


MEASURED_Q = np.array([-1.835222932453114, .6750440625730783,
    1.5768923330218134, -2.700556536286952, 2.8973040366735288,
    2.1657322253693376, -2.8835277598364546])


def xml(lever=.1, coincident=False):
    # Seven CPU hinge bodies, plus a non-arm finger. This is intentionally not
    # a Panda physical validation: only binding, FK math and dispatch contracts.
    bodies = ''.join(f'<body name="link{i}" pos="{0 if coincident else .03} 0 0">'
        f'<joint name="arm{i}" axis="0 0 1" range="-3 {2.8973 if i == 4 else 3}"/>'
        '<geom type="sphere" size=".01" mass=".1"/>' for i in range(7))
    return ('<mujoco><compiler angle="radian"/><worldbody>' + bodies +
        f'<site name="tool" pos="{0 if coincident else lever} 0 0"/>'
        '<body name="finger_body"><joint name="finger" type="slide" axis="1 0 0" range="0 .05"/>'
        '<geom type="sphere" size=".01" mass=".1"/></body>' +
        '</body>' * 7 + '</worldbody></mujoco>')


class ModelView:
    def __init__(self, model):
        self.native = model

    def __getattr__(self, name):
        return getattr(self.native, name)

    def joint_name2id(self, name):
        return self.native.joint(name).id

    def get_joint_qpos_addr(self, name):
        return int(self.native.jnt_qposadr[self.joint_name2id(name)])

    def site_name2id(self, name):
        return self.native.site(name).id

    def body_name2id(self, name):
        return self.native.body(name).id


class CPURobot:
    def __init__(self, robot_xml, q):
        model = mujoco.MjModel.from_xml_string(robot_xml)
        data = mujoco.MjData(model)
        self.env = SimpleNamespace(sim=SimpleNamespace(model=ModelView(model), data=data))
        self.joint_names = [f'arm{i}' for i in range(7)]
        self.q_index = np.arange(7)
        self.robot = SimpleNamespace(arm_joint_indexes=np.arange(7))
        self.site, self.site_id = 'tool', model.site('tool').id
        self.steps, self.max_steps, self.done = 2582, 3000, False
        self.gripper_command = -1.
        self.sent = []
        self.pose_offset = np.zeros(3)
        self.quat_offset = Rotation.identity()
        self.reported_q_offset = np.zeros(7)
        self.set_q(q)

    def set_q(self, q):
        self.env.sim.data.qpos[:7] = q
        self.env.sim.data.qpos[7] = .007
        mujoco.mj_fwdPosition(self.env.sim.model.native, self.env.sim.data)

    def state(self):
        data = self.env.sim.data
        rotation = self.quat_offset * Rotation.from_matrix(data.site_xmat[self.site_id].reshape(3, 3))
        return {'step': self.steps, 'q': (data.qpos[:7] + self.reported_q_offset).tolist(),
            'position': (data.site_xpos[self.site_id] + self.pose_offset).tolist(),
            'quaternion_xyzw': rotation.as_quat().tolist(),
            'finger_joint_names': ['finger'], 'finger_joint_positions': [float(data.qpos[7])],
            'gripper_command': self.gripper_command, 'official_success': 'FORBIDDEN_GT'}

    def step(self, q):
        # Records an absolute command; FK only, never mj_step or environment step.
        q = np.asarray(q)
        ranges = self.env.sim.model.jnt_range[:7]
        assert np.all(q >= ranges[:, 0]) and np.all(q <= ranges[:, 1])
        self.sent.append(q.copy())
        self.set_q(q)
        self.steps += 1


def executor(q=None, **kwargs):
    robot_xml = xml(**kwargs)
    robot = CPURobot(robot_xml, np.zeros(7) if q is None else q)
    ik = RobotIK(robot_xml, robot.joint_names, robot.site)
    # Deliberately preserve more than an arm vector: finger q, velocity and
    # cached transforms all have values that a partial restore could destroy.
    ik.data.qpos[:] = robot.env.sim.data.qpos
    ik.data.qvel[:] = np.arange(ik.model.nv) * .123
    ik.data.qacc[:] = np.arange(ik.model.nv) * .456
    ik.data.ctrl[:] = 0.
    ik.data.time = 17.25
    mujoco.mj_fwdPosition(ik.model, ik.data)
    instance = SimpleNamespace(robot=robot, ik=ik)
    return instance


def arrays(data):
    # Every allocated fixed-buffer array, including all q/FK caches. Arena
    # island/dual-solver pointers can be unallocated after position-only FK and
    # must not be dereferenced merely because Python exposes an ndarray view.
    header = (Path(mujoco.__file__).parent / 'include/mujoco/mjxmacro.h').read_text()
    fixed = header.split('#define MJDATA_POINTERS ')[1].split('// macro for annotating')[0]
    names = re.findall(r'\b(?:X|XMJV)\s*\(\s*\w+\s*,\s*(\w+)\s*,', fixed)
    assert len(names) > 90
    return {name: getattr(data, name).copy() for name in names}


def assert_cache(data, before, time):
    assert data.time == time
    after = arrays(data)
    assert after.keys() == before.keys()
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value, err_msg=name)


def compile_ok(hold, steps=3):
    result = hold.compile(steps)
    assert result['accepted'], result
    return result['artifact']


def test_in_range_hold_is_exact_fixed_measured_q_with_no_ik_or_public_fk_calls():
    actual = MEASURED_Q.copy()
    actual[4] = 2.8972
    instance = executor(actual)
    instance.last_goal = {'q': [0.] * 7}  # must never replace the actual entrance
    instance.ik.solve = lambda *args: pytest.fail('Hold must not solve IK')
    instance.ik.fk = lambda *args: pytest.fail('Hold must not touch the FK cache')
    cache, clock = arrays(instance.ik.data), instance.ik.data.time
    backend_cache = arrays(instance.robot.env.sim.data)
    hold = HoldCommands(instance)
    artifact = compile_ok(hold, 30)
    assert artifact['joint_target_rad'] == actual.tolist()
    assert artifact['command_source'] == 'unchanged_measured_q'
    assert artifact['signed_correction_rad'] == [0.] * 7
    assert artifact['ik_solves'] == 0
    assert 'official_success' not in repr(artifact) and 'FORBIDDEN_GT' not in repr(artifact)
    assert_cache(instance.ik.data, cache, clock)
    assert_cache(instance.robot.env.sim.data, backend_cache, 0.)
    result = hold.execute(artifact)
    assert result['accepted'] and result['actions'] == 30
    assert len(instance.robot.sent) == 30
    for target in instance.robot.sent:
        np.testing.assert_array_equal(target, actual)
    assert_cache(instance.ik.data, cache, clock)


def test_real_recorded_micro_overshoot_compiles_minimal_sealed_correction():
    instance = executor(MEASURED_Q)
    hold = HoldCommands(instance)
    cache, clock = arrays(instance.ik.data), instance.ik.data.time
    artifact = compile_ok(hold)
    expected = MEASURED_Q.copy()
    expected[4] = instance.ik.upper[4]
    assert artifact['measured_q_rad'] == MEASURED_Q.tolist()
    assert artifact['joint_target_rad'] == expected.tolist()
    assert artifact['max_joint_correction_rad'] == pytest.approx(1.4036673528838861e-5)
    assert artifact['robot_binding']['hold_projection_bounds_rad'] == np.column_stack([
        instance.ik.lower, instance.ik.upper]).tolist()
    assert 'RobotIK.lower/upper' in artifact['robot_binding']['hold_projection_boundary_source']
    assert np.count_nonzero(artifact['signed_correction_rad']) == 1
    assert artifact['position_correction_m'] < .005
    assert artifact['rotation_correction_rad'] < np.deg2rad(3.)
    assert artifact['command_source'].startswith('componentwise_projection')
    assert artifact['collision_checked'] is False
    assert_cache(instance.ik.data, cache, clock)
    result = hold.execute(artifact)
    assert result['accepted'] and result['actions'] == 3
    for target in instance.robot.sent:
        np.testing.assert_array_equal(target, expected)


@pytest.mark.parametrize('lower', [False, True])
def test_joint_projection_beyond_existing_tolerance_is_zero_action_refusal(lower):
    q = np.zeros(7)
    q[0] = -3.020001 if lower else 3.020001
    instance = executor(q)
    result = HoldCommands(instance).compile()
    assert not result['accepted'] and result['actions'] == 0
    assert result['code'] == 'joint_correction_exceeds_tolerance'
    assert not instance.robot.sent


def test_position_projection_beyond_existing_tolerance_is_rejected():
    q = np.zeros(7)
    q[6] = 3.001
    instance = executor(q, lever=10.)
    result = HoldCommands(instance).compile()
    assert result['code'] == 'pose_correction_exceeds_tolerance'
    assert result['actions'] == 0 and not instance.robot.sent


def test_full_orientation_projection_beyond_three_degrees_is_rejected():
    q = np.full(7, 3.01)
    q[4] = 2.9073
    instance = executor(q, coincident=True)
    result = HoldCommands(instance).compile()
    assert result['code'] == 'pose_correction_exceeds_tolerance'
    assert result['actions'] == 0 and not instance.robot.sent


@pytest.mark.parametrize('mismatch', ['q', 'position', 'orientation'])
def test_actual_q_and_full_fk_consistency_required(mismatch):
    instance = executor(MEASURED_Q)
    if mismatch == 'q':
        instance.robot.reported_q_offset[0] = .001
    elif mismatch == 'position':
        instance.robot.pose_offset[2] = 2e-6
    else:
        instance.robot.quat_offset = Rotation.from_euler('x', 2e-6)
    cache, clock = arrays(instance.ik.data), instance.ik.data.time
    result = HoldCommands(instance).compile()
    assert result['code'] == ('measured_q_mismatch' if mismatch == 'q' else 'measured_fk_mismatch')
    assert result['actions'] == 0 and not instance.robot.sent
    assert_cache(instance.ik.data, cache, clock)


@pytest.mark.parametrize('unknown', ['missing_limits', 'different_limits', 'unlimited', 'wrong_order', 'wrong_site', 'wrong_inset'])
def test_unknown_model_or_limits_reject_without_mutating_full_cache(unknown):
    instance = executor(MEASURED_Q)
    if unknown == 'missing_limits':
        del instance.ik.limits
    elif unknown == 'different_limits':
        instance.ik.limits[0, 0] -= .001
    elif unknown == 'unlimited':
        instance.ik.model.jnt_limited[0] = 0
    elif unknown == 'wrong_order':
        instance.robot.robot.arm_joint_indexes = np.arange(7)[::-1]
    elif unknown == 'wrong_site':
        instance.ik.site_id = -1
    else:
        instance.ik.lower[0] += .001
    cache, clock = arrays(instance.ik.data), instance.ik.data.time
    result = HoldCommands(instance).compile()
    assert not result['accepted'] and result['actions'] == 0
    assert not instance.robot.sent
    assert_cache(instance.ik.data, cache, clock)


@pytest.mark.parametrize('change', ['q', 'finger', 'step', 'gripper', 'model', 'cache', 'artifact', 'budget', 'done'])
def test_changed_entrance_artifact_or_budget_never_dispatches(change):
    instance = executor(MEASURED_Q)
    hold = HoldCommands(instance)
    artifact = compile_ok(hold)
    if change == 'q':
        q = MEASURED_Q.copy()
        q[1] += 1e-9
        instance.robot.set_q(q)
    elif change == 'finger':
        instance.robot.env.sim.data.qpos[7] += 1e-9
    elif change == 'step':
        instance.robot.steps += 1
    elif change == 'gripper':
        instance.robot.gripper_command = 1.
    elif change == 'model':
        instance.ik.model.site_pos[instance.ik.site_id, 0] += .001
    elif change == 'cache':
        instance.ik.data.qpos[7] += .001
    elif change == 'artifact':
        artifact['joint_target_rad'][0] += .001
    elif change == 'budget':
        instance.robot.max_steps = instance.robot.steps + 1
    else:
        instance.robot.done = True
    result = hold.execute(artifact)
    assert not result['accepted'] and result['actions'] == 0
    assert not instance.robot.sent


def test_same_artifact_is_consumed_once_even_when_backend_does_not_advance():
    instance = executor()
    hold = HoldCommands(instance)
    artifact = compile_ok(hold, 1)
    instance.robot.step = lambda q: instance.robot.sent.append(q.copy())
    assert hold.execute(artifact)['actions'] == 1
    result = hold.execute(artifact)
    assert result['code'] == 'already_consumed' and result['actions'] == 0
    assert len(instance.robot.sent) == 1


@pytest.mark.parametrize('budget', [0, 2])
def test_insufficient_initial_budget_is_structured_refusal(budget):
    instance = executor()
    instance.robot.max_steps = instance.robot.steps + budget
    result = HoldCommands(instance).compile(3)
    assert result['code'] == 'insufficient_budget' and result['actions'] == 0


def test_backend_error_never_claims_certified_zero_actions_or_automatically_retries():
    instance = executor()
    hold = HoldCommands(instance)
    artifact = compile_ok(hold)

    def uncertain_step(q):
        instance.robot.sent.append(q.copy())
        raise RuntimeError('Error after entering backend')

    instance.robot.step = uncertain_step
    result = hold.execute(artifact)
    assert result['event'] == 'hold_dispatch_failed'
    assert result['actions'] is None and result['automatic_retry'] is False
    assert len(instance.robot.sent) == 1
    assert hold.execute(artifact)['code'] == 'already_consumed'


def test_state_change_during_compile_is_rejected(monkeypatch):
    instance = executor(MEASURED_Q)
    cache, clock = arrays(instance.ik.data), instance.ik.data.time
    original = mujoco.mj_fwdPosition

    def change_after_fk(model, data):
        original(model, data)
        instance.robot.gripper_command = 1.

    monkeypatch.setattr(mujoco, 'mj_fwdPosition', change_after_fk)
    result = HoldCommands(instance).compile()
    assert result['code'] == 'entrance_changed' and result['actions'] == 0
    assert_cache(instance.ik.data, cache, clock)


@pytest.mark.parametrize('field', ['body_pos', 'jnt_axis', 'site_pos', 'qpos0'])
def test_matching_entry_pose_does_not_excuse_unknown_backend_kinematics(field):
    instance = executor()
    backend = instance.robot.env.sim.model
    if field == 'body_pos':
        backend.body_pos[2, 1] += .001
    elif field == 'jnt_axis':
        backend.jnt_axis[0] = [1., 0., 0.]
    elif field == 'site_pos':
        backend.site_pos[instance.robot.site_id, 1] += .001
    else:
        backend.qpos0[0] += .001
    # Leave the measured site cache unchanged: only the model correspondence
    # check can reject this changed backend before evaluating hypothetical q.
    result = HoldCommands(instance).compile()
    assert result['code'] == 'unknown_model_mapping' and result['actions'] == 0
    assert not instance.robot.sent


def test_changed_backend_kinematics_after_sealing_cannot_dispatch():
    instance = executor()
    hold = HoldCommands(instance)
    artifact = compile_ok(hold)
    instance.robot.env.sim.model.jnt_axis[0] = [1., 0., 0.]
    result = hold.execute(artifact)
    assert result['code'] == 'unknown_model_mapping' and result['actions'] == 0
    assert not instance.robot.sent


def test_compile_and_dispatch_cannot_move_to_another_thread():
    instance = executor()
    hold = HoldCommands(instance)
    artifact = compile_ok(hold)
    results = []
    thread = threading.Thread(target=lambda: results.extend([hold.compile(), hold.execute(artifact)]))
    thread.start()
    thread.join()
    assert len(results) == 2
    assert all(result['code'] == 'wrong_thread' and result['actions'] == 0 for result in results)
    assert not instance.robot.sent


@pytest.mark.parametrize('value', [-3., -3. + 1e-6, 3. - 1e-6, 3.])
def test_in_hard_limits_q_is_unchanged_even_outside_inner_bounds(value):
    q = np.zeros(7)
    q[0] = value
    instance = executor(q)
    artifact = compile_ok(HoldCommands(instance))
    assert artifact['joint_target_rad'] == q.tolist()
    assert artifact['command_source'] == 'unchanged_measured_q'


def test_below_hard_lower_limit_uses_existing_ik_lower_only_for_violating_component():
    q = np.zeros(7)
    q[0], q[1] = -3. - 4e-6, 3. - 1e-6
    instance = executor(q)
    hold = HoldCommands(instance)
    artifact = compile_ok(hold)
    expected = q.copy()
    expected[0] = instance.ik.lower[0]
    assert artifact['joint_target_rad'] == expected.tolist()
    assert artifact['signed_correction_rad'][0] == pytest.approx(14e-6)
    assert artifact['signed_correction_rad'][1] == 0.
    result = hold.execute(artifact)
    assert result['actions'] == 3
    for target in instance.robot.sent:
        np.testing.assert_array_equal(target, expected)
