"""Isolated bounded wait-command prototype; no installation or motion on import.

Compile and execute on the robot-owning thread. A hold keeps entry measured q
unchanged, except for explicit componentwise projection of out-of-range values
to RobotIK's existing numerical inner bounds. Physical-limit-in-range values
remain unchanged even when they lie outside those inner numerical bounds.
No IK, old goal, obstacle handling, or task/attachment judgement is involved.
The robot-only FK uses a private complete MjData copy, leaving its source cache
untouched. This prototype requires a verified RobotIK/LiberoRobot-style mapping.
"""
from copy import copy, deepcopy
import hashlib
import math
import threading

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sketchik.motion_record import seal_motion, source_state, validate_motion


POSITION_TOLERANCE_M = .005
ROTATION_TOLERANCE_RAD = math.radians(3.)
JOINT_TOLERANCE_RAD = .02
FK_CONSISTENCY_TOLERANCE = 1e-6


class _Refusal(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _refuse(code, message):
    raise _Refusal(code, message)


def _array(value, shape):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        _refuse('invalid_state_or_model', f'Expected finite array of shape {shape}')
    return result.copy()


def _pose_error(position, rotation, other_position, other_rotation):
    return (float(np.linalg.norm(position - other_position)),
            float((Rotation.from_matrix(rotation)
                   * Rotation.from_matrix(other_rotation).inv()).magnitude()))


def _model_digest(model):
    # Only the robot-only IK model is serialized. Never serialize the task model.
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


def _kinematic_mapping(ik, backend, arm_ids):
    """Compare robot-only kinematics against corresponding backend robot fields.

    Enumerates only robot-only names, never backend task/object bodies. A shared
    entrance FK alone would not prove that a nearby projected pose corresponds.
    """
    robot = ik.model
    records = []
    for body_id in range(robot.nbody):
        name = robot.body(body_id).name
        real_id = 0 if body_id == 0 else backend.body_name2id(name)
        parent = int(robot.body_parentid[body_id])
        real_parent = int(backend.body_parentid[real_id])
        expected_parent = 0 if parent == 0 else backend.body_name2id(robot.body(parent).name)
        if (real_parent != expected_parent
                or int(robot.body_mocapid[body_id]) != -1
                or int(backend.body_mocapid[real_id]) != -1):
            _refuse('unknown_model_mapping', 'Robot body ancestry/mocap differs from backend')
        values = {}
        for key in ('body_pos', 'body_quat'):
            expected = np.asarray(getattr(robot, key)[body_id])
            actual = np.asarray(getattr(backend, key)[real_id])
            if not np.array_equal(expected, actual):
                _refuse('unknown_model_mapping', f'Robot {key} differs from backend')
            values[key] = actual.tolist()
        records.append({'body': name, 'backend_body_id': int(real_id), **values})
    for joint_id in range(robot.njnt):
        name = robot.joint(joint_id).name
        real_id = backend.joint_name2id(name)
        expected_body = backend.body_name2id(robot.body(int(robot.jnt_bodyid[joint_id])).name)
        if int(backend.jnt_bodyid[real_id]) != expected_body:
            _refuse('unknown_model_mapping', 'Robot joint body differs from backend')
        for key in ('jnt_pos', 'jnt_axis', 'jnt_type'):
            if not np.array_equal(getattr(robot, key)[joint_id], getattr(backend, key)[real_id]):
                _refuse('unknown_model_mapping', f'Robot {key} differs from backend')
        a, b = int(robot.jnt_qposadr[joint_id]), int(backend.jnt_qposadr[real_id])
        if robot.qpos0[a] != backend.qpos0[b]:
            _refuse('unknown_model_mapping', 'Robot joint reference differs from backend')
    site_name = robot.site(ik.site_id).name
    real_site = backend.site_name2id(site_name)
    expected_body = backend.body_name2id(robot.body(int(robot.site_bodyid[ik.site_id])).name)
    if int(backend.site_bodyid[real_site]) != expected_body:
        _refuse('unknown_model_mapping', 'EEF site body differs from backend')
    for key in ('site_pos', 'site_quat'):
        if not np.array_equal(getattr(robot, key)[ik.site_id], getattr(backend, key)[real_site]):
            _refuse('unknown_model_mapping', f'EEF {key} differs from backend')
    # The EEF transform must depend on exactly these seven measured arm joints.
    chain_joints, body_id = [], int(robot.site_bodyid[ik.site_id])
    while body_id:
        first, count = int(robot.body_jntadr[body_id]), int(robot.body_jntnum[body_id])
        chain_joints.extend(range(first, first + count))
        body_id = int(robot.body_parentid[body_id])
    if set(chain_joints) != set(arm_ids):
        _refuse('unknown_model_mapping', 'EEF depends on unmeasured/non-arm joint state')
    return records


def _binding(executor):
    """Verify actual backend command order, FK order, EEF site and strict limits."""
    robot, ik = executor.robot, executor.ik
    if not isinstance(ik.model, mujoco.MjModel) or not isinstance(ik.data, mujoco.MjData):
        _refuse('unknown_model_mapping', 'A complete native robot-only model/data pair is required')
    names = list(robot.joint_names)
    if len(names) != 7 or len(set(names)) != 7:
        _refuse('unknown_model_mapping', 'Seven unique ordered arm joint names are required')
    model = robot.env.sim.model
    backend_ids = np.asarray([model.joint_name2id(name) for name in names], dtype=int)
    backend_q = np.asarray([model.get_joint_qpos_addr(name) for name in names], dtype=int)
    fk_ids = np.asarray([ik.model.joint(name).id for name in names], dtype=int)
    fk_q = ik.model.jnt_qposadr[fk_ids]
    if (not np.array_equal(robot.robot.arm_joint_indexes, backend_ids)
            or not np.array_equal(robot.q_index, backend_q)
            or not np.array_equal(ik.q_index, fk_q)
            or not np.all(model.jnt_type[backend_ids] == int(mujoco.mjtJoint.mjJNT_HINGE))
            or not np.all(ik.model.jnt_type[fk_ids] == int(mujoco.mjtJoint.mjJNT_HINGE))
            or not np.all(model.jnt_limited[backend_ids])
            or not np.all(ik.model.jnt_limited[fk_ids])
            or ik.model.site(robot.site).id != ik.site_id
            or model.site_name2id(robot.site) != robot.site_id):
        _refuse('unknown_model_mapping', 'Backend/FK joint or EEF mapping is not verified')
    limits = _array(model.jnt_range[backend_ids], (7, 2))
    if (np.any(limits[:, 0] >= limits[:, 1])
            or not np.array_equal(limits, ik.limits)
            or not np.array_equal(limits, ik.model.jnt_range[fk_ids])):
        _refuse('unknown_limits', 'Backend and robot-only finite strict limits must agree')
    lower, upper = _array(ik.lower, (7,)), _array(ik.upper, (7,))
    if (not np.array_equal(lower, limits[:, 0] + 1e-5)
            or not np.array_equal(upper, limits[:, 1] - 1e-5)
            or np.any(lower >= upper)):
        _refuse('unknown_limits', 'RobotIK inner bounds do not match its existing model-derived inset')
    kinematic_mapping = _kinematic_mapping(ik, model, fk_ids)
    # Non-arm qpos and mocap can affect FK; retain and bind them as well.
    binding = {'joint_names': names, 'backend_joint_ids': backend_ids.tolist(),
               'backend_q_index': backend_q.tolist(), 'fk_q_index': fk_q.tolist(),
               'eef_site': robot.site, 'backend_site_id': int(robot.site_id),
               'fk_site_id': int(ik.site_id), 'limits_rad': limits.tolist(),
               'hold_projection_bounds_rad': np.column_stack([lower, upper]).tolist(),
               'hold_projection_boundary_source': 'existing RobotIK.lower/upper = verified hard limits +/- 1e-5 rad',
               'robot_only_model_sha256': _model_digest(ik.model),
               'verified_robot_body_mapping': kinematic_mapping,
               'robot_only_qpos': ik.data.qpos.tolist(),
               'robot_only_mocap_pos': ik.data.mocap_pos.tolist(),
               'robot_only_mocap_quat': ik.data.mocap_quat.tolist()}
    return binding, limits


def _snapshot(executor):
    robot = executor.robot
    state = source_state(robot.state())  # excludes task success / GT fields
    q = _array(state['q'], (7,))
    _array(state['position'], (3,))
    quat = _array(state['quaternion_xyzw'], (4,))
    if abs(np.linalg.norm(quat) - 1.) > 1e-3:
        _refuse('invalid_state_or_model', 'Measured quaternion must be unit length')
    if state['gripper_command'] not in (-1., 1.):
        _refuse('invalid_state_or_model', 'Unknown current gripper command')
    if (type(robot.steps) is not int or type(robot.max_steps) is not int
            or state['step'] != robot.steps):
        _refuse('invalid_state_or_model', 'Physical step/budget correspondence is unknown')
    # A stale state() implementation must not certify a command entrance.
    backend_q = _array(robot.env.sim.data.qpos[robot.q_index], (7,))
    if not np.array_equal(q, backend_q):
        _refuse('measured_q_mismatch', 'Public measured q differs from backend qpos')
    return state


class HoldCommands:
    """Explicit compile/seal/dispatch interface for a fixed measured-q wait.

    This class is not installed on MotionExecutor. Dispatch retains its normal
    fixed entrance q across all requested steps, with no re-projection or chase.
    Preflight failures are structured zero-action results. Unexpected backend
    failures stop immediately and explicitly leave action count uncertain.
    """
    def __init__(self, executor):
        self.executor = executor
        self.owner_thread = threading.get_ident()
        self.consumed = set()
        self.serial = 0

    def _owner(self):
        if threading.get_ident() != self.owner_thread:
            _refuse('wrong_thread', 'Hold compilation/dispatch requires the robot-owning thread')

    def _budget(self, steps):
        robot = self.executor.robot
        if type(steps) is not int or not 1 <= steps <= 200:
            _refuse('invalid_steps', 'steps must be an integer in 1..200')
        if getattr(robot, 'done', False):
            _refuse('episode_ended', 'Episode already ended')
        if steps > robot.max_steps - robot.steps:
            _refuse('insufficient_budget', 'Requested hold exceeds physical step budget')

    @staticmethod
    def _failure(error):
        return {'accepted': False, 'event': 'hold_rejected', 'actions': 0,
                'code': getattr(error, 'code', 'invalid_state_or_model'),
                'reason': str(error), 'collision_checked': False}

    def compile(self, steps=10):
        try:
            self._owner()
            state = _snapshot(self.executor)
            self._budget(steps)
            binding, limits = _binding(self.executor)
            q = np.asarray(state['q'], float)
            inner = np.asarray(binding['hold_projection_bounds_rad'])
            command = q.copy()
            below, above = q < limits[:, 0], q > limits[:, 1]
            command[below] = inner[below, 0]
            command[above] = inner[above, 1]
            delta = command - q
            max_delta = float(np.max(np.abs(delta)))
            if max_delta > JOINT_TOLERANCE_RAD:
                _refuse('joint_correction_exceeds_tolerance', 'Projection exceeds existing .02 rad joint tolerance')
            ik = self.executor.ik
            # Copy the whole robot, including finger/non-arm qpos and all caches.
            # FK evaluation never writes to the real IK data or simulator data.
            scratch = copy(ik.data)  # MuJoCo's native MjData copy includes caches

            def fk(target):
                scratch.qpos[ik.q_index] = target
                mujoco.mj_fwdPosition(ik.model, scratch)
                return (scratch.site_xpos[ik.site_id].copy(),
                        scratch.site_xmat[ik.site_id].reshape(3, 3).copy())

            measured_p, measured_r = fk(q)
            entrance_pe, entrance_re = _pose_error(measured_p, measured_r,
                np.asarray(state['position']), Rotation.from_quat(state['quaternion_xyzw']).as_matrix())
            if max(entrance_pe, entrance_re) > FK_CONSISTENCY_TOLERANCE:
                _refuse('measured_fk_mismatch', 'Robot-only FK differs from real measured full EEF pose')
            projected = bool(np.any(delta != 0.))
            target_p, target_r = fk(command) if projected else (measured_p, measured_r)
            pe, re = _pose_error(target_p, target_r, measured_p, measured_r)
            if pe > POSITION_TOLERANCE_M or re > ROTATION_TOLERANCE_RAD:
                _refuse('pose_correction_exceeds_tolerance', 'Projected hold exceeds existing 5mm / 3deg tolerance')
            if (_snapshot(self.executor) != state
                    or _binding(self.executor)[0] != binding):
                _refuse('entrance_changed', 'State/model changed during hold compilation')
            self._budget(steps)
            self.serial += 1
            artifact = seal_motion({'version': 1, 'kind': 'measured_joint_hold',
                'executor_identity': id(self.executor), 'compiler_identity': id(self),
                'compile_serial': self.serial, 'source_state': state,
                'robot_binding': binding, 'steps': steps,
                'joint_target_rad': command.tolist(),
                'command_source': ('componentwise_projection_of_out_of_limit_measured_q_to_existing_ik_inner_bounds'
                                   if projected else 'unchanged_measured_q'),
                'measured_q_rad': q.tolist(), 'signed_correction_rad': delta.tolist(),
                'max_joint_correction_rad': max_delta,
                'measured_fk_pose': {'position': measured_p.tolist(),
                    'quaternion_xyzw': Rotation.from_matrix(measured_r).as_quat().tolist()},
                'command_fk_pose': {'position': target_p.tolist(),
                    'quaternion_xyzw': Rotation.from_matrix(target_r).as_quat().tolist()},
                'position_correction_m': pe, 'rotation_correction_rad': re,
                'entrance_fk_position_error_m': entrance_pe,
                'entrance_fk_rotation_error_rad': entrance_re,
                'tolerances': {'position_m': POSITION_TOLERANCE_M,
                    'rotation_rad': ROTATION_TOLERANCE_RAD, 'max_joint_rad': JOINT_TOLERANCE_RAD},
                'collision_checked': False, 'ik_solves': 0,
                'scope': 'Bounded command compilation only; does not establish prior arrival, contact safety, holding or task success'})
            return {'accepted': True, 'event': 'hold_compiled', 'actions': 0, 'artifact': artifact}
        except Exception as error:
            return self._failure(error)

    def execute(self, artifact):
        try:
            self._owner()
            artifact = deepcopy(artifact)
            state = _snapshot(self.executor)
            validate_motion(artifact, state, id(self.executor))
            if artifact['compiler_identity'] != id(self) or artifact['kind'] != 'measured_joint_hold':
                _refuse('artifact_mismatch', 'Hold belongs to another compiler or command kind')
            if artifact['artifact_id'] in self.consumed:
                _refuse('already_consumed', 'Compiled hold can be consumed only once')
            if _binding(self.executor)[0] != artifact['robot_binding']:
                _refuse('model_changed', 'Robot model/limits/FK reference changed before dispatch')
            self._budget(artifact['steps'])
            target = _array(artifact['joint_target_rad'], (7,))
            limits = np.asarray(artifact['robot_binding']['limits_rad'])
            if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
                _refuse('invalid_target', 'Sealed target is outside verified strict limits')
            # Final entrance recheck after model/budget checks; no await/callback
            # occurs before robot.step on the same exclusive execution thread.
            if _snapshot(self.executor) != state:
                _refuse('entrance_changed', 'Measured entrance changed before dispatch')
        except Exception as error:
            return self._failure(error)
        self.consumed.add(artifact['artifact_id'])
        robot = self.executor.robot
        start_step, actions = robot.steps, 0
        try:
            for _ in range(artifact['steps']):
                if getattr(robot, 'done', False):
                    break
                robot.step(target.copy())  # same sealed target; never current/old goal
                actions += 1
        except Exception as error:
            return {'accepted': False, 'event': 'hold_dispatch_failed',
                    'actions_confirmed': actions, 'actions': None,
                    'observed_physical_step_delta': robot.steps - start_step,
                    'code': 'backend_dispatch_error', 'reason': str(error),
                    'artifact_id': artifact['artifact_id'], 'automatic_retry': False,
                    'scope': 'Backend error; whether the failing call sent an action is not certified'}
        return {'accepted': True, 'event': 'hold_finished', 'actions': actions,
                'artifact_id': artifact['artifact_id'], 'state': source_state(robot.state()),
                'joint_target_rad': artifact['joint_target_rad'],
                'command_source': artifact['command_source'], 'collision_checked': False,
                'scope': 'Command dispatched; physical arrival/contact/holding/task success are not certified'}
