"""Opt-in T1 connection refinement; numerical feasibility is not contact safety.

This module does not change RobotIK globally or alter solve/its seed order. Install
on the robot-owning thread, then enter the existing recovery_search context. Each
original Cartesian interval may be bisected three times, along its original XYZ
line and full SO(3) SLERP. Failed solves also consume the 150-call path budget.
There is no executable result until the entire original segment succeeds.
"""
from contextlib import contextmanager
import math
from time import perf_counter
from types import MethodType

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sketchik.kinematics import IKError, quaternion, vector


def refined_cartesian_path(ik, start_q, position, quat_xyzw,
                          spacing_m=.02, angle_step_rad=.14):
    """Compile one complete unchanged Cartesian segment within active T1 limits.

    Requires RobotIK's active recovery deadline and uses its existing solve. Only
    the existing strict-residual failure is refinable: unknown IK failures, time
    exhaustion, and invalid seeds propagate immediately. FK rechecks every
    returned solution with the same strict 0.5 mm / 0.5 degree criteria.
    """
    recovery_deadline = getattr(ik, '_recovery_deadline', None)
    if recovery_deadline is None:
        raise IKError('T1 refinement requires an active recovery_search deadline')
    deadlines = [recovery_deadline]
    search_deadline = getattr(ik, '_search_deadline', None)
    if search_deadline is not None:
        deadlines.append(search_deadline)
    if not all(math.isfinite(value) for value in deadlines):
        raise IKError('T1 refinement requires finite search deadlines')
    deadline = min(deadlines)

    def check_deadline():
        if perf_counter() >= deadline:
            raise IKError('Bounded T1 Cartesian refinement exhausted its time budget')

    def checked_q(value, name):
        result = vector(value, 7, name).copy()
        if np.any(result < ik.limits[:, 0]) or np.any(result > ik.limits[:, 1]):
            raise IKError(f'{name} is outside joint limits')
        return result

    check_deadline()
    q = checked_q(start_q, 'Measured seed')
    p0, r0 = ik.fk(q)
    p0 = vector(p0, 3, 'start position').copy()
    p1 = vector(position, 3, 'position').copy()
    q1 = quaternion(quat_xyzw)
    if (not math.isfinite(spacing_m) or spacing_m <= 0
            or not math.isfinite(angle_step_rad) or angle_step_rad <= 0):
        raise ValueError('Cartesian spacing and angular step must be finite and positive')
    rotations = Rotation.from_quat([Rotation.from_matrix(r0).as_quat(), q1])
    angle = float((rotations[1] * rotations[0].inv()).magnitude())
    count = max(1, math.ceil(np.linalg.norm(p1 - p0) / spacing_m),
                math.ceil(angle / angle_step_rad))
    if count > 150:
        raise IKError('Requested segment exceeds first-version planning bound')
    slerp = Slerp([0., 1.], rotations)
    solutions = []
    attempts = 0

    def failure_pose(target, orientation, start, end, depth):
        return {'path_fraction': end, 'last_solved_fraction': start,
                'position_world_m': target.tolist(),
                'quaternion_xyzw': orientation.tolist(),
                'solve_attempts': attempts, 'refinement_depth': depth,
                'max_refinement_depth': 3}

    def advance(seed, start, end, depth):
        nonlocal attempts
        target = p0 + end * (p1 - p0)
        orientation = slerp(end).as_quat()
        try:
            check_deadline()
            seed = checked_q(seed, 'Measured seed')
            if attempts >= 150:
                raise IKError('T1 Cartesian refinement exhausted its 150-solve planning bound')
            attempts += 1
            sol = ik.solve(target, orientation, seed)
            # A solver completing after the shared deadline cannot yield a path.
            check_deadline()
            solved_q = checked_q(sol.q, 'IK solution')
            actual_p, actual_r = ik.fk(solved_q)
            check_deadline()
            pe = float(np.linalg.norm(actual_p - target))
            re = float((Rotation.from_quat(orientation)
                        * Rotation.from_matrix(actual_r).inv()).magnitude())
            if not (pe < .0005 and re < math.radians(.5)):
                raise IKError('No IK solution within 0.5mm / 0.5deg: '
                              f'FK recheck errors={(pe, re)}')
        except IKError as error:
            error.path_failure = failure_pose(target, orientation, start, end, depth)
            # Do not reinterpret budget, limit, or unknown failures as convergence.
            if not str(error).startswith('No IK solution within 0.5mm / 0.5deg:'):
                raise
            try:
                check_deadline()
            except IKError as deadline_error:
                deadline_error.path_failure = failure_pose(target, orientation, start, end, depth)
                raise
            if depth == 3:
                raise
        else:
            joint_delta = float(np.max(np.abs(solved_q - seed)))
            if joint_delta <= .4:
                solutions.append(sol)
                return solved_q
            if depth == 3:
                error = IKError('Discontinuous IK branch; no trajectory dispatched')
                error.path_failure = {
                    **failure_pose(target, orientation, start, end, depth),
                    'max_joint_delta_rad': joint_delta}
                raise error
        middle = (start + end) / 2
        mid_q = advance(seed, start, middle, depth + 1)
        return advance(mid_q, middle, end, depth + 1)

    for i in range(count):
        q = advance(q, i / count, (i + 1) / count, 0)
    check_deadline()
    return solutions


@contextmanager
def install_t1_refinement(ik):
    """Temporarily install on one instance; non-T1 calls delegate unchanged.

    Use only on the owning execution thread, with no concurrent compilation.
    Nested installations restore their previous instance method on exit. The
    existing recovery/search deadline state is read, never extended or replaced.
    No changes to solve, class methods, physical state, or simulation time occur.
    """
    original = ik.cartesian_path
    had_instance_method = 'cartesian_path' in vars(ik)
    previous_instance_method = vars(ik).get('cartesian_path')

    def dispatch(self, *args, **kwargs):
        if getattr(self, '_recovery_deadline', None) is None:
            return original(*args, **kwargs)
        return refined_cartesian_path(self, *args, **kwargs)

    ik.cartesian_path = MethodType(dispatch, ik)
    try:
        yield ik
    finally:
        if had_instance_method:
            ik.cartesian_path = previous_instance_method
        else:
            del ik.cartesian_path
