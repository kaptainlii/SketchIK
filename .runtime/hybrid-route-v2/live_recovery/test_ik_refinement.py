"""CPU contracts for opt-in T1 refinement; these are not physical success tests."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

import ik_refinement as refinement
from ik_refinement import install_t1_refinement, refined_cartesian_path
from sketchik.kinematics import IKError, RobotIK, Solution


class BasinIK(RobotIK):
    """Analytically invertible full-pose mechanism with a local solver basin.

    Translation has a known 30 rad/m scale; SO(3) is encoded by rotation vectors.
    This lets tests check path geometry independently of the connector's code.
    The final joint is redundant, as in the seven-joint arm.
    """
    def __init__(self, basin=math.inf, reachable_x=math.inf):
        self.limits = np.tile([-100., 100.], (7, 1))
        self.basin = basin
        self.reachable_x = reachable_x
        self.calls = []
        self.fk_calls = 0
        self._recovery_deadline = None

    def fk(self, q):
        self.fk_calls += 1
        return np.asarray(q[:3]) / 30., Rotation.from_rotvec(q[3:6]).as_matrix()

    def solve(self, position, quat_xyzw, seed):
        q = np.r_[30. * np.asarray(position),
                  Rotation.from_quat(quat_xyzw).as_rotvec(), 0.]
        self.calls.append((np.asarray(position).copy(), np.asarray(quat_xyzw).copy(),
                           np.asarray(seed).copy()))
        if position[0] > self.reachable_x or np.max(np.abs(q - seed)) > self.basin:
            raise IKError('No IK solution within 0.5mm / 0.5deg: best errors=(0.01, 0.0)')
        return Solution(q, 0., 0., 0., 1)


IDENTITY = [0., 0., 0., 1.]


def activate(ik):
    ik._recovery_deadline = refinement.perf_counter() + 60.
    return ik


def test_strict_coarse_failure_connects_by_same_pose_path():
    ik = activate(BasinIK(basin=.35))
    seed = np.r_[[.1, -.1, .2], [.1, .2, -.1], 0.]
    start_p, start_r = ik.fk(seed)
    goal = start_p + [.04, .02, -.01]
    goal_r = Rotation.from_euler('xyz', [.5, -.3, .6])
    quat = goal_r.as_quat()
    with pytest.raises(IKError, match='No IK solution'):
        ik.cartesian_path(seed, goal, quat, spacing_m=.2, angle_step_rad=3.)
    ik.calls.clear()
    with install_t1_refinement(ik):
        solutions = ik.cartesian_path(seed, goal, quat, spacing_m=.2, angle_step_rad=3.)
    assert len(solutions) >= 4
    # Independently project FK onto the original line and evaluate SO(3) there.
    direction = goal - start_p
    interpolation = Slerp([0., 1.], Rotation.from_quat([
        Rotation.from_matrix(start_r).as_quat(), quat]))
    previous = seed
    previous_t = 0.
    for sol in solutions:
        actual_p, actual_r = ik.fk(sol.q)
        t = float(np.dot(actual_p - start_p, direction) / np.dot(direction, direction))
        assert previous_t < t <= 1. + 1e-12
        np.testing.assert_allclose(actual_p, start_p + t * direction, atol=1e-12)
        assert (Rotation.from_matrix(actual_r) * interpolation(t).inv()).magnitude() < 1e-12
        assert np.max(np.abs(sol.q - previous)) <= .4
        assert sol.position_error_m < .0005
        assert sol.rotation_error_rad < math.radians(.5)
        previous, previous_t = sol.q, t
    actual_p, actual_r = ik.fk(solutions[-1].q)
    np.testing.assert_allclose(actual_p, goal, atol=1e-12)
    assert (Rotation.from_matrix(actual_r) * goal_r.inv()).magnitude() < 1e-12
    # Rejected original endpoint is actually retried after successful midpoints.
    assert sum(np.linalg.norm(p - goal) < 1e-12 for p, _, _ in ik.calls) >= 2


def test_successful_but_discontinuous_solution_still_refines():
    ik = activate(BasinIK())
    result = refined_cartesian_path(ik, np.zeros(7), [.02, 0., 0.], IDENTITY)
    assert [sol.q[0] for sol in result] == pytest.approx([.3, .6])
    assert len(ik.calls) == 3


def test_true_unreachable_late_goal_never_returns_partial():
    ik = activate(BasinIK(reachable_x=.025))
    with pytest.raises(IKError, match='No IK solution') as failed:
        refined_cartesian_path(ik, np.zeros(7), [.04, 0., 0.], IDENTITY)
    assert any(0. < p[0] <= .025 for p, _, _ in ik.calls)
    assert failed.value.path_failure['refinement_depth'] == 3
    assert not hasattr(failed.value, 'solutions')


def test_three_levels_are_a_hard_limit_even_when_four_would_connect():
    ik = activate(BasinIK(basin=.05))
    # Total joint travel .6: depth 3 still requires .075, depth 4 needs .0375.
    with pytest.raises(IKError, match='No IK solution') as failed:
        refined_cartesian_path(ik, np.zeros(7), [.02, 0., 0.], IDENTITY)
    assert len(ik.calls) == 4
    assert failed.value.path_failure['path_fraction'] == pytest.approx(1 / 8)
    assert min(p[0] for p, _, _ in ik.calls) == pytest.approx(.02 / 8)


def test_joint_jump_still_rejected_at_depth_three():
    ik = activate(BasinIK())
    with pytest.raises(IKError, match='Discontinuous IK branch') as failed:
        refined_cartesian_path(ik, np.zeros(7), [.2, 0., 0.], IDENTITY,
                               spacing_m=1.)
    assert len(ik.calls) == 4
    assert failed.value.path_failure['max_joint_delta_rad'] == pytest.approx(.75)


def test_150_solve_budget_counts_failed_attempts_and_stops_without_partial():
    ik = activate(BasinIK(basin=.0151))
    # 76 coarse intervals each require one failed and two successful solves.
    with pytest.raises(IKError, match='150-solve planning bound') as failed:
        refined_cartesian_path(ik, np.zeros(7), [.076, 0., 0.], IDENTITY,
                               spacing_m=.001)
    assert len(ik.calls) == 150
    assert failed.value.path_failure['solve_attempts'] == 150
    assert not hasattr(failed.value, 'solutions')


def test_150_successful_nodes_allowed_but_larger_original_count_rejected():
    ik = activate(BasinIK())
    result = refined_cartesian_path(ik, np.zeros(7), [.15, 0., 0.], IDENTITY,
                                   spacing_m=.001)
    assert len(result) == len(ik.calls) == 150
    ik.calls.clear()
    with pytest.raises(IKError, match='first-version planning bound'):
        refined_cartesian_path(ik, np.zeros(7), [.151, 0., 0.], IDENTITY,
                               spacing_m=.001)
    assert not ik.calls


@pytest.mark.parametrize('search_deadline', [None, 9.])
def test_expired_shared_deadline_stops_before_any_fk_or_solve(monkeypatch, search_deadline):
    ik = activate(BasinIK())
    ik._recovery_deadline = 10.
    ik._search_deadline = search_deadline
    monkeypatch.setattr(refinement, 'perf_counter', lambda: 10.)
    with pytest.raises(IKError, match='time budget'):
        refined_cartesian_path(ik, np.zeros(7), [.02, 0., 0.], IDENTITY)
    assert not ik.calls
    assert ik.fk_calls == 0


@pytest.mark.parametrize('fail_last', [False, True])
def test_deadline_during_solve_rejects_success_or_failure_without_retry(monkeypatch, fail_last):
    ik = activate(BasinIK())
    now = [0.]
    ik._recovery_deadline = 10.
    monkeypatch.setattr(refinement, 'perf_counter', lambda: now[0])
    original_solve = ik.solve

    def timed_solve(*args):
        sol = original_solve(*args)
        if len(ik.calls) == 2:
            now[0] = 11.
            if fail_last:
                raise IKError('No IK solution within 0.5mm / 0.5deg: expired')
        return sol

    ik.solve = timed_solve
    with pytest.raises(IKError, match='time budget'):
        refined_cartesian_path(ik, np.zeros(7), [.02, 0., 0.], IDENTITY,
                               spacing_m=.01)
    assert len(ik.calls) == 2


def test_limit_search_deadline_can_only_shorten_recovery_deadline(monkeypatch):
    ik = activate(BasinIK())
    ik._recovery_deadline = 10.
    ik._search_deadline = 5.
    monkeypatch.setattr(refinement, 'perf_counter', lambda: 6.)
    with pytest.raises(IKError, match='time budget'):
        refined_cartesian_path(ik, np.zeros(7), [.02, 0., 0.], IDENTITY)
    assert not ik.calls


def test_invalid_measured_seed_stops_before_any_fk_or_solve():
    ik = activate(BasinIK())
    with pytest.raises(IKError, match='outside joint limits'):
        refined_cartesian_path(ik, np.full(7, 101.), [.02, 0., 0.], IDENTITY)
    assert not ik.calls
    assert ik.fk_calls == 0


@pytest.mark.parametrize('message', [
    'Measured seed is outside joint limits',
    'Bounded alternative-seed IK search exhausted its time budget',
    'unexpected model failure',
])
def test_non_residual_failure_propagates_immediately(message):
    ik = activate(BasinIK())
    calls = []

    def failed_solve(*args):
        calls.append(args)
        raise IKError(message)

    ik.solve = failed_solve
    with pytest.raises(IKError, match=message):
        refined_cartesian_path(ik, np.zeros(7), [.02, 0., 0.], IDENTITY)
    assert len(calls) == 1


@pytest.mark.parametrize('position_error,angle_error', [(.0005, 0.), (0., math.radians(.5))])
def test_strict_tolerances_not_relaxed_for_reported_best_solution(position_error, angle_error):
    ik = activate(BasinIK())
    original_solve = ik.solve

    def inaccurate_solve(*args):
        sol = original_solve(*args)
        sol.q[1] += 30. * position_error
        sol.q[3] += angle_error
        return sol

    ik.solve = inaccurate_solve
    with pytest.raises(IKError, match='No IK solution'):
        refined_cartesian_path(ik, np.zeros(7), [.02, 0., 0.], IDENTITY)
    assert len(ik.calls) == 4


def test_default_and_non_t1_delegation_preserve_exact_arguments_results_and_errors():
    sentinel = object()
    calls = []
    failure = ValueError('original method failure')

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        if kwargs.get('fail'):
            raise failure
        return sentinel

    ik = SimpleNamespace(cartesian_path=original, _recovery_deadline=None,
                         _search_deadline=refinement.perf_counter() + 1.)
    assert ik.cartesian_path('default') is sentinel
    before = vars(ik).copy()
    with install_t1_refinement(ik):
        assert ik.cartesian_path('raw', unusual='unchanged') is sentinel
        with pytest.raises(ValueError) as failed:
            ik.cartesian_path(fail=True)
        assert failed.value is failure
    assert vars(ik) == before
    assert calls == [(('default',), {}), (('raw',), {'unusual': 'unchanged'}),
                     ((), {'fail': True})]


def test_expired_t1_does_not_fall_back_to_original():
    calls = []
    ik = SimpleNamespace(cartesian_path=lambda *a, **k: calls.append((a, k)),
                         _recovery_deadline=0.)
    with install_t1_refinement(ik), pytest.raises(IKError, match='time budget'):
        ik.cartesian_path(np.zeros(7), [.02, 0., 0.], IDENTITY)
    assert calls == []


def test_installation_nested_and_exceptional_exit_restores_instance_and_class():
    ik = BasinIK()
    before = vars(ik).copy()
    original = ik.cartesian_path
    class_original = RobotIK.cartesian_path
    with pytest.raises(RuntimeError, match='exit'):
        with install_t1_refinement(ik):
            outer = ik.cartesian_path
            with install_t1_refinement(ik):
                assert ik.cartesian_path != outer
            assert ik.cartesian_path is outer
            raise RuntimeError('exit')
    assert vars(ik) == before
    assert ik.cartesian_path == original
    assert RobotIK.cartesian_path is class_original


def test_real_recovery_context_retains_deadline_and_state():
    ik = BasinIK(basin=.35)
    assert ik._recovery_deadline is None
    with install_t1_refinement(ik), ik.recovery_search(.5):
        deadline = ik._recovery_deadline
        result = ik.cartesian_path(np.zeros(7), [.02, 0., 0.], IDENTITY)
        assert ik._recovery_deadline == deadline
        assert len(result) == 2
    assert ik._recovery_deadline is None
    assert 'cartesian_path' not in vars(ik)


@pytest.fixture(scope='module')
def panda_ik():
    # Robot/gripper XML only: no scene, rendering context, env.step or mj_step.
    from robosuite.models.robots import Panda
    from robosuite.models.grippers import gripper_factory
    arm = Panda(idn=0)
    gripper = gripper_factory('PandaGripper', idn=0)
    arm.add_gripper(gripper)
    return RobotIK(arm.get_xml(), arm.joints, gripper.important_sites['grip_site'])


@pytest.mark.parametrize('offset', [
    [.02, -.01, .01, .02, -.02, .01, -.01],
    [-.02, .01, -.01, -.02, .02, -.01, .01],
])
def test_robot_only_panda_strict_fk_on_unchanged_path(panda_ik, offset):
    ik = panda_ik
    seed = np.array([0., -.5, 0., -2., 0., 1.5, .7])
    p0, r0 = ik.fk(seed)
    p1, r1 = ik.fk(seed + offset)
    start_r, goal_r = Rotation.from_matrix(r0), Rotation.from_matrix(r1)
    orientation_path = Slerp([0., 1.], Rotation.from_quat([
        start_r.as_quat(), goal_r.as_quat()]))
    count = max(1, math.ceil(np.linalg.norm(p1 - p0) / .002),
                math.ceil((goal_r * start_r.inv()).magnitude() / .02))
    original_solve = ik.solve
    with install_t1_refinement(ik), ik.recovery_search(2.):
        assert ik.solve == original_solve
        solutions = ik.cartesian_path(seed, p1, goal_r.as_quat(),
                                      spacing_m=.002, angle_step_rad=.02)
    assert len(solutions) == count
    previous = seed
    for i, sol in enumerate(solutions, 1):
        t = i / count
        p, r = ik.fk(sol.q)
        assert np.linalg.norm(p - (p0 + t * (p1 - p0))) < .0005
        assert (Rotation.from_matrix(r) * orientation_path(t).inv()).magnitude() < math.radians(.5)
        assert np.max(np.abs(sol.q - previous)) <= .4
        assert np.all(sol.q >= ik.limits[:, 0])
        assert np.all(sol.q <= ik.limits[:, 1])
        previous = sol.q
    assert ik._recovery_deadline is None
    assert 'cartesian_path' not in vars(ik)
