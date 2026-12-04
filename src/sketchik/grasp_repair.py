"""Observed geometry preview for the last two waypoints before an intended close."""
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_contact import _pad_zone
from .kinematics import IKError, joint_trajectory, rotation_from_directions
from .transit_repair import _check_route, _compile_candidate


GRASP_PAIR_BUDGET_S = 3.5


def validate_grasp_move(action, following):
    points = action['selection']['waypoints']
    if (action.get('allow_local_detour') is not True or 'linear_push' in action
            or len(points) < 2 or not following
            or following['primitive'] != 'set_gripper' or following['selection']['command'] != 'close'
            or following['target_id'] != action['target_id']
            or action.get('reference_target_id', action['target_id']) != action['target_id']):
        raise ValueError('grasp_pose_slack needs an authorized move followed by the same target close')
    lead, final = points[-2:]
    if (lead['anchor'] != final['anchor'] or final['anchor']['kind'] != 'cloud_point'
            or final['anchor'].get('group_id', 0) <= 0
            or any(point['reference'] != 'pad_midpoint' or point['offset_frame'] != 'world'
                   for point in (lead, final))
            or (isinstance(final['orientation'], dict) and 'rpy_delta_tool_rad' in final['orientation'])):
        raise ValueError('grasp_pose_slack needs two pad_midpoint waypoints on the same grouped cloud pixel, '
                         'with world offsets and a final absolute orientation or preserve')
    if any(item['waypoint_index'] == len(points) - 1 for item in action.get('endpoint_slack', [])):
        raise ValueError('Use only grasp_pose_slack to authorize changes to the final grasp waypoint')


class GraspPreview:
    def __init__(self, clearance, packet, audit, views, final, slack):
        self.clearance = clearance
        self.final = final
        self.slack = slack
        self.anchor = np.asarray(audit['anchor_world_xyz_m'])
        self.nominal_midpoint = self.anchor + final['offset_m']
        geometry = packet.get('robot_gripper_geometry') or {}
        self.zone = _pad_zone(geometry)
        self.pad = np.asarray(geometry.get('pad_midpoint_in_eef_tool_m', []))
        self.roll_axis = None
        self.locked_followup = None
        if slack.get('allow_closing_axis_roll') is True:
            centres = np.asarray(geometry.get('pad_centres_in_eef_tool_m', []))
            if centres.shape == (2, 3) and np.isfinite(centres).all():
                axis = centres[1] - centres[0]
                if np.linalg.norm(axis) > .001:
                    self.roll_axis = axis / np.linalg.norm(axis)
        self.points = self._current_group_points(audit, views)

    def _current_group_points(self, audit, views):
        """Use current samples corroborated by the exact selected cloud group."""
        view = next((item for item in views if item['view_id'] == audit.get('cloud_view_id')), {})
        identity = self.final['anchor'].get('group_id')
        if (self.clearance is None or self.clearance.tree is None or self.zone is None
                or self.pad.shape != (3,) or not view.get('point_group_ids_file')
                or audit.get('cloud_group_id') != identity):
            return np.empty((0, 3))
        with np.load(view['point_group_ids_file']) as groups, np.load(view['cloud_file']) as cloud:
            points = cloud['world_xyz_m'][groups['point_group_ids'] == identity]
        radius = np.linalg.norm(np.max(np.abs(np.asarray(self.zone) - self.pad), axis=0)) + .006
        points = points[np.linalg.norm(points - self.nominal_midpoint, axis=1) <= radius]
        distance, indices = self.clearance.tree.query(points, distance_upper_bound=.004)
        return self.clearance.points[np.unique(indices[np.isfinite(distance)])]

    def nominal_pose(self, quaternion):
        orientation = self.final['orientation']
        if orientation == 'preserve':
            rotation = Rotation.from_quat(quaternion)
        elif 'rpy_world_rad' in orientation:
            rotation = Rotation.from_euler('xyz', orientation['rpy_world_rad'])
        else:
            rotation = Rotation.from_quat(rotation_from_directions(
                orientation['finger_direction'], orientation['closing_axis']))
        return self._pose(rotation, np.zeros(3))

    def _pose(self, rotation, world_shift):
        return {'position': (self.nominal_midpoint + world_shift - rotation.apply(self.pad)).tolist(),
                'quaternion_xyzw': rotation.as_quat().tolist()}

    def adjusted_pose(self, nominal, adjustment):
        rotation = Rotation.from_quat(nominal['quaternion_xyzw'])
        if 'closing_axis_roll_deg' in adjustment:
            angle = adjustment['closing_axis_roll_deg']
            if (self.roll_axis is None or self.slack.get('allow_closing_axis_roll') is not True
                    or set(adjustment) != {'closing_axis_roll_deg'} or not np.isfinite(angle) or abs(angle) > 30):
                raise ValueError('Invalid paired closing-axis roll')
            return self._pose(rotation * Rotation.from_rotvec(self.roll_axis * np.deg2rad(angle)), np.zeros(3))
        rotvec = adjustment['tool_rotvec_rad']
        shift = np.asarray(adjustment['pad_delta_world_m'])
        if (np.linalg.norm(shift) > self.slack['max_position_m'] + 1e-9
                or np.linalg.norm(rotvec) > np.deg2rad(self.slack.get('max_rotation_deg', 0.)) + 1e-9):
            raise ValueError('Paired grasp adjustment exceeds the authorized bounds')
        return self._pose(rotation * Rotation.from_rotvec(rotvec), shift)

    def contact_nominal(self, bound, follow):
        if 'closing_axis_roll_deg' in follow['adjustment']:
            # preserve at a rolled pregrasp already contains the turn. Rebuild from its original reference.
            return self.nominal_pose(follow['unturned_quaternion_xyzw'])
        return bound

    def try_paired_roll(self, executor, state, motion, lead, deadline):
        """Rotate about each pad midpoint, then check both legs. Return only the first artifact."""
        ik = self.clearance.ik
        original = Rotation.from_quat(lead['quaternion_xyzw'])
        centre = np.asarray(lead['position']) + original.apply(self.pad)
        nominal = self.nominal_pose(lead['quaternion_xyzw'])
        seed = motion['planned']['joint_target_final'] if motion else state['q']
        if motion is not None and perf_counter() < deadline:
            try:
                with ik.limit_search(max(.001, min(.4, deadline - perf_counter()))):
                    seed = ik.cartesian_path(seed, nominal['position'], nominal['quaternion_xyzw'])[-1].q
            except IKError:
                pass  # The pregrasp solution remains a valid numerical starting point.
        attempts = []
        postponed = []
        def candidates():
            for size in (8, 15, 22, 30):
                for angle in (size, -size):
                    if perf_counter() >= deadline:
                        return
                    adjustment = {'closing_axis_roll_deg': angle}
                    contact = self.adjusted_pose(nominal, adjustment)
                    if self.assess_pose(nominal, contact) is None:
                        continue
                    turn = original * Rotation.from_rotvec(self.roll_axis * np.deg2rad(angle))
                    goal = {'position': (centre - turn.apply(self.pad)).tolist(),
                            'quaternion_xyzw': turn.as_quat().tolist()}
                    item = (goal, adjustment)
                    # A fast endpoint probe only sets search order. It cannot approve or rule out a route.
                    q = seed
                    for probe in (contact, goal):
                        try:
                            with ik.limit_search(max(.001, min(.085, deadline - perf_counter()))):
                                q = ik.solve(probe['position'], probe['quaternion_xyzw'], q).q
                        except IKError:
                            break
                        if not self.clearance.check_q(q)['observed_clearance_passed']:
                            break
                    else:
                        yield item
                        continue
                    postponed.append(item)
            yield from postponed

        for goal, adjustment in candidates():
            if perf_counter() >= deadline:
                break
            cmd, result = _compile_candidate(executor, state, motion, [], goal, deadline, 0)
            if cmd is not None:
                result = _check_route(self.clearance, cmd, deadline, all_commands=True)
            attempts.append({'adjustment': adjustment, 'approach': result})
            if result['status'] != 'no_overlap_at_samples':
                continue
            follow = self.preview(cmd, deadline, nominal=nominal, fixed_adjustment=adjustment)
            attempts[-1]['contact'] = follow['status']
            if follow['status'] == 'supported':
                return cmd, follow, attempts
        return None, None, attempts

    def _in_gap(self, points, pose):
        low, high = self.zone
        local = Rotation.from_quat(pose['quaternion_xyzw']).inv().apply(points - pose['position'])
        return np.all((local >= low) & (local <= high), axis=1)

    def assess_pose(self, nominal, actual):
        if self.zone is None or not len(self.points):
            return None
        # Support must come from the same observed patch in both poses.
        count = int(np.count_nonzero(self._in_gap(self.points, nominal) & self._in_gap(self.points, actual)))
        return count if count >= 3 else None

    def assess_configuration(self, nominal, q):
        origin, orientation = self.clearance.ik.fk(q)
        return self.assess_pose(nominal, {'position': origin,
            'quaternion_xyzw': Rotation.from_matrix(orientation).as_quat()})

    def _adjustments(self, nominal):
        shift = self.slack['max_position_m']
        angle = np.deg2rad(self.slack.get('max_rotation_deg', 0.))
        rotation = Rotation.from_quat(nominal['quaternion_xyzw'])
        yield {'pad_delta_world_m': [0.] * 3, 'tool_rotvec_rad': [0.] * 3}
        for scale in (.5, 1.):
            paired = []
            for axis in np.eye(3):
                for sign in (1., -1.):
                    offset = (sign * scale * shift * rotation.apply(axis)).tolist()
                    turn = (sign * scale * angle * axis).tolist()
                    if angle:
                        yield {'pad_delta_world_m': [0.] * 3, 'tool_rotvec_rad': turn}
                    if shift:
                        yield {'pad_delta_world_m': offset, 'tool_rotvec_rad': [0.] * 3}
                    if shift and angle:
                        paired.append({'pad_delta_world_m': offset, 'tool_rotvec_rad': turn})
            yield from paired

    def _alternative_poses(self, nominal, excluded_pose=None):
        for adjustment in self._adjustments(nominal):
            pose = self.adjusted_pose(nominal, adjustment)
            if excluded_pose is not None:
                relative = Rotation.from_quat(pose['quaternion_xyzw']).inv() * Rotation.from_quat(
                    excluded_pose['quaternion_xyzw'])
                if relative.magnitude() < .001 and np.linalg.norm(
                        np.asarray(pose['position']) - excluded_pose['position']) < .001:
                    continue
            yield adjustment, pose

    def recompile_contact(self, executor, state, motion, selected, nominal, deadline):
        """Find and check a different sealed command sequence at the real pre-grasp pose."""
        attempts = []
        if self.zone is None or len(self.points) < 3:
            return None, attempts
        for adjustment, pose in self._alternative_poses(nominal, selected):
            if perf_counter() >= deadline:
                break
            if self.assess_pose(nominal, pose) is None:
                continue
            candidate, outcome = _compile_candidate(executor, state, motion, [], pose, deadline, 0)
            if candidate is not None:
                count = self.assess_configuration(nominal, candidate['planned']['joint_target_final'])
                if count is None:
                    outcome = {'status': 'solved_grasp_patch_outside_gap'}
                else:
                    outcome = _check_route(self.clearance, candidate, deadline, all_commands=True)
                    outcome['shared_gap_samples'] = count
            attempts.append({**outcome, 'adjustment': adjustment, 'goal': pose})
            if outcome['status'] == 'no_overlap_at_samples':
                return candidate, attempts
        return None, attempts

    def preview(self, motion, deadline, *, nominal=None, excluded_pose=None, fixed_adjustment=None):
        """Counterfactual second leg. Only the first leg may be dispatched."""
        if self.zone is None or not len(self.points):
            return {'status': 'grasp_patch_unobserved', 'attempts': []}
        deadline = min(deadline, perf_counter() + 2.4)
        ik = self.clearance.ik
        q = motion['planned']['joint_target_final']
        if nominal is None:
            _, orientation = ik.fk(q)
            nominal = self.nominal_pose(Rotation.from_matrix(orientation).as_quat())
        locked = getattr(self, 'locked_followup', None)
        if locked is not None:
            nominal = self.contact_nominal(nominal, locked)
            fixed_adjustment = locked['adjustment']
        attempts = []
        options = ([(fixed_adjustment, self.adjusted_pose(nominal, fixed_adjustment))] if fixed_adjustment
                   else self._alternative_poses(nominal, excluded_pose))
        for index, (adjustment, pose) in enumerate(options):
            if perf_counter() >= deadline:
                return {'status': 'time_budget', 'attempts': attempts}
            if self.assess_pose(nominal, pose) is None:
                attempts.append({'status': 'grasp_patch_outside_gap', **adjustment})
                continue
            try:
                search_window = 1.8 if index == 0 and excluded_pose is None else .40
                with ik.limit_search(timeout_s=max(.001, min(search_window, deadline - perf_counter()))):
                    solutions = ik.cartesian_path(q, pose['position'], pose['quaternion_xyzw'])
            except IKError as exc:
                attempts.append({'status': 'ik_unavailable', 'reason': str(exc), **adjustment})
                continue
            count = self.assess_configuration(nominal, solutions[-1].q)
            if count is None:
                attempts.append({'status': 'solved_grasp_patch_outside_gap', **adjustment})
                continue
            trajectory = joint_trajectory(q, [solution.q for solution in solutions])
            route = _check_route(self.clearance, {'source_state': {'q': q}, 'trajectory': trajectory}, deadline,
                                 all_commands=fixed_adjustment is not None)
            attempts.append({**route, **adjustment})
            if route['status'] == 'no_overlap_at_samples':
                return {'status': 'supported', 'adjustment': adjustment, 'shared_gap_samples': count,
                        **({'unturned_quaternion_xyzw': nominal['quaternion_xyzw']} if fixed_adjustment else {}),
                        'anchor_world_xyz_m': self.anchor.tolist(), 'attempts': attempts}
        return {'status': 'no_supported_grasp_pose', 'attempts': attempts}
