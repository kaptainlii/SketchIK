"""One straight, authorized push, monitored using an observed moving plane."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

MAX_TRAVEL_M = .25
POSITION_TOLERANCE_M = .005
OFFSET_TOLERANCE_M = .004
CHECK_TRAVEL_M = .012
CHECK_STEPS = 32
MIN_SURFACE_PROGRESS_M = .003
MAX_SEAT_TOLERANCE_M = .020
MAX_INTERNAL_SEGMENT_M = .040
ALIGNMENT_PATCH_KEYS = ('outward_normal_world', 'initial_outer_patch_world_m', 'initial_reference_patch_world_m')


def recoverable_push_stop(report):
    if report.get('status')in('surface_stalled','travel_limit','motion_stalled','ik_path_unavailable'):return True
    departure=report.get('departure',{})
    violations=set(departure.get('violations',[]))
    # A changed hand pose can be recontacted under the same object-effect goal.
    # Gripper changes or exceeded travel are not another motion authorization.
    return (report.get('status')=='departed_authorized_push'and bool(violations)
        and violations<={'rotation_error','lateral_error'}
        and departure.get('actual_stop_checkpoint',{}).get('signed_offset_m')is not None)


def motion_failed(result):
    push = result.get('linear_push')
    if push:
        return push['status'] not in ('target_reached', 'episode_ended')
    seat = result.get('linear_push_seating')
    if seat and seat.get('status') == 'measured_contact_progress':
        return False
    if result.get('verified_landing_at_stop'):
        return False
    return result.get('converged') is False


def validate_push_waypoint(step, waypoints):
    if step.get('allow_local_detour') or step.get('endpoint_slack') or len(waypoints) != 1:
        raise ValueError('linear_push requires one straight waypoint with no local detour or endpoint slack')
    point = waypoints[0]
    if (point['anchor']['kind'] != 'current_eef' or point['reference'] != 'eef'
            or point['offset_frame'] != 'world' or point['orientation'] != 'preserve'):
        raise ValueError('linear_push requires current_eef, reference=eef, world offset and preserved orientation')
    travel = float(np.linalg.norm(point['offset_m']))
    if not 0 < travel <= MAX_TRAVEL_M:
        raise ValueError(f'linear_push travel must be greater than zero and at most {MAX_TRAVEL_M} m')
    if not math.isfinite(step['linear_push']['target_offset_m']):
        raise ValueError('linear_push target_offset_m must be finite')


def validate_push_seating(action, preceding):
    if 'seat_tolerance_m' not in action['linear_push']:
        return
    if (not preceding or preceding['primitive'] != 'move' or 'linear_push' in preceding
            or preceding['target_id'] != action['target_id']
            or preceding.get('reference_target_id', preceding['target_id']) != action['target_id']):
        raise ValueError('seat_tolerance_m needs an immediately preceding contact move on the same target')
    point = preceding['selection']['waypoints'][-1]
    if (point['anchor']['kind'] not in ('image_point', 'cloud_point')
            or point['reference'] not in ('pad_midpoint', 'pad_0', 'pad_1')):
        raise ValueError('The preceding contact pose must align the pads with an observed target point')


class LinearPush:
    def __init__(self, state, waypoint, policy, measure):
        self.offset = np.asarray(waypoint['offset_m'], dtype=float)
        self.travel = float(np.linalg.norm(self.offset))
        self.axis = self.offset / self.travel
        self.origin = np.asarray(state['position'])
        self.orientation = Rotation.from_quat(state['quaternion_xyzw'])
        self.gripper_command = state['gripper_command']
        self.measure = measure
        self.target = policy['target_offset_m']
        self.index = policy['relation_index']
        self.checkpoints = []
        first = self._relation(state)
        if first is None:
            raise ValueError('linear_push needs a current measured alignment relation at entry')
        normal = np.asarray(first['outward_normal_world'])
        if np.dot(normal, -self.axis) < math.cos(math.radians(10.)):
            raise ValueError('linear_push must point opposite the selected outward normal, within 10 degrees')
        self.first = self.previous = first['signed_offset_m']
        self.entry_relation = first
        self.seat_tolerance = policy.get('seat_tolerance_m')
        self.last_step = state['step']
        self.last_travel = 0.
        self.initial_contact_travel = 0.
        self.initial_approach = True
        self.checkpoints.append(self._checkpoint(state, 0., first))

    def set_entry_hand_geometry(self, geometry):
        """Estimate where the real pads first reach the observed moving plane."""
        relation = self.entry_relation
        if (not geometry or geometry.get('source_step') != self.last_step
                or not relation.get('supporting_view_offsets_m')):
            return
        centre = relation.get('initial_outer_patch_world_m')
        offset = relation.get('initial_signed_offset_m')
        if centre is None or offset is None:
            return
        bounds = np.asarray([pad['bounds_in_eef_tool_m'] for finger in geometry.get('fingers', ())
                             for pad in finger.get('pads', ()) if pad is not None])
        if bounds.shape != (2, 2, 3) or not np.isfinite(bounds).all():
            return
        normal = np.asarray(relation['outward_normal_world'])
        tool_normal = self.orientation.inv().apply(normal)
        nearest_pads = np.where(tool_normal < 0, bounds[:, 1], bounds[:, 0]) @ tool_normal
        moving_plane = np.asarray(centre) @ normal + self.first - offset
        distance = (self.origin @ normal + min(nearest_pads) - moving_plane) / (-self.axis @ normal)
        self.initial_contact_travel = float(np.clip(distance, 0., self.travel))

    def goal_pose(self):
        """First bounded IK segment; the measured object goal owns completion.

        The progress-reference panel need not be the contact surface. In
        particular its distance from the pads cannot stand in for handle relief.
        """
        travel = min(self.travel,MAX_INTERNAL_SEGMENT_M)
        return {'position': (self.origin+self.axis*travel).tolist(),
                'quaternion_xyzw': self.orientation.as_quat().tolist()}

    def next_goal(self, state):
        travel=float((np.asarray(state['position'])-self.origin)@self.axis)
        if travel>=self.travel-POSITION_TOLERANCE_M:return None
        target=min(self.travel,travel+MAX_INTERNAL_SEGMENT_M)
        return {'position':(self.origin+self.axis*target).tolist(),
                'quaternion_xyzw':self.orientation.as_quat().tolist()}

    def measured_contact_progress(self, state):
        relation=self._relation(state)
        if relation is None or any(relation.get(k)!=self.entry_relation.get(k)for k in ALIGNMENT_PATCH_KEYS):return None
        progress=self.first-relation['signed_offset_m']
        travel=float((np.asarray(state['position'])-self.origin)@self.axis)
        if (state['gripper_command']!=self.gripper_command
                or not MIN_SURFACE_PROGRESS_M<=progress<=travel+OFFSET_TOLERANCE_M):return None
        return {'measured_surface_progress_m':progress,'actual_axial_travel_m':travel,
                'current_relation':relation}

    def measured_goal(self, state):
        """Recheck the SAME moving/fixed patches, independently of EEF residual."""
        relation = self._relation(state)
        if relation is None or any(relation.get(k) != self.entry_relation.get(k)
                                   for k in ALIGNMENT_PATCH_KEYS):
            return None
        return relation if relation['signed_offset_m'] <= self.target else None

    def remaining_waypoint(self, state, *, used_axial_travel_m=0.):
        remaining = self.travel-used_axial_travel_m
        if remaining <= POSITION_TOLERANCE_M:
            raise ValueError('The original push travel budget is exhausted')
        return {'anchor': {'kind': 'current_eef'}, 'reference': 'eef',
                'offset_frame': 'world', 'orientation': 'preserve',
                'offset_m': (self.axis*remaining).tolist()}

    def _relation(self, state):
        measured = self.measure(state)
        relations = (measured or {}).get('relations', [])
        if not measured or measured.get('source_step') != state['step'] or self.index >= len(relations):
            return None
        relation = relations[self.index]
        offset = relation.get('signed_offset_m')
        if relation.get('status') != 'measured' or offset is None or not math.isfinite(offset):
            return None
        return {**relation, 'observation_id': measured.get('observation_id')}

    @staticmethod
    def _checkpoint(state, travel, relation):
        tracked = relation.get('supporting_tracked_planes_m') if relation else None
        return {'source_step': state['step'], 'actual_axial_travel_m': travel,
            'signed_offset_m': relation['signed_offset_m'] if relation else None,
            'observation_id': relation['observation_id'] if relation else None,
            **({'supporting_tracked_planes_m': tracked} if tracked else {})}

    def report(self, status):
        return {'status': status, 'relation_index': self.index, 'target_offset_m': self.target,
            'max_commanded_travel_m': self.travel, 'checkpoints': self.checkpoints.copy(),
                **({'estimated_entry_pad_travel_m': self.initial_contact_travel} if self.initial_contact_travel else {}),
            'task_success_certified': False}

    def at_entry(self):
        if self.first <= self.target:
            return self.report('target_reached')
        return None

    def seating_evidence(self, state, goal):
        """A stopped approach has made measured progress on the authorized plane."""
        if self.seat_tolerance is None or state['step'] <= self.last_step or (
                state['gripper_command'] != self.gripper_command):
            return None
        position = np.asarray(state['position'])
        error = float(np.linalg.norm(position - goal['position']))
        angle = Rotation.from_quat(state['quaternion_xyzw']).inv() * Rotation.from_quat(goal['quaternion_xyzw'])
        if error > self.seat_tolerance or angle.magnitude() > math.radians(3.):
            return None
        relation = self._relation(state)
        baseline = self.entry_relation
        if relation is None or any(relation.get(k) is None or baseline.get(k) != relation[k]
                                   for k in ALIGNMENT_PATCH_KEYS):
            return None
        progress = self.first - relation['signed_offset_m']
        axial = float((position - self.origin) @ self.axis)
        if (self.first <= self.target
                or relation['signed_offset_m'] < self.target - OFFSET_TOLERANCE_M
                or not MIN_SURFACE_PROGRESS_M <= progress <= axial + OFFSET_TOLERANCE_M):
            return None
        before = baseline.get('supporting_view_offsets_m', {})
        after = relation.get('supporting_view_offsets_m', {})
        agreeing = [camera for camera in sorted(before.keys() & after.keys())
                    if before[camera] - after[camera] >= MIN_SURFACE_PROGRESS_M
                    and abs(before[camera] - after[camera] - progress) <= OFFSET_TOLERANCE_M]
        pairs = []
        if not agreeing:
            before_planes = baseline.get('supporting_split_view_planes_m', {})
            after_planes = relation.get('supporting_split_view_planes_m', {})
            before_fixed, after_fixed = before_planes.get('fixed', {}), after_planes.get('fixed', {})
            before_moving, after_moving = before_planes.get('moving', {}), after_planes.get('moving', {})
            for fixed in sorted(before_fixed.keys() & after_fixed.keys()):
                if abs(before_fixed[fixed] - after_fixed[fixed]) > OFFSET_TOLERANCE_M:
                    continue
                for moving in sorted(before_moving.keys() & after_moving.keys()):
                    if moving == fixed:
                        continue
                    moving_progress = before_moving[moving] - after_moving[moving]
                    if (MIN_SURFACE_PROGRESS_M <= moving_progress <= axial + OFFSET_TOLERANCE_M
                            and abs(moving_progress - progress) <= OFFSET_TOLERANCE_M):
                        pairs.append({'moving': moving, 'fixed': fixed})
        before_track = baseline.get('supporting_tracked_planes_m')
        after_track = relation.get('supporting_tracked_planes_m')
        tracked_camera = None
        if before_track and after_track and before_track['camera'] == after_track['camera']:
            moving_progress = before_track['moving'] - after_track['moving']
            if (abs(before_track['fixed'] - after_track['fixed']) <= OFFSET_TOLERANCE_M
                    and MIN_SURFACE_PROGRESS_M <= moving_progress <= axial + OFFSET_TOLERANCE_M):
                tracked_camera = after_track['camera']
        if not (agreeing or pairs or tracked_camera):
            return None
        return {'status': 'measured_contact_progress', 'relation_index': self.index,
                'source_step': state['step'], 'start_observation_id': baseline['observation_id'],
                'actual_observation_id': relation['observation_id'], 'supporting_cameras': agreeing,
                **({'supporting_split_view_pairs': pairs} if pairs else {}),
                **({'supporting_tracked_camera': tracked_camera} if tracked_camera else {}),
                'initial_offset_m': self.first, 'actual_offset_m': relation['signed_offset_m'],
                'measured_inward_progress_m': progress, 'actual_axial_travel_m': axial,
                'position_error_m': error, 'rotation_error_rad': float(angle.magnitude())}

    def check(self, state, *, final=False, checkpoint=False):
        delta = np.asarray(state['position']) - self.origin
        travel = float(delta @ self.axis)
        lateral_error = float(np.linalg.norm(delta - travel * self.axis))
        rotation_error = float((self.orientation.inv() * Rotation.from_quat(state['quaternion_xyzw'])).magnitude())
        rotation_tolerance = math.radians(3.)
        limits = {'gripper_command_changed': state['gripper_command'] != self.gripper_command,
                  'rotation_error': rotation_error > rotation_tolerance,
                  'lateral_error': lateral_error > POSITION_TOLERANCE_M,
                  'axial_travel': travel < -POSITION_TOLERANCE_M or travel > self.travel + POSITION_TOLERANCE_M}
        violations = [name for name, exceeded in limits.items() if exceeded]
        if violations:
            actual = self._relation(state)
            if actual and any(actual.get(key) != self.entry_relation.get(key) for key in ALIGNMENT_PATCH_KEYS):
                actual = None
            return {**self.report('departed_authorized_push'), 'departure': {
                'violations': violations, 'lateral_error_m': lateral_error,
                'rotation_error_rad': rotation_error, 'position_tolerance_m': POSITION_TOLERANCE_M,
                'rotation_tolerance_rad': rotation_tolerance,
                'actual_axial_travel_m': travel, 'axial_travel_since_last_checkpoint_m': travel - self.last_travel,
                'actual_stop_checkpoint': self._checkpoint(state, travel, actual)}}
        limit_reached = final or travel >= self.travel
        if (not checkpoint and not limit_reached and travel - self.last_travel < CHECK_TRAVEL_M
                and state['step'] - self.last_step < CHECK_STEPS):
            return None
        if state['step'] == self.last_step:
            return self.report('travel_limit') if limit_reached else None
        relation = self._relation(state)
        self.checkpoints.append(self._checkpoint(state, travel, relation))
        if relation is None:
            return self.report('alignment_unavailable')
        if any(relation.get(key) != self.entry_relation.get(key) for key in ALIGNMENT_PATCH_KEYS):
            return self.report('alignment_relation_changed')
        offset = relation['signed_offset_m']
        progress = self.previous - offset
        hand_travel = max(0., travel - self.last_travel)
        if progress > hand_travel + OFFSET_TOLERANCE_M:
            return {**self.report('surface_progress_inconsistent'),
                'progress_check': {'measured_surface_progress_m': progress,
                    'actual_axial_travel_m': hand_travel, 'measurement_tolerance_m': OFFSET_TOLERANCE_M}}
        if offset <= self.target:
            return self.report('target_reached')
        if progress < MIN_SURFACE_PROGRESS_M:
            if (self.initial_approach and not limit_reached and travel < self.initial_contact_travel
                    and hand_travel >= MIN_SURFACE_PROGRESS_M and progress >= -OFFSET_TOLERANCE_M):
                self.checkpoints[-1]['approach_before_estimated_contact'] = True
                self.last_step, self.last_travel = state['step'], travel
                return None
            return self.report('surface_stalled')
        self.initial_approach = False
        self.previous, self.last_step, self.last_travel = offset, state['step'], travel
        return self.report('travel_limit') if limit_reached else None
