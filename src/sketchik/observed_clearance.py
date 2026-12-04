"""Robot geometry against observed RGB-D surfaces, with no task-object oracle.

Convex robot hulls and sampled observed surfaces provide a conservative local
filter. Unknown surfaces and continuous swept-volume guarantees are absent.
"""
from __future__ import annotations

from copy import copy
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from .scene_cloud import frame_points


def _depth_residual(frame, points):
    """Measured minus predicted depth at the projection of each world point."""
    transform = frame['world_from_camera']
    local = (points - transform[:3, 3]) @ transform[:3, :3]
    projected = local @ frame['K'].T
    indices = np.flatnonzero(local[:, 2] > .04)
    uv = np.rint(projected[indices, :2] / projected[indices, 2, None]).astype(int)
    depth = frame['depth_m']
    inside = np.all((uv >= 0) & (uv < depth.shape[::-1]), axis=1)
    x, y = uv[inside].T
    indices = indices[inside]
    measured = depth[y, x]
    valid = np.isfinite(measured) & (measured > 0.)
    residual = np.full(len(points), np.nan)
    residual[indices[valid]] = measured[valid] - local[indices[valid], 2]
    return residual


def visible_reference_support(points, frames, tolerance_m=.012, *, non_robot_mask=None):
    """Compare only currently testable front surfaces, not all historical views."""
    tested=np.zeros(len(points),bool);supported=np.zeros(len(points),bool);reports=[]
    for frame in frames:
        depth=frame['depth_m'];height,width=depth.shape;transform=frame['world_from_camera']
        local=(points-transform[:3,3])@transform[:3,:3]
        projected=local@frame['K'].T
        valid=np.isfinite(local).all(axis=1)&(local[:,2]>.04)
        ids=np.flatnonzero(valid)
        uv=np.rint(projected[ids,:2]/projected[ids,2,None]).astype(int)
        inside=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
        ids,uv=ids[inside],uv[inside]
        z=local[ids,2];pixels=uv[:,1]*width+uv[:,0]
        front=np.full(height*width,np.inf);np.minimum.at(front,pixels,z)
        measured=depth[uv[:,1],uv[:,0]]
        # Hidden backs, unknown depth and nearer foreground occluders are not failures.
        known_front=(z<=front[pixels]+.004)&np.isfinite(measured)&(measured>0)
        eligible=known_front&(measured>=z-tolerance_m)
        agree=eligible&(np.abs(measured-z)<=tolerance_m)
        robot_depth_points = 0
        if non_robot_mask is not None and np.any(agree):
            # At similar depths, an arm or finger could look like support for
            # the held surface. Identify the measured hit at the actual pixel.
            slots = np.flatnonzero(agree)
            pixel_rays = np.column_stack((uv[slots], np.ones(len(slots)))) @ np.linalg.inv(frame['K']).T
            hits = (pixel_rays * measured[slots, None]) @ transform[:3, :3].T + transform[:3, 3]
            robot = slots[~non_robot_mask(hits)]
            robot_depth_points = len(robot)
            eligible[robot] = False
            agree[robot] = False
        tested[ids[eligible]]=True;supported[ids[agree]]=True
        reports.append({'camera':frame.get('camera'),'source_step':frame.get('step'),
            'testable_points':int(eligible.sum()),'supported_points':int(agree.sum()),
            'foreground_occluded_points':int((known_front & (measured<z-tolerance_m)).sum()),
            'near_reference_robot_depth_points':robot_depth_points})
    count=int(tested.sum());ratio=float(supported[tested].mean()) if count>=25 else None
    return {'method':'current_depth_with_self_and_foreground_occlusion',
        'testable_points':count,'supported_points':int((supported&tested).sum()),
        'support_fraction':ratio,'status':'insufficient_visibility' if ratio is None else
            ('supported' if ratio>=.25 else 'contradicted'),
        'depth_tolerance_m':tolerance_m,'min_testable_points':25,'min_support_fraction':.25,
        'is_grasp_or_identity_probability':False,'cameras':reports}


def _halfspace_block_inside(points, equations, margin):
    return np.all(points @ equations[:, :3].T + equations[:, 3] <= margin, axis=1)


def _convex_mesh_inside(local, equations, margin):
    """Check all hull planes with bounded point-by-plane temporaries."""
    inside = np.ones(len(local), dtype=bool)
    for start in range(0, len(local), 4096):
        end = min(start + 4096, len(local))
        active = np.arange(start, end)
        for face_start in range(0, len(equations), 64):
            if not len(active):
                break
            passes = _halfspace_block_inside(local[active], equations[face_start:face_start + 64], margin)
            inside[active[~passes]] = False
            active = active[passes]
    return inside


class ObservedClearance:
    def __init__(self, ik, *, margin_m=.012):
        self.ik, self.margin_m = ik, margin_m
        self.shapes = []
        m = ik.model
        for index in range(m.ngeom):
            kind = int(m.geom_type[index])
            shape = {'index': index, 'kind': kind, 'size': np.asarray(m.geom_size[index]).copy(),
                     'collision': bool(m.geom_contype[index] or m.geom_conaffinity[index])}
            if kind == 7:
                mesh = int(m.geom_dataid[index])
                start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
                vertices = m.mesh_vert[start:start+count].copy()
                shape.update(equations=ConvexHull(vertices).equations,
                             radius=float(np.max(np.linalg.norm(vertices, axis=1))))
            elif kind == 6:
                shape['radius'] = float(np.linalg.norm(shape['size']))
            elif kind in (2, 3, 4, 5):
                shape['radius'] = float(np.linalg.norm(shape['size']))
            else:
                continue
            self.shapes.append(shape)
        # Fixed base and fixture cannot acquire new collisions during arm motion.
        moving_roots = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] in (2, 3)}
        self.moving_bodies = set()
        for body in range(m.nbody):
            ancestor = body
            while ancestor:
                if ancestor in moving_roots:
                    self.moving_bodies.add(body)
                    break
                ancestor = int(m.body_parentid[ancestor])
        self.tree = None
        self.points = np.empty((0, 3))
        self.colors = np.empty((0,3),np.uint8)
        self.carried_rgb = None
        self.source_reports = []
        self.source_frames = []
        self.carried_local = None
        self._carried_search = None
        self._matched_carried = None
        self._reset_carried_proxy()

    def _reset_carried_proxy(self, reason='no_current_carried_surfaces'):
        self.carried_proxy=None
        self.carried_proxy_info={'available':False,'status':'unavailable','reason':reason,
            'kind':'conservative_convex_hull_of_observed_carried_points',
            'coordinate_frame':'eef_tool','length_unit':'m',
            'fills_concavities_and_hollow_interiors':True,'true_object_shape':False,
            'hidden_surface_reconstruction':False,'rigid_attachment_verified':False}

    def _build_carried_proxy(self):
        self._reset_carried_proxy('insufficient_or_degenerate_observed_carried_points')
        points=np.asarray(self.carried_local,dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or not np.isfinite(points).all():return
        if np.linalg.matrix_rank(points-points[0])<3:return
        try:hull=ConvexHull(points)
        except QhullError:return
        low,high=points.min(axis=0),points.max(axis=0)
        centre=(low+high)/2
        self.carried_proxy={'equations':hull.equations.copy(),'centre':centre,
                            'radius':float(np.linalg.norm(high-low)/2)}
        self.carried_proxy_info.update(available=True,status='available',reason=None,
            observed_points=len(points),vertices=len(hull.vertices),obstacle_point_rejection_threshold=3)

    def set_state(self, state):
        m, d = self.ik.model, self.ik.data
        for name, value in zip(state.get('finger_joint_names', []), state.get('finger_joint_positions', [])):
            d.qpos[m.joint(name).qposadr[0]] = value
        self.ik.fk(state['q'])

    def inside(self, shape, points, margin):
        index, d = shape['index'], self.ik.data
        local = (points-d.geom_xpos[index]) @ d.geom_xmat[index].reshape(3, 3)
        kind, size = shape['kind'], shape['size']
        if kind == 7:
            equations = shape['equations']
            return _convex_mesh_inside(local, equations, margin)
        if kind == 6:
            return np.all(np.abs(local) <= size+margin, axis=1)
        if kind == 2:
            return np.linalg.norm(local, axis=1) <= size[0]+margin
        if kind == 5:
            return (np.linalg.norm(local[:, :2], axis=1) <= size[0]+margin) & (abs(local[:, 2]) <= size[1]+margin)
        if kind == 3:
            local[:, 2] -= np.clip(local[:, 2], -size[1], size[1])
            return np.linalg.norm(local, axis=1) <= size[0]+margin
        return np.sum((local/(size+margin))**2, axis=1) <= 1

    def add_frame(self, frame, state):
        if frame['step'] != state['step']:
            raise ValueError('Obstacle cloud and source robot pose must share a physical step')
        self.source_frames.append({key:frame[key] for key in
            ('depth_m','world_from_camera','K','camera','step')})
        xyz, rgb, pixels = frame_points(frame)
        # Derived checking grid only; every native RGB-D/XYZ remains saved.
        stride = {(256, 256): 1, (512, 512): 2}.get(np.asarray(frame['depth_m']).shape, 4)
        grid=(pixels[:, 0] % stride == 0) & (pixels[:, 1] % stride == 0)
        xyz,rgb=xyz[grid],rgb[grid]
        self.set_state(state)
        tree = cKDTree(xyz)
        removed = np.zeros(len(xyz), bool)
        for shape in self.shapes:
            indices = np.asarray(tree.query_ball_point(self.ik.data.geom_xpos[shape['index']], shape['radius']+.02), int)
            if len(indices):
                removed[indices[self.inside(shape, xyz[indices], .02)]] = True
        self.points = np.concatenate([self.points, xyz[~removed]])
        self.colors = np.concatenate([self.colors,rgb[~removed]])
        self.source_reports.append({'camera': frame['camera'], 'source_step': frame['step'],
                                    'sampled_points': len(xyz), 'robot_points_removed': int(removed.sum()),
                                    'pixel_stride': stride})

    def non_robot_mask(self, points, state, margin=.012):
        """Remove only known robot surfaces at the source frame's robot pose."""
        self.set_state(state)
        tree = cKDTree(points)
        keep = np.ones(len(points), bool)
        for shape in self.shapes:
            indices = np.asarray(tree.query_ball_point(self.ik.data.geom_xpos[shape['index']], shape['radius']+margin), int)
            if len(indices): keep[indices[self.inside(shape, points[indices], margin)]] = False
        return keep

    def build(self):
        keys = np.floor(self.points/.004).astype(np.int32)
        # Stable XYZ order preserves the first observed sample (including its color) per voxel.
        order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
        ordered = keys[order]
        first_in_voxel = np.ones(len(order), dtype=bool)
        first_in_voxel[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
        indices = order[first_in_voxel]
        self.colors = self.colors[indices] if self.colors is not None and len(self.colors)==len(self.points) else None
        self.points = self.points[indices]
        self.tree = cKDTree(self.points)
        return {'obstacle_points': len(self.points), 'margin_m': self.margin_m,
                'sources': self.source_reports, 'sampling': 'native pixel stride recorded per source, then 4mm voxel',
                'hidden_obstacles_checked': False, 'robot_geometry': 'robot-only known convex hulls/primitives'}

    def separate_carried_surfaces(self, state, reference_local=None, reference_step=None,
                                 *, preserve_reference=False, reference_rgb=None):
        """Isolate observed surfaces next to the hand after A reports holding.

        This is a connected visible component, not semantic segmentation or a
        certified complete object. Its attachment is only a rigid hypothesis.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        self.carried_local=None
        self.carried_rgb=None
        self._matched_carried = None
        self._reset_carried_proxy()
        self.set_state(state)
        origin, rotation=self.ik.fk(state['q'])
        if preserve_reference and reference_local is not None:
            # Keep the same observed shape in EEF coordinates. Current matches
            # test the rigid hypothesis; occlusion must not redefine its centre
            # or bottom. This applies to partial post-slip observations as well
            # as the initial scan, and never certifies attachment or hidden shape.
            reference=np.asarray(reference_local,dtype=float)
            if reference.ndim!=2 or reference.shape[1]!=3 or len(reference)<25 or not np.isfinite(reference).all():
                raise ValueError('Invalid rigid carry reference')
            expected=reference@rotation.T+origin
            sample=expected[::max(1,len(expected)//4000)]
            support=float(np.mean(self.tree.query(sample, distance_upper_bound=.012)[0]<.012))
            matched=cKDTree(expected).query(self.points, distance_upper_bound=.012)[0]<.012
            frames=getattr(self,'source_frames',[])
            visible=visible_reference_support(expected,frames,
                non_robot_mask=lambda hits: self.non_robot_mask(hits, state, margin=.001)) if frames else None
            rejected=(visible['status']=='contradicted' if visible is not None else
                support<.25 or np.count_nonzero(matched)<25)
            if rejected:
                return {'reference_available':False,'method':'rigid_reference_prediction',
                    'reason':'Current depth contradicts the retained rigid reference',
                    'reference_visible_fraction':support,'visible_support':visible,
                    'rigid_attachment_verified':False}
            self.carried_local=reference.copy()
            self.carried_rgb=None if reference_rgb is None else np.asarray(reference_rgb).copy()
            self._build_carried_proxy()
            remove=matched if visible is None or visible['status']=='supported' else np.zeros(len(matched),bool)
            if visible is not None and visible['status'] == 'supported':
                self._matched_carried = (self.points[remove], None if self.colors is None else self.colors[remove])
            self.points=self.points[~remove]
            if self.colors is not None:self.colors=self.colors[~remove]
            self.tree=cKDTree(self.points)
            return {'reference_available':True,'method':'rigid_reference_prediction',
                'source_step':state['step'],'reference_step':reference_step,
                'reference_visible_fraction':support,'observed_points':int(matched.sum()),
                'visible_support':visible,
                'predicted_points':len(reference),'complete_object_dimensions_known':False,
                'rigid_attachment_verified':False,'geometry_status':
                    'unverified_due_to_visibility' if visible is not None and visible['status']=='insufficient_visibility'
                    else 'observed_reference_predicted_by_eef',
                'observed_bounds_in_eef_tool_m':[reference.min(axis=0).tolist(),reference.max(axis=0).tolist()],
                'carried_volume_proxy':self.carried_proxy_info}
        distance,nearest=self.tree.query(origin)
        if not len(self.points) or (distance>.08 and reference_local is None):
            return {'isolated':False,'reference_available':False,
                'source_step':state['step'],'reference_step':reference_step,
                'geometry_status':'no_current_carried_surfaces',
                'reason':'No observed carried surface near EEF; absent surfaces alone do not certify an empty hand',
                'nearest_surface_distance_m':float(distance) if np.isfinite(distance) else None,
                'rigid_attachment_verified':False,'carried_volume_proxy':self.carried_proxy_info}
        # A previously associated surface may lie farther than 8 cm from the
        # EEF origin. Check its actual rigid prediction before applying the
        # origin-neighbour heuristic used to discover a new component.
        pairs=self.tree.query_pairs(.009,output_type='ndarray')
        graph=coo_matrix((np.ones(len(pairs),np.uint8),(pairs[:,0],pairs[:,1])),shape=(len(self.points),len(self.points)))
        _,labels=connected_components(graph,directed=False)
        selected=labels==labels[nearest]
        points=self.points[selected]
        isolated=len(points)>=25 and np.max(np.ptp(points,axis=0))<=.3
        method='connected_component'
        support_fraction=None
        associated_fragments=0
        if reference_local is not None:
            reference=np.asarray(reference_local)
            if len(reference)<25 or reference.ndim!=2 or reference.shape[1]!=3 or not np.isfinite(reference).all():
                raise ValueError('Invalid observed carried reference')
            expected=reference@rotation.T+origin
            distances,_=cKDTree(expected).query(self.points)
            matched=distances<.012
            source_distances,_=self.tree.query(expected)
            support_fraction=float(np.mean(source_distances<.012))
            if np.count_nonzero(matched)<25 or support_fraction<.25:
                return {'isolated':False,'reference_available':False,
                    'reason':'Observed surfaces do not support the previous rigid carry hypothesis',
                    'reference_step':reference_step,'reference_visible_fraction':support_fraction,
                    'carried_volume_proxy':self.carried_proxy_info}
            # A large component can include the cup AND the nearby appliance.
            # In that case remove only currently observed points matching the
            # last clean measured carry surface, never the complete component.
            component_match=float(np.mean(matched[selected])) if isolated else 0.
            if not isolated or component_match<.25:
                selected=matched;points=self.points[selected]
                method='rigid_observed_match'
            else:
                # A valid reference can identify visible carried points split
                # from the main component by robot occlusion. Apply exactly
                # the same 12 mm measured-point match used by the connected
                # appliance fallback; unmatched points remain obstacles.
                detached=matched & ~selected
                associated_fragments=int(len(np.unique(labels[detached])))
                selected |= detached
                points=self.points[selected]
        elif not isolated:
            return {'isolated':False,'reference_available':False,
                'reason':'Near-hand surfaces are not an isolated small visible component',
                'carried_volume_proxy':self.carried_proxy_info}
        self.carried_local=(points-origin)@rotation
        self._build_carried_proxy()
        if self.colors is not None:
            self.carried_rgb=self.colors[selected]
            self.colors=self.colors[~selected]
        self.points=self.points[~selected]
        self.tree=cKDTree(self.points)
        return {'isolated':method=='connected_component','reference_available':True,
            'method':method,'reference_step':reference_step,
            'associated_reference_fragments':associated_fragments,
            'reference_visible_fraction':support_fraction,
            'source_step':state['step'],'observed_points':len(points),
            'observed_bounds_in_eef_tool_m':[self.carried_local.min(axis=0).tolist(),self.carried_local.max(axis=0).tolist()],
            'complete_object_dimensions_known':False,'rigid_attachment_verified':False,
            'carried_volume_proxy':self.carried_proxy_info,
            'meaning':'Current observed carry surfaces; a rigid match is an observation association hypothesis, not complete shape or attachment certification. No GT.'}

    def recheck_carried_geometry(self, state, history):
        """Reassociate current held samples without changing the retained grasp."""
        from .object_registration import refine
        from .perception import CAMERAS

        if self._matched_carried is None or self.carried_local is None:
            return None, {'status': 'no_supported_carry_reference'}
        views = {frame['camera']: frame for frame in self.source_frames if frame['step'] == state['step']}
        if set(views) != set(CAMERAS):
            return None, {'status': 'missing_current_independent_views'}
        if not history or any(prior['step'] >= state['step'] for prior, _ in history):
            return None, {'status': 'missing_earlier_depth_evidence'}
        front, wrist = (views[camera] for camera in CAMERAS)
        self.set_state(state)
        origin, rotation = self.ik.fk(state['q'])
        expected = self.carried_local @ rotation.T + origin
        matched, matched_colors = self._matched_carried
        wrist_only = ((np.abs(_depth_residual(wrist, matched)) <= 1.e-5)
                      & ~(np.abs(_depth_residual(front, matched)) <= 1.e-5))
        audit = {'fit_points': int(wrist_only.sum())}
        if audit['fit_points'] < 25:
            return None, {**audit, 'status': 'insufficient_wrist_samples'}
        turn, offset = refine(expected, matched[wrist_only], np.eye(3), np.zeros(3))
        shift = float(np.linalg.norm(origin @ turn.T + offset - origin))
        angle = float(np.rad2deg(Rotation.from_matrix(turn).magnitude()))
        audit.update(translation_m=shift, rotation_deg=angle)
        if shift > .010 or angle > 8.:
            return None, {**audit, 'status': 'fit_outside_bounds'}
        aligned = expected @ turn.T + offset
        before, after = [], []
        for view in (front, wrist):
            for cloud, reports in ((expected, before), (aligned, after)):
                result = visible_reference_support(cloud, (view,),
                    non_robot_mask=lambda hits: self.non_robot_mask(hits, state, margin=.001))
                reports.append(result['support_fraction'])
        audit.update(depth_support_before=dict(zip(CAMERAS, before)), depth_support_after=dict(zip(CAMERAS, after)))
        if (any(value is None or value < .80 for value in after)
                or any(old is not None and new + .05 < old for old, new in zip(before, after))):
            return None, {**audit, 'status': 'independent_depth_does_not_support_fit'}
        tree = cKDTree(aligned)
        restored = tree.query(matched, distance_upper_bound=.012)[0] >= .012
        candidate = copy(self)
        candidate.points = np.concatenate([self.points, matched[restored]])
        candidate.colors = None if self.colors is None else np.concatenate(
            [self.colors, matched_colors[restored]])
        candidate.tree = cKDTree(candidate.points)
        candidate.carried_local = (aligned - origin) @ rotation
        candidate._build_carried_proxy()
        if candidate.carried_proxy is None:
            return None, {**audit, 'status': 'held_volume_unavailable'}
        candidate._matched_carried = matched[~restored], None if matched_colors is None else matched_colors[~restored]
        reviewed, association = candidate.review_carried_samples(state, history)
        return reviewed if reviewed is not None else candidate, {
            **audit, 'status': 'independent_depth_supports_fit', 'carry_association': association,
            'new_held_samples': association.get('reassociated_samples', 0),
            'restored_obstacle_samples': int(restored.sum()), 'history_steps': [prior['step'] for prior, _ in history]}

    def review_carried_samples(self, state, history):
        """Reassociate only near-surface hits observed moving with the same closed grasp."""
        from .perception import CAMERAS

        audit = {'status': 'carry_history_unavailable', 'source_step': state['step']}
        views = {frame['camera']: frame for frame in self.source_frames if frame['step'] == state['step']}
        if (state['gripper_command'] != 1. or set(views) != set(CAMERAS)
                or self._matched_carried is None or self.carried_proxy is None or len(history) < 2):
            return None, audit
        front, wrist = (views[camera] for camera in CAMERAS)
        origin, rotation = self.ik.fk(state['q'])
        prior_surface = cKDTree(self.carried_local @ rotation.T + origin)
        nearby = np.flatnonzero(prior_surface.query(self.points, distance_upper_bound=.018)[0] < .018)
        points = self.points[nearby]
        local = (points - origin) @ rotation
        allowed = (_convex_mesh_inside(local, self.carried_proxy['equations'], 0.)
                   & (np.abs(_depth_residual(wrist, points)) <= .001)
                   & ~(_depth_residual(front, points) > .008))
        nearby, points, local = nearby[allowed], points[allowed], local[allowed]
        fixed = np.zeros(len(points), dtype=bool)
        followed = np.zeros_like(fixed)
        matches = []
        try:
            for prior, frames in history:
                if prior['step'] >= state['step'] or prior['gripper_command'] != 1.:
                    continue
                if {frame['camera']: frame['step'] for frame in frames} != dict.fromkeys(CAMERAS, prior['step']):
                    continue
                prior_views = {frame['camera']: frame for frame in frames}
                fixed |= np.logical_or.reduce([np.abs(_depth_residual(frame, points)) <= .003 for frame in frames])
                prior_rotation = Rotation.from_quat(prior['quaternion_xyzw']).as_matrix()
                there = local @ prior_rotation.T + prior['position']
                supported = ((np.abs(_depth_residual(prior_views[CAMERAS[1]], there)) <= .004)
                             & ~(_depth_residual(prior_views[CAMERAS[0]], there) > .008)
                             & (np.linalg.norm(there - points, axis=1) >= .030)
                             & self.non_robot_mask(there, prior, margin=.008))
                for previous_xyz, previous_support in matches:
                    followed |= (supported & previous_support
                                 & (np.linalg.norm(there - previous_xyz, axis=1) >= .030))
                matches.append((there, supported))
        finally:
            self.set_state(state)
        matched = nearby[followed & ~fixed]
        audit.update(status='no_confirmed_carried_samples',
                     prior_measured_world_hits=int(np.count_nonzero(fixed)),
                     candidate_samples=len(nearby), history_steps=[prior['step'] for prior, _ in history])
        if not len(matched):
            return None, audit
        keep = np.ones(len(self.points), dtype=bool)
        keep[matched] = False
        revised = copy(self)
        revised.points = self.points[keep]
        revised.tree = cKDTree(revised.points)
        old_held, old_colors = self._matched_carried
        if self.colors is not None:
            revised.colors = self.colors[keep]
            old_colors = None if old_colors is None else np.vstack((old_colors, self.colors[matched]))
        revised._matched_carried = (np.vstack((old_held, self.points[matched])), old_colors)
        audit.update(status='same_grasp_motion_supported', reassociated_samples=len(matched))
        return revised, audit

    def trajectory_overlap_evidence(self, source_state, trajectory, *, max_samples=16, budget_s=.050):
        """Bounded diagnostics for the exact sampled commands, without a motion decision."""
        start = perf_counter()
        if (self.tree is None or not len(self.points) or not self.source_reports
                or any(report['source_step'] != source_state['step'] for report in self.source_reports)):
            return {'status': 'current_observed_scene_unavailable'}
        # Index 0 uses the real entrance pose. Subsequent indices address the
        # sealed command array, including the last command if budget permits.
        indices = np.unique(np.linspace(0, len(trajectory), min(max_samples, len(trajectory) + 1), dtype=int))
        model, data = self.ik.model, self.ik.data
        arm_bodies = set(model.jnt_bodyid[np.isin(model.jnt_qposadr, self.ik.q_index)])
        shapes = [(shape, int(model.geom_bodyid[shape['index']])) for shape in self.shapes if shape['collision']
                  and int(model.geom_bodyid[shape['index']]) in self.moving_bodies]
        reports, tested = {}, []
        qpos = data.qpos.copy()
        try:
            self.set_state(source_state)
            for index in indices:
                if perf_counter() - start >= budget_s:
                    break
                if index:
                    self.ik.fk(trajectory[index - 1])
                for shape, body in shapes:
                    location = data.geom_xpos[shape['index']]
                    radius = sum(shape['size'][:2]) if shape['kind'] == 3 else shape['radius']
                    neighbors = np.asarray(self.tree.query_ball_point(location, radius), dtype=int)
                    if len(neighbors) < 3:
                        continue
                    hits = self.points[neighbors[self.inside(shape, self.points[neighbors], 0.)]]
                    if len(hits) < 3:
                        continue
                    name = model.body(body).name
                    report = reports.setdefault(name, {'part': name, 'first_sample_index': int(index),
                        'part_role': 'arm' if body in arm_bodies else 'tool',
                        'observed_point_world_m': hits[0].tolist(), 'observed_voxels': len(hits)})
                    if index and index == len(trajectory):
                        report['endpoint_observed_point_world_m'] = hits[0].tolist()
                tested.append(int(index))
        finally:
            data.qpos[:] = qpos
            self.ik.fk(qpos[self.ik.q_index])
        return {'status': 'sampled' if len(tested) == len(indices) else 'time_budget_reached',
            'sample_indices': tested, 'command_count': len(trajectory),
            'endpoint_sampled': bool(len(trajectory) and tested and tested[-1] == len(trajectory)),
            'scene_sources': self.source_reports, 'parts_with_overlap': list(reports.values()),
            'wall_s': perf_counter() - start,
            'scope': 'Overlap with currently observed surface voxels at sampled robot poses only. '
                     'Unseen areas, between-sample motion and physical contact are unknown.'}

    def _nearest_carried_contacts(self, carried, obstacles, tree, origin, rotation):
        radius_m = .002
        local = self.carried_local
        if len(local) < 1024:
            distances, indices = tree.query(carried, distance_upper_bound=radius_m)
            hits = np.flatnonzero(distances < radius_m)
            return hits, indices[hits], distances[hits]

        cache = self._carried_search
        if cache is None or cache[0] is not local:
            center = (local.min(axis=0) + local.max(axis=0)) / 2
            extent = float(np.linalg.norm(local - center, axis=1).max())
            cache = self._carried_search = (local, cKDTree(local), center, extent)
        _, index, center, extent = cache

        # Leave round-off room when transforming the preliminary query into tool coordinates.
        prefilter_radius = radius_m + 1e-10
        nearby = tree.query_ball_point(origin + rotation @ center, extent + prefilter_radius)
        if not nearby:
            return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0)
        local_obstacles = (obstacles[nearby] - origin) @ rotation
        matches = index.query_ball_point(local_obstacles, prefilter_radius, return_sorted=False)
        candidates = np.unique(np.fromiter((point for neighbors in matches for point in neighbors), dtype=int))
        # Obtain the original nearest-index order and exact world distance for the witnesses.
        distances, indices = tree.query(carried[candidates], distance_upper_bound=radius_m)
        hit = distances < radius_m
        return candidates[hit], indices[hit], distances[hit]

    def check_q(self, q, *, support_contact=None, describe_carried_proxy=False):
        if self.tree is None: raise ValueError('Obstacle grid not built')
        origin, rotation = self.ik.fk(q)
        for shape in self.shapes:
            if not shape['collision'] or int(self.ik.model.geom_bodyid[shape['index']]) not in self.moving_bodies:
                continue
            radius = sum(shape['size'][:2]) if shape['kind'] == 3 else shape['radius']
            indices = np.asarray(self.tree.query_ball_point(self.ik.data.geom_xpos[shape['index']],
                                                           radius+self.margin_m), int)
            if len(indices):
                occupied = indices[self.inside(shape, self.points[indices], self.margin_m)]
                if len(occupied) >= 3:
                    witnesses = self.points[occupied[:3]]
                    separation = self.witness_separation_direction(shape, witnesses)
                    return {'observed_clearance_passed': False, 'robot_geom_id': shape['index'],
                            'robot_geom_name': self.ik.model.geom(shape['index']).name,
                            'observed_points_in_expanded_robot': int(len(occupied)),
                            'example_world_xyz_m': witnesses.tolist(),
                            **({'separation_direction_world': separation.tolist()}
                               if separation is not None else {}), **self._carried_check_summary()}
        return self.check_carried_pose(origin, rotation, support_contact=support_contact,
                                       describe_carried_proxy=describe_carried_proxy)

    def _carried_check_summary(self):
        return {'carried_volume_proxy_checked': False,
                'carried_volume_proxy': getattr(self, 'carried_proxy_info',
                    {'available': False, 'status': 'unavailable', 'reason': 'not_built'})}

    def check_carried_pose(self, origin, rotation, *, support_contact=None, describe_carried_proxy=False):
        """Screen the held volume at a Cartesian pose before spending an IK solve."""
        proxy_check = self._carried_check_summary()
        if describe_carried_proxy and support_contact is not None:
            raise ValueError('Proxy point indices require the unfiltered scene')
        if self.carried_local is not None:
            carried=self.carried_local@rotation.T+origin
            obstacles, tree = self.points, self.tree
            if support_contact and support_contact['contact_expected']:
                foot_low, foot_high = np.asarray(support_contact['footprint_xy_world_m'])
                z_low, z_high = support_contact['support_z_range_m']
                low, high = carried.min(axis=0), carried.max(axis=0)
                centre = (low + high) / 2
                close_to_target = np.linalg.norm(centre[:2] - (foot_low + foot_high) / 2) <= .008
                if close_to_target and z_high - .002 <= low[2] <= z_high + .006:
                    nearby = self.tree.query_ball_point(centre, np.linalg.norm(high - low) / 2 + .003)
                    obstacles = self.points[nearby]
                    under_object = np.all((obstacles[:, :2] >= np.maximum(low[:2], foot_low) - .001)
                        & (obstacles[:, :2] <= np.minimum(high[:2], foot_high) + .001), axis=1)
                    polygon = support_contact.get('support_polygon_world_xy_halfspaces')
                    if polygon is not None:
                        planes = np.asarray(polygon)
                        under_object &= np.all(obstacles[:, :2] @ planes[:, :2].T + planes[:, 2] <= .001, axis=1)
                    on_support = (obstacles[:, 2] >= z_low - .001) & (obstacles[:, 2] <= z_high + .001)
                    obstacles = obstacles[~(under_object & on_support)]
                    tree = cKDTree(obstacles)
            near, nearest, distances = self._nearest_carried_contacts(carried, obstacles, tree, origin, rotation)
            _, independent = np.unique(nearest, return_index=True)
            if len(independent) >= 3:
                witnesses = np.sort(independent)[:3]
                return {'observed_clearance_passed':False,'carried_observed_surface_near_obstacle':True,
                    'near_points':len(near),
                    'independent_obstacle_points':len(independent),
                    'near_point_distance_threshold_m':.002,
                    'near_point_witnesses':[{
                        'predicted_carried_world_xyz_m':carried[index].tolist(),
                        'observed_obstacle_world_xyz_m':obstacles[obstacle].tolist(),
                        'distance_m':float(distance)} for index, obstacle, distance in
                        zip(near[witnesses], nearest[witnesses], distances[witnesses])],
                    'complete_shape_checked':False,'rigid_attachment_verified':False,**proxy_check}
            proxy=getattr(self,'carried_proxy',None)
            if proxy is not None:
                proxy_check['carried_volume_proxy_checked']=True
                if describe_carried_proxy:
                    proxy_check['carried_proxy_occupancy'] = {}
                centre=origin+rotation@proxy['centre']
                indices=np.asarray(tree.query_ball_point(centre,proxy['radius']),int)
                if len(indices):
                    # Transform obstacles into the CURRENT tool frame. The
                    # hull fills cavities (e.g. a cup interior); it is a
                    # conservative checking proxy, not observed true volume.
                    local=(obstacles[indices]-origin)@rotation
                    equations=proxy['equations']
                    inside=_convex_mesh_inside(local, equations, 0.)
                    occupied=indices[inside]
                    if describe_carried_proxy and len(occupied):
                        if len(occupied) > 256:
                            proxy_check['carried_proxy_occupancy'] = None
                        else:
                            depth = -np.max(local[inside] @ equations[:, :3].T + equations[:, 3], axis=1)
                            proxy_check['carried_proxy_occupancy'] = dict(zip(occupied.tolist(), depth.tolist()))
                    if len(occupied)>=3:
                        return {'observed_clearance_passed':False,'carried_convex_proxy_contains_obstacle':True,
                            'observed_points_inside_carried_proxy':int(len(occupied)),
                            'obstacle_point_rejection_threshold':3,
                            'example_world_xyz_m':obstacles[occupied[:3]].tolist(),
                            'complete_shape_checked':False,'rigid_attachment_verified':False,**proxy_check}
        return {'observed_clearance_passed': True,**proxy_check}

    def witness_separation_direction(self, shape, witnesses):
        """Translate the robot face away from nearby obstacle points."""
        index, data = shape['index'], self.ik.data
        rotation = data.geom_xmat[index].reshape(3, 3)
        local = (witnesses - data.geom_xpos[index]) @ rotation
        if shape['kind'] == 7:
            planes = shape['equations']
            faces = np.argmax(local @ planes[:, :3].T + planes[:, 3], axis=1)
            normals = planes[faces, :3]
        elif shape['kind'] == 6:
            axes = np.argmax(np.abs(local) - shape['size'], axis=1)
            signs = np.sign(local[np.arange(len(axes)), axes])
            normals = np.eye(3)[axes] * signs[:, None]
        else:
            return None
        average = normals.mean(axis=0)
        length = np.linalg.norm(average)
        if length < .95 or np.min(normals @ (average / length)) < .95:
            return None
        return -(average / length) @ rotation.T

    def check_path(self, start, solutions):
        previous = np.asarray(start)
        checks = 0
        for solution in solutions:
            q = np.asarray(solution.q)
            count = max(1, int(np.ceil(np.max(abs(q-previous))/.015)))
            for alpha in np.linspace(0, 1, count+1)[1:]:
                result = self.check_q(previous+alpha*(q-previous))
                checks += 1
                if not result['observed_clearance_passed']:
                    return {**result, 'checked_configurations': checks, 'continuous_collision_certified': False}
            previous = q
        return {'observed_clearance_passed': True, 'checked_configurations': checks,
                'continuous_collision_certified': False,
                'carried_volume_proxy_checked':bool(checks and self.carried_local is not None and
                    getattr(self,'carried_proxy',None) is not None),
                'carried_volume_proxy':getattr(self,'carried_proxy_info',{'available':False,'status':'unavailable','reason':'not_built'})}

    def visibility(self, camera, K, points, width=1024, height=1024):
        # Z-buffer of known observed surfaces; unknown occluders remain unknown.
        def project(xyz):
            local = (xyz-camera[:3, 3]) @ camera[:3, :3]
            screen = local @ K.T
            uv = screen[:, :2]/np.maximum(screen[:, 2:3], 1e-8)
            uv = np.floor(uv/4).astype(int)
            valid = (local[:, 2] > .04) & (uv[:, 0] >= 0) & (uv[:, 0] < width//4) & (uv[:, 1] >= 0) & (uv[:, 1] < height//4)
            return local[:, 2], uv, valid
        depth, uv, valid = project(self.points)
        zbuffer = np.full((height//4, width//4), np.inf)
        np.minimum.at(zbuffer, (uv[valid, 1], uv[valid, 0]), depth[valid])
        depth, uv, valid = project(points)
        visible = np.zeros(len(points), bool)
        visible[valid] = depth[valid] <= zbuffer[uv[valid, 1], uv[valid, 0]]+.025
        return float(np.mean(visible)) if len(points) else 0.

    def plan(self, state, candidate):
        """Try the direct IK path, then one scene-derived raised detour.

        Every candidate path is checked against the observed grid before any
        dispatch. This is a bounded local search, not complete motion planning.
        """
        self.set_state(state)
        endpoint = self.ik.solve(candidate['position'], candidate['quaternion_xyzw'], state['q'])
        check = self.check_q(endpoint.q)
        if not check['observed_clearance_passed']:
            raise ValueError('Endpoint intersects observed surface: '+str(check))
        direct = {'position': candidate['position'], 'quaternion_xyzw': candidate['quaternion_xyzw']}
        p0, p1 = np.asarray(state['position']), np.asarray(candidate['position'])
        corridor = np.all((self.points[:, :2] >= np.minimum(p0[:2], p1[:2])-.15) &
                          (self.points[:, :2] <= np.maximum(p0[:2], p1[:2])+.15), axis=1)
        obstacle_top = float(self.points[corridor, 2].max()) if corridor.any() else max(p0[2], p1[2])
        raised = max(p0[2], p1[2], obstacle_top+.16)
        variants = [[direct]]
        if raised < max(p0[2], p1[2])+.4:
            variants.append([
                {'position': [*p0[:2], raised], 'quaternion_xyzw': state['quaternion_xyzw']},
                {'position': [*p1[:2], raised], 'quaternion_xyzw': candidate['quaternion_xyzw']}, direct])
        failures = []
        for waypoints in variants:
            q = np.asarray(state['q'])
            paths, total_checks = [], 0
            try:
                for waypoint in waypoints:
                    path = self.ik.cartesian_path(q, waypoint['position'], waypoint['quaternion_xyzw'])
                    check = self.check_path(q, path)
                    total_checks += check['checked_configurations']
                    if not check['observed_clearance_passed']:
                        raise ValueError('Path intersects observed surface: '+str(check))
                    paths.extend(path); q = path[-1].q
                return {'waypoints': waypoints, 'checked_configurations': total_checks,
                        'observed_clearance_passed': True, 'continuous_collision_certified': False,
                        'carried_volume_proxy_checked':bool(self.carried_local is not None and
                            getattr(self,'carried_proxy',None) is not None),
                        'carried_volume_proxy':getattr(self,'carried_proxy_info',{'available':False,'status':'unavailable','reason':'not_built'}),
                        'route': 'direct' if len(waypoints) == 1 else 'scene_derived_raised_detour',
                        'earlier_path_rejections': failures}
            except Exception as exc:
                if not isinstance(exc, ValueError) and type(exc).__name__ != 'IKError': raise
                failures.append(str(exc))
        raise ValueError('No checked local route: '+str(failures))
