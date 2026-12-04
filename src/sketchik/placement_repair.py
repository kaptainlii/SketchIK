"""Observed support and release evidence used by the local detour planner."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from .carry_reference import active_reference


def placement_context(stage, index, hub, *, visible_hold):
    """Use the existing support binding and following release as placement intent."""
    steps = stage['plan']['steps']
    locations = stage['locations']
    if (index + 1 >= len(steps)
            or locations[index]['semantic_step_index'] == locations[index + 1]['semantic_step_index']):
        return None
    step, following = steps[index:index + 2]
    selection = stage['selections'][index]
    if (following['primitive'] != 'set_gripper' or following.get('command') != 'open'
            or step.get('target_id') is None or following.get('target_id') != step['target_id']):
        return None
    # A generic transport before release cannot authorize moving the release point
    # until the original sketch identifies a measured support.
    has_support = (selection.get('reference') == 'held_bottom'
        and selection['anchor']['kind'] in ('cloud_point', 'image_point')
        and step.get('reference_target_id') not in (None, step['target_id']))
    reference = _held_identity(hub, step['target_id']) if has_support and visible_hold else None
    release_steps = stage['selections'][index + 1].get('steps', 15)
    if getattr(hub.executor, 'settle_gripper', False):
        release_steps = max(12, release_steps)
    return {'target_id': step['target_id'], 'reference': reference, 'release_steps': release_steps}


def _held_identity(hub, target_id):
    reference = active_reference(hub)
    if reference is None or reference['object_id'] != target_id:
        return None
    return [reference[key] for key in ('reference_id', 'grasp_epoch', 'relation_revision')]


def _support_coverage(xy, tree, centre, diagnostic, *, partial_contact=False):
    distances, indices = tree.query(xy)
    supported = distances <= .009
    centre_distance = np.min(np.linalg.norm(xy[supported] - centre, axis=1), initial=np.inf)
    furthest_distance = float(distances.max())
    if diagnostic is not None:
        diagnostic.update(status='incomplete_support_coverage', footprint_sample_count=len(xy),
            supported_sample_count=int(supported.sum()), furthest_support_distance_m=furthest_distance,
            closest_supported_probe_to_centre_m=float(centre_distance) if np.isfinite(centre_distance) else None)
    if supported.mean() < .70 or centre_distance > .012 or (not partial_contact and furthest_distance > .018):
        return None
    return indices[supported]


def _footprint_hull(xy):
    if len(xy) >= 3:
        try:
            return ConvexHull(xy)
        except QhullError:
            pass
    return None


def bottom_probes(bottom_world):
    hull = _footprint_hull(bottom_world)
    if hull is None or hull.volume < .0001:
        return None
    low, high = bottom_world.min(0), bottom_world.max(0)
    axes_xy = [np.linspace(a, b, min(80, max(3, int(np.ceil((b-a)/.004)) + 1))) for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes_xy), axis=-1).reshape(-1, 2)
    inside = (grid @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-9).all(axis=1)
    probes = np.vstack((grid[inside], bottom_world[hull.vertices]))
    return probes, hull.equations


def _bottom_footprint(carried, body_hull):
    # A handle can overhang a support. Require a broad, observed bottom patch
    # before using it in place of the body's projection for support coverage.
    bottom = carried[carried[:, 2] <= carried[:, 2].min() + .005, :2]
    if len(np.unique(np.rint(bottom / .002), axis=0)) < 12:
        return None
    hull = _footprint_hull(bottom)
    if hull is None or not .5 * body_hull.volume <= hull.volume < .9 * body_hull.volume:
        return None
    return bottom[hull.vertices], hull.equations


def release_evidence(clearance, pose, support_anchor, max_gap, *, diagnostic=None, partial_contact=False,
                     support_samples=None):
    """Use measured support under the held footprint and reject visible intervening surfaces."""
    rotation = Rotation.from_quat(pose['quaternion_xyzw']).as_matrix()
    carried = clearance.carried_local @ rotation.T + pose['position']
    low, high = carried.min(axis=0), carried.max(axis=0)
    near = clearance.points[np.all((clearance.points[:, :2] >= low[:2] - .009)
        & (clearance.points[:, :2] <= high[:2] + .009), axis=1)]
    support = near if support_samples is None else support_samples
    band = support[abs(support[:, 2] - support_anchor[2]) <= .004]
    if diagnostic is not None:
        diagnostic.update(status='insufficient_support_samples', support_samples=len(band), max_release_gap_m=max_gap)
    if len(band) < 9:
        return None
    axes = [np.linspace(a, b, max(3, int(np.ceil((b - a) / .008)) + 1))
            for a, b in zip(low[:2], high[:2])]
    xy = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    tree = cKDTree(band[:, :2])
    centre = (low[:2] + high[:2]) / 2
    polygon = None
    body_hull = None
    if support_samples is not None:
        bottom = carried[carried[:, 2] <= low[2] + .008, :2]
        footprint = bottom_probes(bottom)
        if footprint is None:
            return None
        xy, polygon = footprint
        supported = _support_coverage(xy, tree, (bottom.min(0) + bottom.max(0)) / 2, diagnostic)
        if diagnostic is not None:
            diagnostic['footprint_basis'] = 'measured_bottom_on_selected_plane'
        if supported is None:
            return None
    else:
        supported = _support_coverage(xy, tree, centre, diagnostic)
    if supported is None:
        observed_xy = carried[:, :2]
        body_hull = _footprint_hull(observed_xy)
        if body_hull is None:
            return None
        polygon = body_hull.equations
        inside = np.all(xy @ polygon[:, :2].T + polygon[:, 2] <= 1e-9, axis=1)
        box_probes = xy
        xy = np.concatenate((box_probes[inside], observed_xy[body_hull.vertices]))
        if diagnostic is not None:
            diagnostic['footprint_basis'] = 'observed_xy_convex_hull'
        supported = _support_coverage(xy, tree, centre, diagnostic, partial_contact=partial_contact)
        if supported is None:
            bottom = _bottom_footprint(carried, body_hull)
            if bottom is None:
                return None
            vertices, polygon = bottom
            inside = np.all(box_probes @ polygon[:, :2].T + polygon[:, 2] <= 1e-9, axis=1)
            xy = np.concatenate((box_probes[inside], vertices))
            base_centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
            if diagnostic is not None:
                diagnostic['footprint_basis'] = 'observed_bottom_patch'
            supported = _support_coverage(xy, tree, base_centre, diagnostic, partial_contact=partial_contact)
            if supported is None:
                return None
    heights = band[supported, 2]
    min_gap, max_gap_observed = low[2] - heights.max(), low[2] - heights.min()
    if diagnostic is not None:
        diagnostic.update(status='outside_release_gap', release_gap_range_m=[float(min_gap), float(max_gap_observed)])
    if min_gap < -.002 or max_gap_observed > max_gap:
        return None
    between = near[(near[:, 2] > heights.max() + .004) & (near[:, 2] < low[2])
        & np.all((near[:, :2] >= low[:2]) & (near[:, :2] <= high[:2]), axis=1)]
    if len(between):
        if body_hull is None:
            body_hull = _footprint_hull(carried[:, :2])
        if body_hull is not None:
            # The narrow band below the held object is checked against its
            # measured XY outline, including overhangs and a 1 mm margin.
            planes = body_hull.equations
            in_footprint = np.all(between[:, :2] @ planes[:, :2].T + planes[:, 2] <= .001, axis=1)
            if diagnostic is not None:
                diagnostic.update(intervening_surface_box_points=len(between),
                                  intervening_surface_footprint_points=int(in_footprint.sum()))
            between = between[in_footprint]
    if len(between):
        if diagnostic is not None:
            diagnostic['status'] = 'intervening_surface'
        return None
    if diagnostic is not None:
        diagnostic['status'] = 'support_measured'
    return {'support_z_range_m': [float(heights.min()), float(heights.max())],
        'footprint_xy_world_m': [low[:2].tolist(), high[:2].tolist()],
        **({'support_polygon_world_xy_halfspaces': polygon.tolist()} if polygon is not None else {}),
        'carried_bottom_z_m': float(low[2]), 'release_gap_range_m': [float(min_gap), float(max_gap_observed)],
        'footprint_sample_count': len(xy), 'supported_sample_count': len(supported),
        'contact_expected': bool(min_gap <= .004)}


def displaced_landing_support(clearance, state, pose, anchor, offset, max_gap):
    """Resolve a lower support surface at the authored displaced landing."""
    if offset[2] >= -.004 or np.linalg.norm(offset[:2]) <= .009:
        return None
    from .placement_pair import has_current_dual_depth

    if not has_current_dual_depth(clearance, state) or clearance.carried_local is None:
        return None
    original = {}
    release_evidence(clearance, pose, anchor, max_gap, diagnostic=original)
    if original['status'] not in ('insufficient_support_samples', 'incomplete_support_coverage'):
        return None
    candidate = (np.asarray(anchor) + offset).tolist()
    measured = {}
    if release_evidence(clearance, pose, candidate, max_gap, diagnostic=measured) is None:
        return None
    return {'anchor': candidate, 'authored_anchor': anchor, 'source_step': state['step'],
            'original_support': original, 'displaced_support': measured}


def verify_release(hub, clearance, placement, *, views=(), observation_frames=None, diagnostic=None):
    if diagnostic is not None:
        diagnostic.update(source_step=hub.robot.steps, status='held_reference_unavailable')
    if placement['reference'] is None or placement['reference'] != _held_identity(hub, placement['target_id']):
        return None
    state = hub.robot.state()
    provenance = placement.get('pair_support') or placement.get('support_anchor_provenance')
    if provenance or placement.get('support_at_displaced_landing'):
        from .placement_pair import candidate_support, has_current_dual_depth
        if not has_current_dual_depth(clearance, state, observation_frames=(
                observation_frames if clearance is None else None)):
            if diagnostic is not None:
                diagnostic['status'] = 'current_dual_depth_unavailable'
            return None
    if diagnostic is not None:
        diagnostic['status'] = 'current_geometry_unavailable'
    if clearance is None or clearance.carried_local is None or clearance.carried_proxy is None:
        return None
    if not clearance.source_reports or any(frame['source_step'] != state['step']
                                           for frame in clearance.source_reports):
        return None
    if provenance:
        try:
            clearance, history = candidate_support(clearance, state, views, provenance)
        except (OSError, ValueError, KeyError):
            if diagnostic is not None:
                diagnostic['status'] = 'support_reference_unavailable'
            return None
        if diagnostic is not None:
            diagnostic['support_history'] = history
    selected_support = None
    if placement.get('measured_support'):
        from .placement_support_history import reobserved_offset_support
        measurement = placement['measured_support']
        owner, point = measurement['owner'], measurement['selected_point']
        view = next((v for v in views if v['view_id'] == point['cloud_view_id']), None)
        if view is None or hub.single_a_artifacts.owners.get(view['view_id']) != owner:
            return None
        since = hub.journal.data.get('objects', {}).get(owner, {}).get('invalidated_at_step') or 0
        try:
            selected_support = reobserved_offset_support(clearance, state, view, point, placement['anchor'], since)
        except (OSError, KeyError, ValueError):
            return None
    evidence = release_evidence(clearance, state, placement['anchor'], placement['max_release_gap_m'],
                                diagnostic=diagnostic, support_samples=selected_support)
    if evidence is None:
        return None
    clearance.set_state(state)
    result = clearance.check_q(state['q'], support_contact=evidence)
    if diagnostic is not None:
        diagnostic['status'] = 'supported_at_current_pose' if result['observed_clearance_passed'] else 'pose_overlap'
        if not result['observed_clearance_passed']:
            diagnostic['overlap_evidence'] = result
    return evidence if result['observed_clearance_passed'] else None


def stopped_at_verified_landing(stage, index, output, audit, clearance, diagnostic):
    """Recognize a settled placement against the goal of the motion actually dispatched."""
    from .placement_pair import _bottom_offset
    from .placement_support_history import _selected_observed_samples

    repair = audit.get('local_transit_detour') or {}
    placement = audit['placement_stop_review']
    release = repair.get('release_check') or {}
    proof = placement.get('support_anchor_provenance')
    history = diagnostic.get('support_history') or {}
    if repair.get('status') == 'repaired':
        artifact = repair.get('chosen_artifact_id')
        goal = repair.get('chosen_goal')
    elif repair.get('status') == 'no_overlap_at_samples':
        artifact = repair.get('original_artifact_id')
        goal = repair.get('original_goal')
    else:
        return None
    if (diagnostic.get('status') != 'supported_at_current_pose' or diagnostic.get('measured_destination_overlap')
            or not proof or history.get('view_id') != proof.get('cloud_view_id')
            or not history.get('samples_retained') or history.get('contradicted') != 0
            or not goal or not artifact or output.get('compiled_motion_id') != artifact
            or release.get('verify_opening') or not placement.get('reference')
            or any(placement.get(key) != release.get(key) for key in ('reference', 'target_id', 'anchor', 'max_release_gap_m'))):
        return None
    steps = stage['plan']['steps']
    conditions = stage.get('conditions', ())
    if (index + 1 >= len(conditions) or (conditions[index + 1] or {}).get('kind') != 'always'
            or index + 1 >= len(steps) or steps[index]['primitive'] != 'move'
            or stage['selections'][index]['reference'] != 'held_bottom'
            or steps[index + 1].get('primitive') != 'set_gripper' or steps[index + 1].get('command') != 'open'
            or steps[index].get('target_id') != placement['target_id']
            or steps[index + 1].get('target_id') != placement['target_id']):
        return None
    state = output['state']
    tracking = output.get('tracking') or {}
    window = tracking.get('recent_measured_window') or {}
    ranges = np.asarray(window.get('position_axis_ranges_m', ()))
    if (output.get('converged') is not False or output.get('stop_evidence') or state['gripper_command'] != 1
            or state['step'] != diagnostic.get('source_step') or window.get('last_step') != state['step']
            or not tracking.get('final_goal_commanded') or tracking.get('last_command_consecutive_steps', 0) < 10
            or window.get('samples', 0) < 10 or ranges.shape != (3,) or not np.all(ranges <= .001)):
        return None
    tolerance = output['tracking_tolerances']
    # Compare the held base, accounting for one 4 mm scene voxel in the measured position.
    limit = tolerance['position_m'] + .004
    if not (output['rotation_error_deg'] <= tolerance['orientation_deg'] and output['position_error_m'] <= limit):
        return None
    view = next((v for v in stage['cloud_views'][index] if v['view_id'] == proof['cloud_view_id']), None)
    if view is None:
        return None
    try:
        patch = _selected_observed_samples(view, proof, state)
    except (OSError, ValueError, KeyError):
        return None
    if not len(patch):
        return None
    centres = np.array([np.asarray(pose['position']) + _bottom_offset(
        Rotation.from_quat(pose['quaternion_xyzw']), clearance.carried_local) for pose in (goal, state)])
    xy_error = np.linalg.norm(centres[0, :2] - centres[1, :2])
    patch_distance = cKDTree(patch[:, :2]).query(centres[:, :2])[0]
    if xy_error <= limit and np.all(patch_distance <= .009):
        return {'support_view': view['view_id'], 'held_bottom_xy_error_m': float(xy_error),
                'measured_patch_distance_m': patch_distance.tolist(), 'source_step': state['step']}
    return None
