"""Measure visible opening boundaries in an observed, object-relative frame."""
from __future__ import annotations

import json
from contextlib import contextmanager
from itertools import product
import numpy as np

from .observation_reference import reference_properties
from .program_scan import describe_opening, unit
from .tools import obj


SIDES = ('left', 'right', 'lower', 'upper')


def opening_source_schema():
    properties = reference_properties()
    source = {key: properties[key] for key in ('observation_id', 'camera', 'bounds_xyxy')}
    source['rim_pixels_xy'] = properties['rim_pixels_xy']
    source['edge_pixels_xy'] = obj({side: properties['rim_pixels_xy']['items'] for side in SIDES}, [])
    source['edge_pixels_xy']['description'] = (
        'Optional pixels on the INNER lip, by side as seen looking into the opening. '
        'Mark each opposing pair on approximately the same transverse line. '
        'Omit any hidden edge. Do not mark the outer housing or fill in missing sides.')
    return obj(source, ['observation_id', 'camera', 'bounds_xyxy', 'rim_pixels_xy'])


def _surface_samples(frame, bounds, keep=None, *, stride=2):
    """Oriented surface samples from same-depth native pixel neighbourhoods."""
    from .current_geometry import validate_rectangle

    depth = np.asarray(frame['depth_m']).squeeze()
    x0, y0, x1, y1 = validate_rectangle(bounds, depth.shape)
    height, width = depth.shape
    y, x = np.mgrid[max(1, y0):min(height-1, y1):stride, max(1, x0):min(width-1, x1):stride]
    inv = np.linalg.inv(frame['K'])
    transform = np.asarray(frame['world_from_camera'])

    def project(dx, dy):
        u, v = x + dx, y + dy
        rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ inv.T
        return rays * depth[v, u, None]

    centre = project(0, 0)
    left, right, upper, lower = project(-1, 0), project(1, 0), project(0, -1), project(0, 1)
    normals = np.cross(right - left, lower - upper)
    lengths = np.linalg.norm(normals, axis=-1)
    valid = np.isfinite(centre).all(axis=-1) & (centre[..., 2] > 0) & np.isfinite(lengths) & (lengths > 1e-10)
    for neighbour in (left, right, upper, lower):
        valid &= (neighbour[..., 2] > 0) & (np.linalg.norm(neighbour - centre, axis=-1) < .012)
    normals = normals[valid] / lengths[valid, None]
    normals[np.sum(normals * centre[valid], axis=-1) > 0] *= -1
    xyz = centre[valid] @ transform[:3, :3].T + transform[:3, 3]
    normals = normals @ transform[:3, :3].T
    if keep is not None:
        selected = keep(xyz)
        xyz, normals = xyz[selected], normals[selected]
    return xyz, normals


def observed_recess_direction(frame, bounds, support_patch):
    """Find a measured side entrance in front of a visible horizontal support."""
    points, normals = _surface_samples(frame, bounds)
    floor, floor_normals = _surface_samples(frame, support_patch['bounds_xyxy'])
    floor = floor[(np.abs(floor[:, 2] - support_patch['world_height_m']) < .004)
                  & (np.abs(floor_normals[:, 2]) > .90)]
    vertical = np.abs(normals[:, 2]) < .15
    points, normals = points[vertical], normals[vertical, :2]
    if len(floor) < 35 or len(points) < 35:
        return None

    camera = np.asarray(frame['world_from_camera'])[:3, 3]
    rays = floor - camera
    candidates = []
    for angle in np.deg2rad(np.arange(0, 360, 10)):
        heading = np.array([np.cos(angle), np.sin(angle)])
        matching = np.einsum('ij,j->i', normals, heading) > .985
        if matching.sum() < 35:
            continue
        normal = np.r_[unit(np.median(normals[matching], axis=0)), 0.]
        if normal[:2] @ heading < .995:
            continue
        tangent = np.array([-normal[1], normal[0], 0.])
        surface = points[matching]
        offsets = np.einsum('ij,j->i', surface, normal)
        cells, counts = np.unique(np.rint(offsets / .008), return_counts=True)
        for cell in cells[np.argsort(-counts, kind='stable')[:6]]:
            near = np.abs(offsets - cell * .008) < .006
            offset = np.median(offsets[near])
            distance = camera @ normal - offset
            behind = offset - np.einsum('ij,j->i', floor, normal)
            usable = behind > .025
            if distance < .035 or usable.sum() < 35 or usable.mean() < .55:
                continue
            through = camera + rays[usable] * (distance / (distance + behind[usable]))[:, None]
            span = np.column_stack((through @ tangent, through[:, 2]))
            lo, hi = np.quantile(span, [.04, .96], axis=0)
            if (hi - lo).min() < .014:
                continue
            plane = surface[np.abs(offsets - offset) < .005]
            rim = np.column_stack((plane @ tangent, plane[:, 2]))
            counts_by_side = _recess_rim_support(rim, lo, hi)
            if sum(count >= 3 for count in counts_by_side) < 3:
                continue
            centre = (lo + hi) / 2
            origin = offset * normal + centre[0] * tangent + [0., 0., centre[1]]
            score = (sum(count >= 3 for count in counts_by_side), sum(counts_by_side), usable.sum())
            candidates.append((score, -normal, origin))
    if not candidates:
        return None
    _, inward, origin = max(candidates, key=lambda candidate: candidate[0])
    if any(inward @ other < .94 for _, other, _ in candidates):
        return None
    edges = _observed_recess_lips(frame, bounds, support_patch, origin, inward)
    result = {'kind': 'observed_recess_entry', 'inward_world': inward.round(5).tolist(),
        'origin_world_m': origin.round(5).tolist(), 'source_step': frame['step'],
        'visible_lips_world_m': edges,
        'scope': 'Direction and visible lip samples at capture. Missing sides are unknown. '
                 'The entry point is a sightline through the opening, not a motion or support target.'}
    depth = (floor - origin) @ inward
    at_entry = (depth >= 0.) & (depth <= .015)
    transverse = (floor[at_entry] - origin) @ np.cross(inward, [0., 0., 1.])
    if len(np.unique(np.floor(transverse / .004))) >= 5:
        result['visible_support_near_entry'] = {
            'height_world_z_m': round(float(np.median(floor[at_entry, 2])), 4),
            'sample_depth_range_m': np.quantile(depth[at_entry], [.05, .95]).round(4).tolist(),
            'scope': 'Observed lower horizontal surface just inside the entrance. '
                     'It does not establish the edge or rule out a raised lip.'}
    return result


def _observed_recess_lips(frame, bounds, patch, origin, inward):
    """Trace visible rim-to-recess depth transitions connected to the support."""
    from scipy.ndimage import label
    from .current_geometry import validate_rectangle

    depth = np.asarray(frame['depth_m']).squeeze()
    x0, y0, x1, y1 = validate_rectangle(bounds, depth.shape)
    y, x = np.mgrid[y0:y1, x0:x1]
    transform = np.asarray(frame['world_from_camera'])
    camera = transform[:3, 3]
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ (
        transform[:3, :3] @ np.linalg.inv(frame['K'])).T
    along = rays @ inward
    plane_offset = (origin - camera) @ inward
    reach = depth[y, x] * along - plane_offset
    valid = (depth[y, x] > 0) & (along > .05) & np.isfinite(reach)
    on_rim = valid & (np.abs(reach) < .004)
    connected, _ = label(valid & (reach > .012))
    px0, py0, px1, py1 = patch['bounds_xyxy']
    support = ((x >= px0) & (x < px1) & (y >= py0) & (y < py1)
        & (np.abs(camera[2] + depth[y, x] * rays[..., 2] - patch['world_height_m']) < .004))
    labels, counts = np.unique(connected[support & (connected > 0)], return_counts=True)
    if not len(labels) or counts.max() < 35:
        return {}
    inside = connected == labels[np.argmax(counts)]
    intersect = camera + rays * (plane_offset / np.maximum(.05, along))[..., None]
    right = np.cross(inward, [0., 0., 1.])
    local = (intersect - origin) @ np.column_stack((right, [0., 0., 1.]))
    points, along_edge = [], []
    # Check four native pixel neighbours. Deduplicate metric evidence later.
    for axis in (0, 1):
        coordinates = np.moveaxis(local, axis, 0)
        rim, interior = (np.moveaxis(mask, axis, 0) for mask in (on_rim, inside))
        first = rim[:-1] & interior[1:]
        second = rim[1:] & interior[:-1]
        delta = np.diff(coordinates, axis=0)
        points.extend((coordinates[:-1][first], coordinates[1:][second]))
        along_edge.extend((delta[first], -delta[second]))
    points, delta = np.concatenate(points), np.concatenate(along_edge)
    lips = {}
    for side, axis, sign in (('left', 0, 1), ('right', 0, -1),
                            ('lower', 1, 1), ('upper', 1, -1)):
        cross = 1 - axis
        nearby = (sign * delta[:, axis] > .8 * np.abs(delta[:, cross])) & (np.abs(points[:, axis]) < .20)
        edge = points[nearby]
        cells = np.rint(edge[:, axis] / .006)
        _, bins, counts = np.unique(cells, return_index=True, return_counts=True)
        if not len(bins):
            continue
        peak = edge[bins[np.argmax(counts)], axis]
        band = edge[np.abs(edge[:, axis] - peak) <= .005]
        if len(np.unique(np.floor(band[:, cross] / .006))) < 5:
            continue
        centre = np.median(band, axis=0)
        world = origin + centre[0] * right + [0., 0., centre[1]]
        lips[side] = world.round(4).tolist()
    return lips


def _recess_rim_support(rim, lo, hi):
    counts = []
    for axis in (0, 1):
        across = 1 - axis
        central = ((rim[:, across] >= lo[across] - .015)
                   & (rim[:, across] <= hi[across] + .015))
        for edge, sign in ((lo[axis], -1), (hi[axis], 1)):
            outside = sign * (rim[:, axis] - edge)
            strip = central & (outside >= -.010) & (outside <= .060)
            counts.append(len(np.unique(np.floor(rim[strip, across] / .008))))
    return counts


def _measure_band(points, normals, axis, sign, boundary, other_range):
    tangent = 2 if axis == 0 else 0
    width = other_range[1] - other_range[0]
    region = (normals[:, axis] * sign >= .90) & (
        np.abs(points[:, axis] - boundary[0]) <= boundary[1])
    region &= (points[:, tangent] >= other_range[0]-.005) & (points[:, tangent] <= other_range[1]+.005)
    visible = points[region]
    if len(visible) < 12 or width < .015:
        return None
    bins = np.floor(visible[:, axis] / .005).astype(int)
    occupied, count = np.unique(bins, return_counts=True)
    # Find an observed surface patch with depth and transverse extent. Thin
    # isolated silhouettes cannot stand in for an inner wall.
    eligible = []
    for index in np.argsort(-count, kind='stable')[:4]:
        patch = visible[np.abs(bins - occupied[index]) <= 1]
        _, indices = np.unique(np.floor(patch / .003).astype(int), axis=0, return_index=True)
        patch = patch[indices]
        if len(patch) < 8:
            continue
        low, high = np.quantile(patch, [.1, .9], axis=0)
        bands = np.unique(np.floor(patch[:, tangent] / .01).astype(int))
        if high[1]-low[1] < .005 or high[tangent]-low[tangent] < .012 or len(bands) < 2:
            continue
        eligible.append((len(patch), (low, high), patch))
    if not eligible:
        return None
    _, (low, high), patch = max(eligible, key=lambda item: item[0])
    # Retain the evidence for an audit/plot, along with the 10–90% range.
    return {'position_range_m': [float(low[axis]), float(high[axis])],
        'support_depth_range_m': [float(low[1]), float(high[1])],
        'support_transverse_range_m': [float(low[tangent]), float(high[tangent])],
        'observed_cells': len(patch)}, patch


def _paired_separation(first, second, axis, transverse):
    if first is None or second is None:
        return None
    _, left = first
    _, right = second
    # Require observations on both faces in the same depth/transverse cells.
    # Intersecting independent min/max bounds can overlap across a hidden hole.
    left_cells = np.floor(left[:, [1, transverse]] / [.006, .01]).astype(int)
    right_cells = np.floor(right[:, [1, transverse]] / [.006, .01]).astype(int)
    shared = set(map(tuple, left_cells)) & set(map(tuple, right_cells))
    if len({d for d, _ in shared}) < 2 or len({t for _, t in shared}) < 2:
        return None
    left_x = left[np.array([tuple(cell) in shared for cell in left_cells]), axis]
    right_x = right[np.array([tuple(cell) in shared for cell in right_cells]), axis]
    gap = np.quantile(right_x, .1) - np.quantile(left_x, .9)
    return float(gap) if gap > 0 else None


def measure_opening(inputs, opening, *, frame_filter=None):
    """Use named rim pixels to frame a cavity; infer only supported surface pairs.

    Inputs are already scoped to the same scene state by the caller. The
    function does not read evaluation state, move cameras, or certify a route.
    """
    from .current_geometry import validate_rectangle
    from .libero import back_project

    frame = inputs[0]['frame']
    bounds = validate_rectangle(opening['bounds_xyxy'], np.asarray(frame['depth_m']).squeeze().shape)
    fitted, rim = describe_opening(frame, bounds, opening['rim_pixels_xy'])
    if fitted['rim_plane_max_residual_m'] > .008:
        raise ValueError('Opening rim labels must support one plane within 8 mm')
    if frame_filter and not np.all(frame_filter(inputs[0], rim)):
        raise ValueError('Opening rim labels must be on the fixed opening, clear of the robot and separately labelled parts')
    origin, outward = (np.asarray(fitted[key]) for key in ('anchor_world_m', 'proposed_surface_normal_world'))
    inward = -outward
    edges = {}
    for side, pixel in opening.get('edge_pixels_xy', {}).items():
        if not (bounds[0] <= pixel[0] < bounds[2] and bounds[1] <= pixel[1] < bounds[3]):
            raise ValueError('Inner edge pixel must be inside the labelled opening rectangle')
        world = back_project(frame, pixel)
        if frame_filter and not frame_filter(inputs[0], world[None, :])[0]:
            raise ValueError('Inner edge pixel must be on the fixed opening, clear of the robot and separately labelled parts')
        point = world-origin
        if abs(point @ inward) > .012:
            raise ValueError('Inner edge pixel must lie near the measured entry plane')
        edges[side] = point
    up = np.array([0., 0., 1.])
    if abs(up @ inward) > .95:
        camera_right = np.asarray(frame['world_from_camera'])[:3, 0]
        across = edges['right'] - edges['left'] if 'right' in edges and 'left' in edges else camera_right
        right = unit(across - (across @ inward) * inward)
        up = np.cross(right, inward)
    else:
        up = unit(up - (up @ inward) * inward)
        right = np.cross(up, outward)
    basis = np.column_stack((right, inward, up))
    rim_local = (rim-origin) @ basis
    limits = np.stack([rim_local.min(axis=0), rim_local.max(axis=0)])
    edges = {side: point @ basis for side, point in edges.items()}
    boundaries = {}
    for axis, sides in ((0, SIDES[:2]), (2, SIDES[2:])):
        for index, side in enumerate(sides):
            if side in edges:
                limits[index, axis] = edges[side][axis]
        span = limits[1, axis] - limits[0, axis]
        if span < .015:
            raise ValueError('Opening rim labels must span both axes and order left/right and lower/upper')
        for index, side in enumerate(sides):
            boundaries[side] = (limits[index, axis], max(.025, .22 * span))
    entrance = {'inner_edges_local_m': {side: value.tolist() for side, value in edges.items()}}
    for a, b, axis, tangent, quantity in [('left', 'right', 0, 2, 'width'), ('lower', 'upper', 2, 0, 'height')]:
        separation = None
        if a in edges and b in edges and abs(edges[b][tangent]-edges[a][tangent]) <= .015:
            separation = float(edges[b][axis]-edges[a][axis])
        entrance[quantity+'_m'] = separation
    samples, faces = [], []
    padding = np.array([boundaries['left'][1], 0., boundaries['lower'][1]])
    for source in inputs:
        keep = (lambda xyz: frame_filter(source, xyz)) if frame_filter else None
        xyz, normals = _surface_samples(source['frame'], source['bounds_xyxy'], keep)
        local = (xyz-origin) @ basis
        inside = (local[:, 1] > .008)
        for axis in (0, 2):
            inside &= (local[:, axis] >= limits[0, axis]-padding[axis]) & (local[:, axis] <= limits[1, axis]+padding[axis])
        samples.append(local[inside])
        faces.append(normals[inside] @ basis)
    points, normals = np.concatenate(samples), np.concatenate(faces)
    # Use the observed extent, with bounded output. Empty intervals within
    # the observed depth remain explicit and never count as free space.
    max_depth = float(np.quantile(points[:, 1], .99)) if len(points) else 0.
    stride = max(.025, np.ceil(max_depth / 12 * 100) / 100)
    sections, audit = [], []
    for start in np.arange(0., max_depth, stride)[:12]:
        stop = start + stride
        section = (points[:, 1] >= start) & (points[:, 1] < stop)
        values = {'depth_range_m': [float(start), float(stop)]}
        for a, b, axis, tangent, quantity in [('left', 'right', 0, 2, 'width'), ('lower', 'upper', 2, 0, 'height')]:
            sides = [_measure_band(points[section], normals[section], axis, sign, boundaries[side],
                limits[:, tangent]) for side, sign in ((a, 1), (b, -1))]
            for side, evidence in zip((a, b), sides):
                values[side] = evidence[0] if evidence else None
                if evidence:
                    audit.append((len(sections), side, evidence[1]))
            values[quantity+'_m'] = _paired_separation(*sides, axis, tangent)
        sections.append(values)
    return {'origin_world_m': origin.tolist(), 'axes_world': dict(zip(('right','inward','up'), basis.T.tolist())),
        'entry': entrance, 'sections': sections, 'source_steps': sorted({v['frame']['step'] for v in inputs}),
        'sources': [{key: v[key] for key in ('observation_id','camera','bounds_xyxy')} for v in inputs],
        'scope': 'Visible inward-facing surfaces only. Section width/height require paired observations '
            'overlapping in depth and transverse coverage. Null means unknown. No free-space or collision certification.'}, audit


def opening_approach_context(measurement, quaternion_xyzw, hand, *, held_xyz_eef=None):
    """Project visible geometry and the hand into an explicitly measured opening frame."""
    from scipy.spatial.transform import Rotation

    basis = np.column_stack([measurement['axes_world'][axis] for axis in ('right', 'inward', 'up')])
    to_opening = Rotation.from_quat(quaternion_xyzw).as_matrix().T @ basis
    edges = measurement['entry']['inner_edges_local_m']

    def envelope(points):
        projected = np.asarray(points) @ to_opening
        low, high = projected.min(axis=0), projected.max(axis=0)
        return {'offset_bounds_m': [low.tolist(), high.tolist()],
            'eef_lateral_if_entire_envelope_crosses_m': [
                float(edges['left'][0] - low[0]) if 'left' in edges else None,
                float(edges['right'][0] - high[0]) if 'right' in edges else None],
            'eef_height_if_entire_envelope_crosses_m': [
                float(edges['lower'][2] - low[2]) if 'lower' in edges else None,
                float(edges['upper'][2] - high[2]) if 'upper' in edges else None]}

    scopes = {}
    palm = hand.get('palm_and_fixed_hand')
    if palm:
        scopes['palm'] = envelope(list(product(*zip(*palm['bounds_in_eef_tool_m']))))
    fingers = [corner for finger in hand.get('fingers', [])
        for corner in product(*zip(*finger['bounds_in_eef_tool_m']))]
    if fingers:
        scopes['fingers'] = envelope(fingers)
    if held_xyz_eef is not None:
        scopes['observed_held_shape'] = envelope(held_xyz_eef)
    return {'axes_order': ['right', 'inward', 'up'], 'origin_world_m': measurement['origin_world_m'],
        'source_steps': measurement['source_steps'], 'orientation_xyzw': list(quaternion_xyzw),
        'envelopes': scopes,
        'max_eef_depth_with_palm_outside_m': -scopes['palm']['offset_bounds_m'][1][1]
            if 'palm' in scopes else None,
        'min_eef_depth_to_take_all_observed_held_points_past_entry_m':
            -scopes['observed_held_shape']['offset_bounds_m'][0][1] if 'observed_held_shape' in scopes else None,
        'scope': 'Single measured entry plane at the current tool orientation. A missing edge leaves its bound unknown. '
                 'A reversed interval means the envelope does not fit that axis at this orientation. Add clearance for '
                 'uncertainty and check the moving part, whole route, support, opening fingers and withdrawal separately.'}


@contextmanager
def saved_geometry_filter(hub, inputs):
    """Use the robot geometry at each capture and restore the live IK cache."""
    ik = getattr(getattr(hub, 'executor', None), 'ik', None)
    if not hasattr(ik, 'model'):
        yield None
        return
    from .observed_clearance import ObservedClearance
    geometry = ObservedClearance(ik)
    states = {source['observation_id']: json.loads((hub.run/'observations'/
        source['observation_id']/'observation.json').read_text())['state'] for source in inputs}
    for source in inputs:
        if states[source['observation_id']]['step'] != source['frame']['step']:
            raise ValueError('Opening measurement frame and source robot state do not match')
    try:
        yield lambda source, points: geometry.non_robot_mask(
            points, states[source['observation_id']], margin=.004)
    finally:
        geometry.set_state(hub.robot.state())


def measure_saved_opening(hub, inputs, opening, *, part_inputs=(), body_id=None):
    from scipy.spatial import cKDTree
    from .opening_parts import measure_part_surfaces

    with saved_geometry_filter(hub, [*inputs, *part_inputs]) as frame_filter:
        parts, points = measure_part_surfaces(part_inputs, frame_filter=frame_filter)
        other = [value for identity, value in points.items() if identity != body_id]
        obstacle = cKDTree(np.concatenate(other)) if other else None

        def keep_opening(source, points):
            keep = (frame_filter(source, points) if frame_filter else np.ones(len(points), dtype=bool))
            keep[keep] = ~np.isfinite(obstacle.query(points[keep], distance_upper_bound=.004)[0])
            return keep

        result, _ = measure_opening(inputs, opening,
            frame_filter=keep_opening if obstacle is not None else frame_filter)
    if parts:
        result['separate_part_measurements'] = parts
        result['separately_labelled_parts_excluded_from_wall_fit'] = sorted(
            identity for identity in points if identity != body_id)
    return result
