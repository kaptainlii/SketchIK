"""Track signed offsets between nearby planar patches in current RGB-D."""
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from .scene_cloud import frame_points
from .surface_relations import _sample_region, _voxel_sample


VIEW_AGREEMENT_M = .004
MIN_CROSS_VIEW_OFFSET_M = .012
VISIBLE_PROTRUSION_DISAGREEMENT_M = .040


def alignment_targets(objects, references):
    """Select measured regions using the current bindings, including before first contact."""
    assembly_groups = {group for item in objects if item.get('shape_motion') == 'articulated'
                       for group in item.get('component_ids', [])}
    targets = []
    for item in objects:
        target, motion = item['object_id'], item.get('shape_motion')
        if target not in references:
            continue
        groups = item.get('component_ids', [])
        if motion == 'articulated' or (motion == 'rigid' and 'contact_surface' in item.get('required_surfaces', [])
                and len(groups) == 1 and groups[0] in assembly_groups):
            targets.append(target)
    return sorted(targets)


def alignment_references(planes, *, fixed_camera_frame=None):
    """Keep separated parallel surfaces with independent observed footprints."""
    initial = []
    for basis, plane in planes:
        lo, hi = np.quantile(plane[:, :2], [.01, .99], axis=0)
        span = hi - lo
        # A frame or rail can be a valid reference without filling its bounding
        # rectangle. Only its observed footprint is ever used below.
        if min(span) < .035:
            continue
        offset = float(np.median(plane[:, 2]))
        if np.quantile(abs(plane[:, 2] - offset), .95) > .003:
            continue
        cells = _voxel_sample(plane[:, :2], .009)
        initial.append((basis, offset, cells, lo, hi))
    candidates = []
    for basis, offset, outer, lo, hi in initial:
        adjacent = []
        for other_basis, reference_offset, inner, ref_lo, ref_hi in initial:
            # Only compare patches extracted in the same measured normal frame.
            if other_basis is not basis or not .018 <= offset - reference_offset <= .25:
                continue
            overlap = np.minimum(hi, ref_hi) - np.maximum(lo, ref_lo)
            if max(overlap) < .035 or min(overlap) < -.040:
                continue
            outside = cKDTree(outer).query(inner)[0] > .017
            reference = inner[outside]
            if len(reference) < 24 or min(np.ptp(reference, axis=0)) < .030:
                continue
            adjacent.append((len(reference), reference_offset, reference))
        if not adjacent:
            continue
        support, anchor, reference = max(adjacent, key=lambda match: match[0])
        if any(abs(other_anchor - anchor) > .005 and other_support >= .75 * support
               for other_support, other_anchor, _ in adjacent):
            continue
        candidates.append((len(outer), {'basis': basis, 'outer_xy': outer, 'reference_xy': reference,
            'initial_offsets': [offset, anchor]}))
    picked = []
    ranked=sorted(candidates,key=lambda candidate:-candidate[0])
    # Show normal-direction diversity before taking a second, larger patch in
    # an already covered direction. Table/top surfaces cannot consume all slots.
    for quota in (1,2):
        for _,pair in ranked:
            normal=pair['basis'][:,2]
            same=[p for _,p in picked if p['basis'][:,2]@normal>.983]
            if len(same)>=quota:continue
            location=np.r_[pair['outer_xy'].mean(axis=0),pair['initial_offsets'][0]]@pair['basis'].T
            if any(np.linalg.norm(location-previous)<.025 and p['basis'][:,2]@normal>.983
                   for previous,p in picked):continue
            picked.append((location,pair))
            if len(picked)>=6:break
        if len(picked)>=6:break
    pairs = [pair for _, pair in picked]
    if pairs and fixed_camera_frame is not None:
        _attach_protrusion_samples(pairs, fixed_camera_frame)
    return pairs


def _attach_protrusion_samples(pairs, frame):
    """Remember observed detail on the protruding surface from the fixed camera."""
    world, rgb, uv = frame_points(frame)
    sampled = np.flatnonzero((uv[:, 0] % 2 == 0) & (uv[:, 1] % 2 == 0))
    points = world[sampled]
    for pair in pairs:
        outer, inner = pair['initial_offsets']
        if outer - inner < VISIBLE_PROTRUSION_DISAGREEMENT_M:
            continue
        local = points @ pair['basis']
        # Include nearby relief such as an edge or handle at the observed opening.
        near_plane = (local[:, 2] >= outer - .025) & (local[:, 2] <= outer + .003)
        indices = np.flatnonzero(near_plane)
        xy = local[indices, :2]
        outer_distance = cKDTree(pair['outer_xy']).query(xy)[0]
        reference_distance = cKDTree(pair['reference_xy']).query(xy)[0]
        indices = sampled[indices[(outer_distance <= .018) & (outer_distance + .003 < reference_distance)]]
        if len(indices) < 24:
            continue
        if len(indices) > 1800:
            indices = indices[np.linspace(0, len(indices) - 1, 1800, dtype=int)]
        y, x = uv[indices][:, ::-1].T
        transform = frame['world_from_camera']
        pair['initial_protrusion_samples'] = {
            'camera': frame['camera'], 'step': frame['step'], 'K': frame['K'].copy(),
            'world_from_camera': transform.copy(), 'x': x, 'y': y,
            'depth_m': frame['depth_m'][y, x], 'rgb': rgb[indices].astype(np.int16),
            'camera_xyz': (world[indices] - transform[:3, 3]) @ transform[:3, :3],
            'normal_coordinates': world[indices] @ pair['basis'][:, 2]}


def _same_fixed_camera(samples, frame):
    return (frame['camera'] == samples['camera'] and frame['step'] > samples['step']
            and np.array_equal(frame['K'], samples['K'])
            and np.array_equal(frame['world_from_camera'], samples['world_from_camera']))


def _visible_initial_protrusion(pair, frame, frame_filter):
    """Return current support for original surface pixels on unchanged camera rays."""
    samples = pair['initial_protrusion_samples']
    if (not _same_fixed_camera(samples, frame)
            or np.any(samples['y'] >= frame['depth_m'].shape[0])
            or np.any(samples['x'] >= frame['depth_m'].shape[1])):
        return 0
    x, y = samples['x'], samples['y']
    depth = frame['depth_m'][y, x]
    residual = depth - samples['depth_m']
    valid = np.isfinite(depth) & (depth > 0)
    color_error = abs(frame['rgb'][y, x].astype(np.int16) - samples['rgb']).max(axis=1)
    supported = valid & (abs(residual) <= .0025) & (color_error <= 15)
    if supported.sum() < 24:
        return 0
    # A nearer occluder can hide the original surface. A farther return
    # instead contradicts the original surface on that ray.
    free_space = np.count_nonzero(valid & (residual > .006))
    rays = np.linalg.solve(frame['K'], np.vstack([x[supported], y[supported], np.ones(supported.sum())])).T
    camera = frame['world_from_camera']
    points = (rays * depth[supported, None]) @ camera[:3, :3].T + camera[:3, 3]
    if frame_filter is not None:
        points = points[frame_filter(frame, points)]
    if len(points) < 24 or free_space > .15 * len(points):
        return 0
    return len(points) if np.sort(np.ptp(points @ pair['basis'], axis=0))[-2] >= .009 else 0


def _initial_protrusion_visibility(samples, frame, frame_filter):
    """Distinguish rays that clear the initial face from nearer returns that hide it."""
    evidence = {'clear_rays': 0, 'nearer_returns': 0}
    if not _same_fixed_camera(samples, frame):
        return evidence
    x, y = samples['x'], samples['y']
    if np.any(y >= frame['depth_m'].shape[0]) or np.any(x >= frame['depth_m'].shape[1]):
        return evidence
    depth = frame['depth_m'][y, x]
    valid = np.isfinite(depth) & (depth > 0)
    residual = depth[valid] - samples['depth_m'][valid]
    if frame_filter is not None:
        rays = np.linalg.solve(frame['K'], np.vstack([x[valid], y[valid], np.ones(valid.sum())])).T
        camera = frame['world_from_camera']
        points = (rays * depth[valid, None]) @ camera[:3, :3].T + camera[:3, 3]
        residual = residual[frame_filter(frame, points)]
    return {'clear_rays': int(np.count_nonzero(residual > .006)),
            'nearer_returns': int(np.count_nonzero(residual < -.006))}


def _track_protrusion(pair, frame, fixed, frame_filter):
    """Measure a visible translated patch using its three-dimensional relief."""
    samples = pair['initial_protrusion_samples']
    outer, _ = pair['initial_offsets']
    max_inward = outer - fixed - VISIBLE_PROTRUSION_DISAGREEMENT_M
    if max_inward < 0 or not _same_fixed_camera(samples, frame):
        return None
    camera = frame['world_from_camera']
    axis = pair['basis'][:, 2] @ camera[:3, :3]
    # Search only visibly protruding positions. The paired-plane measurement
    # remains responsible for the last part of the approach to the fixture.
    shifts = np.arange(-.006, max_inward + .0005, .001)
    hypotheses = samples['camera_xyz'][None, :, :] - shifts[:, None, None] * axis
    projected = hypotheses @ frame['K'].T
    z = hypotheses[..., 2]
    xy = np.rint(projected[..., :2] / np.maximum(z[..., None], 1e-6)).astype(int)
    limits = np.array(frame['depth_m'].shape[::-1])
    in_view = (z > .04) & np.all((xy >= 0) & (xy < limits), axis=-1)
    x, y = xy.clip(0, limits - 1).transpose(2, 0, 1)
    raw_depth = frame['depth_m'][y, x]
    observed = in_view & np.isfinite(raw_depth) & (raw_depth > 0)
    residual = raw_depth - z
    color_error = abs(frame['rgb'][y, x].astype(np.int16) - samples['rgb']).max(axis=2)
    matches = observed & (abs(residual) <= .0025) & (color_error <= 15)
    conflicts = np.count_nonzero(observed & (residual > .006), axis=1)
    support = matches.sum(axis=1)
    scores = support - conflicts
    best = int(np.argmax(scores))
    alternatives = scores[abs(shifts - shifts[best]) > .0049]
    if support[best] < 24 or (len(alternatives) and scores[best] - alternatives.max() < .15 * support[best]):
        return None
    indices = np.flatnonzero(matches[best])
    pixels = np.column_stack((x[best, indices], y[best, indices]))
    _, unique = np.unique(pixels, axis=0, return_index=True)
    indices = indices[unique]
    rays = np.linalg.solve(frame['K'], np.vstack((pixels[unique].T, np.ones(len(indices))))).T
    points = (rays * raw_depth[best, indices, None]) @ camera[:3, :3].T + camera[:3, 3]
    if frame_filter is not None:
        keep = frame_filter(frame, points)
        points, indices = points[keep], indices[keep]
    if len(points) < 24 or conflicts[best] > .15 * len(points):
        return None
    local = points @ pair['basis']
    original = samples['normal_coordinates'][indices]
    if min(np.ptp(local[:, :2], axis=0)) < .009 or np.ptp(np.quantile(original, [.1, .9])) < .004:
        return None
    displacement = float(np.median(local[:, 2] - original))
    moving = outer + displacement
    if moving - fixed < VISIBLE_PROTRUSION_DISAGREEMENT_M:
        return None
    return {'camera': frame['camera'], 'moving': round(moving, 4), 'fixed': round(fixed, 4),
            'supported_pixels': len(points), 'inward_translation_m': round(-displacement, 4)}


def _visible_offset(points):
    points = _voxel_sample(points, .003)
    if len(points) < 16:
        return None
    offset = points[:, 2]
    bins, counts = np.unique(np.rint(offset / .002).astype(int), return_counts=True)
    peak = bins[np.argmax(counts)] * .002
    support = points[np.abs(offset - peak) <= .0025]
    if len(support) < 14 or min(np.ptp(support[:, :2], axis=0)) < .014:
        return None
    alternatives = counts[abs(bins * .002 - peak) >= .004]
    if len(alternatives) and alternatives.max() >= .65 * counts.max():
        return None
    return float(np.median(support[:, 2]))


def measure_alignment(references, frames, *, observation_id, source_step, frame_filter=None):
    """Reobserve both patches at one physical instant, including coplanar cases."""
    results = []
    for pair in references:
        basis = pair['basis']
        outer, inner = pair['initial_offsets']
        in_plane = np.concatenate([pair['outer_xy'], pair['reference_xy']])
        lo, hi = in_plane.min(axis=0) - .014, in_plane.max(axis=0) + .014
        depth = [inner - .025, outer + .035]
        corners = np.asarray(list(product(*zip(lo, hi), depth))) @ basis.T
        bounds = (corners.min(axis=0), corners.max(axis=0))
        outer_tree = cKDTree(pair['outer_xy'])
        reference_tree = cKDTree(pair['reference_xy'])
        moving_views, fixed_views = {}, {}
        for frame in frames:
            if frame['step'] != source_step:
                continue
            stride = 4 if frame['depth_m'].shape[0] >= 768 else 2
            points, normals = _sample_region(frame, bounds, stride=stride)
            selected = np.einsum('ij,j->i', normals, basis[:, 2]) > .99
            points = points[selected]
            if frame_filter is not None:
                points = points[frame_filter(frame, points)]
            points = points @ basis
            outer_distance = outer_tree.query(points[:, :2])[0]
            ref_distance = reference_tree.query(points[:, :2])[0]
            outward_patch = (outer_distance < .013) & (outer_distance + .003 < ref_distance)
            reference_patch = (ref_distance < .013) & (ref_distance + .003 < outer_distance)
            current = _visible_offset(points[outward_patch & (points[:, 2] >= depth[0])
                                             & (points[:, 2] <= depth[1])])
            reference = _visible_offset(points[reference_patch & (abs(points[:, 2] - inner) <= .005)])
            if current is not None:
                moving_views[frame['camera']] = current
            if reference is not None:
                fixed_views[frame['camera']] = reference
        views = {camera: moving_views[camera] - fixed_views[camera]
                 for camera in sorted(moving_views.keys() & fixed_views.keys())}
        record = {'initial_signed_offset_m': round(outer - inner, 4),
            'outward_normal_world': basis[:, 2].round(5).tolist(),
            'initial_outer_patch_world_m': (np.r_[pair['outer_xy'].mean(axis=0), outer] @ basis.T).round(4).tolist(),
            'initial_reference_patch_world_m': (np.r_[pair['reference_xy'].mean(axis=0), inner] @ basis.T).round(4).tolist(),
            'signed_offset_m': None, 'status': 'insufficient_current_surface_support'}
        if views and np.ptp(list(views.values())) <= VIEW_AGREEMENT_M:
            record.update(status='measured', signed_offset_m=round(float(np.median(list(views.values()))), 4),
                supporting_view_offsets_m={camera: round(offset, 4) for camera, offset in views.items()})
        elif views:
            record['status'] = 'disagreeing_current_views'
        elif moving_views and fixed_views:
            moving = list(moving_views.values())
            fixed = list(fixed_views.values())
            # Split views can recover a visibly protruding plane. Near or
            # behind the fixture, require the existing paired-view evidence.
            if (min(moving) - max(fixed) >= MIN_CROSS_VIEW_OFFSET_M
                    and np.ptp(moving) <= VIEW_AGREEMENT_M and np.ptp(fixed) <= VIEW_AGREEMENT_M):
                record.update(status='measured', signed_offset_m=round(float(np.median(moving) - np.median(fixed)), 4),
                    supporting_split_view_planes_m={
                        'moving': {camera: round(offset, 4) for camera, offset in moving_views.items()},
                        'fixed': {camera: round(offset, 4) for camera, offset in fixed_views.items()}})
        sample = pair.get('initial_protrusion_samples')
        if sample is not None and sample['camera'] in fixed_views:
            # Planar geometry alone can confuse the back wall of an open recess
            # with the moving face. Check the original protruding surface before
            # accepting an offset that would place it far behind those points.
            frame = next(frame for frame in frames
                         if frame['step'] == source_step and frame['camera'] == sample['camera'])
            fixed = fixed_views[sample['camera']]
            visible = outer - fixed
            value = record['signed_offset_m']
            if value is not None and visible - value >= VISIBLE_PROTRUSION_DISAGREEMENT_M:
                support = _visible_initial_protrusion(pair, frame, frame_filter)
                if support:
                    record.update(status='disagreeing_current_views', signed_offset_m=None,
                        initial_protrusion_conflict={'camera': frame['camera'],
                            'supported_pixels': support, 'initial_surface_offset_m': round(visible, 4)})
                elif views.keys() == {sample['camera']} and value <= MIN_CROSS_VIEW_OFFSET_M:
                    visibility = _initial_protrusion_visibility(sample, frame, frame_filter)
                    if visibility['clear_rays'] < max(24, visibility['nearer_returns']):
                        record.pop('supporting_view_offsets_m', None)
                        record.update(status='insufficient_current_surface_support', signed_offset_m=None,
                                      original_protrusion_visibility=visibility)
            use_tracking = (record['status'] == 'insufficient_current_surface_support'
                            or 'initial_protrusion_conflict' in record)
            if use_tracking and np.ptp(list(fixed_views.values())) <= VIEW_AGREEMENT_M:
                tracked = _track_protrusion(pair, frame, fixed, frame_filter)
                if tracked is not None and (value is None
                        or abs(tracked['moving'] - fixed - value) >= VISIBLE_PROTRUSION_DISAGREEMENT_M):
                    record.pop('supporting_view_offsets_m', None)
                    record.pop('supporting_split_view_planes_m', None)
                    record.update(status='measured', signed_offset_m=round(tracked['moving'] - fixed, 4),
                                  supporting_tracked_planes_m=tracked)
        results.append(record)
    return {'observation_id': observation_id, 'source_step': source_step, 'relations': results,
        'scope': 'Current planar offset along the listed outward normal; positive means still protruding. '
                 'Initial patch locations identify the compared regions, not current point anchors. '
                 'Part identity, intended closed offset and task success require independent evidence.'}
