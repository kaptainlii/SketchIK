"""Revalidate one authored native pixel across a gripper-only open."""
import numpy as np


def match_native_patch(before, after, pixel, non_robot):
    """Reproject the exact old point and check its observed local RGB-D feature."""
    x, y = pixel
    offsets = np.arange(-2, 3)
    uv = np.stack(np.meshgrid(x + offsets, y + offsets), axis=-1).reshape(-1, 2)
    centre = len(uv) // 2

    def inside(frame, pixels):
        height, width = frame['depth_m'].shape
        return np.all((pixels >= 0) & (pixels < [width, height]), axis=1)

    def samples(frame, pixels):
        u, v = pixels.T
        distance = frame['depth_m'][v, u]
        rays = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(frame['K']).T
        transform = frame['world_from_camera']
        return (distance[:, None] * rays) @ transform[:3, :3].T + transform[:3, 3], distance

    if not inside(before, uv).all():
        return None
    world, depth = samples(before, uv)
    transform = after['world_from_camera']
    local = (world - transform[:3, 3]) @ transform[:3, :3]
    usable = np.isfinite(local).all(axis=1) & (depth > 0.) & (local[:, 2] > .04)
    targets = np.zeros_like(uv)
    image = local[usable] @ after['K'].T
    targets[usable] = np.rint(image[:, :2] / image[:, 2, None]).astype(int)
    valid = usable & inside(after, targets)
    if not valid[centre] or len(np.unique(targets[valid], axis=0)) < 20:
        return None
    indices = np.flatnonzero(valid)
    current_world, current_depth = samples(after, targets[valid])
    previous_rgb = before['rgb'][uv[valid, 1], uv[valid, 0]].astype(int)
    current_rgb = after['rgb'][targets[valid, 1], targets[valid, 0]].astype(int)
    errors = np.linalg.norm(current_world - world[valid], axis=1)
    supported = np.isfinite(current_world).all(axis=1) & (current_depth > 0.) & (errors <= .003)
    supported &= np.max(abs(previous_rgb - current_rgb), axis=1) <= 24
    good = np.flatnonzero(supported)
    supported[good] &= non_robot(world[indices[good]], current_world[good])
    middle = np.searchsorted(indices, centre)
    if (supported.sum() < 20 or not supported[middle] or errors[middle] > .0025
            or np.ptp(previous_rgb[supported], axis=0).max() < 24):
        return None
    return {'current_pixel_xy': targets[centre].tolist(),
        'original_world_xyz_m': world[centre].tolist(), 'world_xyz_m': current_world[middle].tolist(),
        'matched_patch_pixels': int(supported.sum()), 'point_displacement_m': float(errors[middle])}


def _robot_occlusion(before, after, pixel, clearance, before_state, after_state):
    """Explain an obstructed ray without producing a replacement anchor."""
    from .libero import back_project

    try:
        original = back_project(before, pixel)
        transform = after['world_from_camera']
        local = (original - transform[:3, 3]) @ transform[:3, :3]
        if not np.isfinite(local).all() or local[2] <= .04:
            return None
        projected = after['K'] @ local
        uv = np.rint(projected[:2] / projected[2]).astype(int)
        foreground = back_project(after, uv)
    except ValueError:
        return None
    measured_depth = float(after['depth_m'][uv[1], uv[0]])
    if local[2] - measured_depth <= .004:
        return None
    if (clearance.non_robot_mask(foreground[None], after_state, margin=.002)[0]
            or not clearance.non_robot_mask(original[None], before_state, margin=.002)[0]):
        return None
    return {'status': 'known_robot_in_front_of_original_point',
        'expected_ray_depth_m': float(local[2]), 'observed_foreground_depth_m': measured_depth}


def revalidate_after_open(hub, opened, current, anchor, owner, *, failure_evidence=None):
    before_id = opened.get('before_observation_id')
    camera = anchor.get('camera')
    source_step = current['source_step']
    invalidated = hub.journal.data['objects'].get(owner, {}).get('invalidated_at_step')
    if (anchor.get('kind') != 'image_point' or anchor.get('observation_id') != before_id
            or opened.get('owner') != owner or invalidated != source_step
            or opened.get('source_step') != source_step or opened.get('observation_id') != current['observation_id']):
        return None
    before = hub.observations.get(before_id, {}).get(camera)
    after = hub.observations.get(current['observation_id'], {}).get(camera)
    ik = hub.executor.ik
    if before is None or after is None or not hasattr(ik, 'model'):
        return None
    from .observed_clearance import ObservedClearance
    clearance = ObservedClearance(ik)
    before_state = opened['before_state']
    after_state = current['state']

    def non_robot(old, new):
        return (clearance.non_robot_mask(old, before_state, margin=.002)
                & clearance.non_robot_mask(new, after_state, margin=.002))

    try:
        evidence = match_native_patch(before, after, anchor['pixel_xy'], non_robot)
        if evidence is None and failure_evidence is not None:
            occlusion = _robot_occlusion(before, after, anchor['pixel_xy'], clearance, before_state, after_state)
            if occlusion is not None:
                failure_evidence.update(occlusion, original_anchor=anchor, owner=owner,
                    observation_id=current['observation_id'], source_step=source_step)
    finally:
        clearance.set_state(after_state)
    if evidence is None:
        return None
    return {**evidence, 'kind': 'native_point_revalidated_after_open', 'owner': owner,
        'original_anchor': anchor, 'observation_id': current['observation_id'], 'source_step': source_step}
