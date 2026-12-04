"""Independently measured visible body and moving-part surface patches."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from .observation_reference import reference_properties
from .observed_dimensions import observed_surface_ranges
from .tools import obj


def part_surface_schema(identity):
    properties = reference_properties()
    return {'type': 'array', 'minItems': 1, 'maxItems': 8,
        'description': 'Outline separate visible patches of the named body or moving part. '
            'Use several polygons for a frame with a hole. Leave hidden areas and other parts outside the polygons.',
        'items': obj({'object_id': identity, 'observation_id': properties['observation_id'],
            'camera': properties['camera'],
            'polygon_xy': {'type': 'array', 'minItems': 3, 'maxItems': 12,
                'items': properties['rim_pixels_xy']['items']}},
            ['object_id', 'observation_id', 'camera', 'polygon_xy'])}


def _polygon_samples(source):
    frame = source['frame']
    depth = np.asarray(frame['depth_m']).squeeze()
    height, width = depth.shape
    polygon = np.asarray(source['polygon_xy'])
    if (len(np.unique(polygon, axis=0)) < 3
            or np.any(polygon < 0) or np.any(polygon >= [width, height])):
        raise ValueError('Part polygon must span the interior of a visible patch in the native image')
    image = Image.new('1', (width, height))
    ImageDraw.Draw(image).polygon([tuple(point) for point in polygon], fill=1)
    mask = binary_erosion(np.asarray(image), iterations=1) & np.isfinite(depth) & (depth > 0)
    y, x = np.nonzero(mask)
    rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(frame['K']).T
    transform = np.asarray(frame['world_from_camera'])
    return (rays * depth[y, x, None]) @ transform[:3, :3].T + transform[:3, 3]


def measure_part_surfaces(inputs, *, frame_filter=None):
    """Back-project only explicit visible part patches, without inferring identity."""
    grouped, sources = defaultdict(list), defaultdict(list)
    for source in inputs:
        identity = source['object_id']
        world = _polygon_samples(source)
        if frame_filter is not None:
            world = world[frame_filter(source, world)]
        if len(world) < 8:
            raise ValueError('Part polygon has too few observed depth samples after edge and robot filtering')
        grouped[identity].append(world)
        sources[identity].append({key: source[key] for key in ('observation_id', 'camera', 'polygon_xy')}
            | {'source_step': source['frame']['step']})
    points = {identity: np.concatenate(patches) for identity, patches in grouped.items()}
    trees = {identity: cKDTree(samples) for identity, samples in points.items()}
    records = {}
    for identity, samples in points.items():
        # Near the hinge/touching region, do not assign a measured sample to two parts.
        unique = np.ones(len(samples), dtype=bool)
        for other, tree in trees.items():
            if other != identity:
                distance, _ = tree.query(samples, distance_upper_bound=.003)
                unique &= ~np.isfinite(distance)
        kept = samples[unique]
        steps = sorted({source['source_step'] for source in sources[identity]})
        record = {'sources': sources[identity], 'source_steps': steps,
            'scope': 'A-labelled visible patches only. Unseen shape and thickness are unknown.',
            'status': 'visible_partial' if len(kept) >= 8 else 'part_labels_overlap_or_insufficient',
            'observed_bounds_world_m': None, 'sample_ranges_world_m': []}
        if len(kept) >= 8:
            bounds = np.stack([kept.min(axis=0), kept.max(axis=0)])
            ranges = observed_surface_ranges(kept, bounds, steps, kind='labelled_visible_part')
            record.update(observed_bounds_world_m=bounds.tolist(),
                sample_ranges_world_m=ranges['sample_ranges_world_m'],
                bounds_order=ranges['bounds_order'], omitted_supported_cells=ranges['omitted_supported_cells'])
        records[identity] = record
    # Even ambiguous samples should be excluded from inward-wall fitting when
    # they were also marked as a separate part.
    return records, points
