"""Candidate-audit acceleration inside the explicitly optional recovery backend.

Reject only points far outside six existing convex planes before evaluating the
unchanged complete plane list. No new shape, voxel size or contact threshold.
"""
import numpy as np

from fast_evidence import FastEvidence, convex_inside_distances


def coarse_convex_inside_distances(local, equations, margin):
    local = np.asarray(local)
    equations = np.asarray(equations)
    if (local.dtype != np.float64 or equations.dtype != np.float64
            or not len(local) or not len(equations)):
        return convex_inside_distances(local, equations, margin)
    # Axis-extreme normals are shape-derived, with no scene/task information.
    indices = np.unique(np.r_[equations[:, :3].argmax(axis=0),
                              equations[:, :3].argmin(axis=0)])
    planes = equations[indices]
    inside = np.zeros(len(local), dtype=bool)
    distances = np.full(len(local), -np.inf)
    for start in range(0, len(local), 4096):
        stop = min(start + 4096, len(local))
        points = local[start:stop]
        with np.errstate(over='ignore', invalid='ignore'):
            value = points @ planes[:, :3].T + planes[:, 3]
            scale = np.abs(points) @ np.abs(planes[:, :3]).T + np.abs(planes[:, 3]) + abs(margin)
            slack = 64 * np.finfo(np.float64).eps * np.maximum(1., scale)
            certain_outside = np.isfinite(value) & np.isfinite(slack) & (value > margin + slack)
        selected = np.flatnonzero(~certain_outside.any(axis=1))
        if not len(selected):
            continue
        accepted, separation = convex_inside_distances(points[selected], equations, margin)
        accepted_indices = start + selected[accepted]
        inside[accepted_indices] = True
        distances[accepted_indices] = separation
    return inside, distances[inside]


class ConservativeEvidence(FastEvidence):
    """Same evidence/point identity API; only convex broad-phase computation differs."""
    def _selected_distances(self, shape, points):
        if shape['kind'] != 7:
            return super()._selected_distances(shape, points)
        index = shape['index']
        local = ((points - self.ik.data.geom_xpos[index])
                 @ self.ik.data.geom_xmat[index].reshape(3, 3))
        return coarse_convex_inside_distances(local, shape['equations'], .004)
