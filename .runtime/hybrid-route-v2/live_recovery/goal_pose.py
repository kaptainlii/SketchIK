"""Machine-roundoff equivalence of *goal representations*, never robot states.

No execution tolerance is used.  Hashes and authoritative values are over the
unmodified inputs; normalization below is only a temporary comparison operand.
"""
from copy import deepcopy
import hashlib
import json
import math
import sys


FLOAT64_EPS = sys.float_info.epsilon
REPRESENTATION_TOLERANCE = 16 * FLOAT64_EPS


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _pose(value):
    pose = {key: deepcopy(value[key]) for key in ('position', 'quaternion_xyzw')}
    for key, size in (('position', 3), ('quaternion_xyzw', 4)):
        if (not isinstance(pose[key], list) or len(pose[key]) != size
                or any(type(v) not in (int, float) or not math.isfinite(v)
                       for v in pose[key])):
            raise ValueError('Complete finite XYZ and xyzw goal required')
    norm = math.hypot(*pose['quaternion_xyzw'])
    if abs(norm - 1.) > REPRESENTATION_TOLERANCE:
        raise ValueError('Machine-near-unit xyzw goal quaternion required')
    return pose, norm


def _compare(value, reference):
    pose, norm = _pose(value)
    target, target_norm = _pose(reference)
    if pose['position'] != target['position']:
        raise ValueError('Original complete failed goal differs: XYZ is not exact')
    a = [v / norm for v in pose['quaternion_xyzw']]
    b = [v / target_norm for v in target['quaternion_xyzw']]
    positive = math.hypot(*(x - y for x, y in zip(a, b)))
    negative = math.hypot(*(x + y for x, y in zip(a, b)))
    chord = min(positive, negative)
    # A dot/acos comparison would round genuine very small angles to zero.
    if chord > REPRESENTATION_TOLERANCE:
        raise ValueError('Original complete failed goal differs: quaternion exceeds machine roundoff')
    return dict(xyz_exact=True, raw_pose_sha256=_digest(pose),
                raw_quaternion_norm=norm, normalized_sign=1 if positive <= negative else -1,
                normalized_quaternion_chord=chord,
                raw_pose_exact=pose == target,
                representation_equivalent=True)


def check_parent_goal_representations(receipt, original_goal):
    """Return immutable-input evidence or raise ValueError before costly geometry.

    ``original_goal`` must retain the exact last dispatched/continuation pose.
    Only the other recorded representations may differ by q sign or normalization
    roundoff.  This helper does not establish motion-failure/source eligibility;
    those existing checks remain the caller's responsibility.
    """
    rows = receipt['steps']
    if (not rows or rows[-1].get('expanded_step_index') != receipt['failed_step_index']):
        raise ValueError('Exact last failed receipt point required for goal comparison')
    failed = rows[-1]
    result = failed['result']
    failure = failed.get('recovery_failure') or {}
    values = [('parameters', failed['parameters'])]
    if failure.get('original_absolute_goal') is not None:
        values.append(('recovery_failure.original_absolute_goal', failure['original_absolute_goal']))
    if result.get('continuation_goal') is not None:
        values.append(('result.continuation_goal', result['continuation_goal']))
    authoritative_source = ('result.continuation_goal' if result.get('continuation_goal') is not None
                            else 'parameters')
    authoritative_value = dict(values)[authoritative_source]
    authoritative_pose, _ = _pose(authoritative_value)
    supplied_pose, _ = _pose(original_goal)
    if supplied_pose != authoritative_pose:
        raise ValueError('original_goal must preserve exact last dispatched/continuation representation')
    evidence = []
    for name, value in values:
        comparison = _compare(value, authoritative_pose)
        evidence.append(dict(source=name, raw_record_sha256=_digest(value), **comparison))
    return dict(schema='sketchik.goal-representation-equivalence.v1',
                equivalent=True, goal_moved=False, xyz_policy='exact_values',
                float64_epsilon=FLOAT64_EPS,
                quaternion_normalized_chord_tolerance=REPRESENTATION_TOLERANCE,
                quaternion_unit_norm_tolerance=REPRESENTATION_TOLERANCE,
                authoritative_source=authoritative_source,
                authoritative_goal=deepcopy(authoritative_pose),
                original_goal_record_sha256=_digest(original_goal),
                parent_receipt_sha256=_digest(receipt), representations=evidence)
