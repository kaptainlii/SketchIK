from copy import deepcopy
import math
import unittest

from goal_pose import check_parent_goal_representations, REPRESENTATION_TOLERANCE, FLOAT64_EPS
from test_child_stage import example


def receipt_with(quaternion):
    receipt = deepcopy(example()[2])
    row = receipt['steps'][-1]
    # Independent raw records, as in the executor archive.
    for container, key in ((row, 'parameters'),
                           (row['recovery_failure'], 'original_absolute_goal'),
                           (row['result'], 'continuation_goal')):
        container[key] = deepcopy(container[key])
        container[key]['quaternion_xyzw'] = list(quaternion)
    return receipt


class GoalRepresentationTests(unittest.TestCase):
    def test_q_negative_q_and_raw_hashes_preserved(self):
        receipt = receipt_with([.5, .5, .5, .5])
        receipt['steps'][-1]['parameters']['quaternion_xyzw'] = [-.5] * 4
        goal = deepcopy(receipt['steps'][-1]['result']['continuation_goal'])
        before = deepcopy((receipt, goal))
        evidence = check_parent_goal_representations(receipt, goal)
        self.assertEqual((receipt, goal), before)
        self.assertEqual(evidence['representations'][0]['normalized_sign'], -1)
        self.assertFalse(evidence['goal_moved'])
        self.assertNotEqual(evidence['representations'][0]['raw_pose_sha256'],
                            evidence['representations'][-1]['raw_pose_sha256'])

    def test_one_ulp_normalization_not_just_identical_inputs(self):
        raw = [.5, .5, .5, math.nextafter(.5, math.inf)]
        norm = math.hypot(*raw)
        # Use a raw near-unit vector whose norm actually differs from one.
        if norm == 1.:
            raw = [math.nextafter(.5, math.inf)] * 4
            norm = math.hypot(*raw)
        normalized = [x / norm for x in raw]
        self.assertNotEqual(raw, normalized)
        receipt = receipt_with(raw)
        receipt['steps'][-1]['result']['continuation_goal']['quaternion_xyzw'] = normalized
        goal = deepcopy(receipt['steps'][-1]['result']['continuation_goal'])
        evidence = check_parent_goal_representations(receipt, goal)
        self.assertEqual(REPRESENTATION_TOLERANCE, 16 * FLOAT64_EPS)
        self.assertTrue(evidence['equivalent'])
        self.assertFalse(evidence['representations'][0]['raw_pose_exact'])
        self.assertEqual(evidence['authoritative_goal'], goal)

    def test_real_tiny_angle_must_reject_without_dot_acos(self):
        receipt = receipt_with([0., 0., 0., 1.])
        receipt['steps'][-1]['parameters']['quaternion_xyzw'] = [0., 0., math.sin(5e-13), math.cos(5e-13)]
        with self.assertRaisesRegex(ValueError, 'machine roundoff'):
            check_parent_goal_representations(receipt, receipt['steps'][-1]['result']['continuation_goal'])

    def test_xyz_even_one_ulp_is_not_representation_equivalence(self):
        receipt = receipt_with([0., 0., 0., 1.])
        receipt['steps'][-1]['parameters']['position'][0] = math.nextafter(.1, math.inf)
        with self.assertRaisesRegex(ValueError, 'XYZ is not exact'):
            check_parent_goal_representations(receipt, receipt['steps'][-1]['result']['continuation_goal'])

    def test_nonunit_nonfinite_and_bad_shapes_rejected(self):
        for quaternion in ([0., 0., 0., 2.], [0., 0., 0., 1. + 1e-8],
                           [0., 0., 0., 0.], [0., 0., float('nan'), 1.],
                           [0., 0., float('inf'), 1.], [0., 0., 1.], [0., 0., True, 1.]):
            with self.subTest(quaternion=quaternion), self.assertRaises(ValueError):
                receipt = receipt_with(quaternion)
                check_parent_goal_representations(receipt, receipt['steps'][-1]['result']['continuation_goal'])

    def test_metadata_must_retain_authoritative_raw_representation(self):
        receipt = receipt_with([.5] * 4)
        goal = deepcopy(receipt['steps'][-1]['result']['continuation_goal'])
        goal['quaternion_xyzw'] = [-.5] * 4
        with self.assertRaisesRegex(ValueError, 'exact last dispatched'):
            check_parent_goal_representations(receipt, goal)

    def test_optional_continuation_uses_actual_parameters_without_rewriting(self):
        receipt = receipt_with([.5] * 4)
        del receipt['steps'][-1]['result']['continuation_goal']
        goal = receipt['steps'][-1]['parameters']
        self.assertEqual(check_parent_goal_representations(receipt, goal)['authoritative_source'], 'parameters')


if __name__ == '__main__':
    unittest.main()
