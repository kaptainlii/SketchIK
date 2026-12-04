from copy import deepcopy
import math
import unittest
from child_stage import build_child_stage,digest,public


def example(gripper=1.):
    state=dict(step=40,q=[0.]*7,position=[.1,.2,.3],quaternion_xyzw=[0.,0.,0.,1.],finger_joint_names=['left','right'],finger_joint_positions=[.01,-.01],gripper_command=gripper,done=False)
    goal=dict(position=[.1,.2,.29],quaternion_xyzw=[0.,0.,0.,1.])
    move=dict(primitive='move',target_id='item',reference_target_id='fixture',intent='Place selected item',camera='agentview')
    opening=dict(primitive='set_gripper',target_id='item',command='open',intent='Release')
    withdraw=dict(primitive='move',target_id='item',reference_target_id='fixture',intent='Exit')
    plan=dict(source_step=0,subtask='Original task',steps=[move,opening,withdraw],hard_constraints=[dict(target_id='item',orientation='original')],preferences=['Gentle'],expected_effects=['Release'],object_goals=[dict(target_id='item',relation='supported')],custom_semantics={'keep':[1,2]})
    selection=dict(anchor={'kind':'cloud_point','view_id':'original','group_id':2,'pixel_xy':[3,4]},reference='held_bottom',offset_m=[0,0,.1],offset_frame='world',orientation='preserve')
    relative=dict(anchor={'kind':'current_eef'},reference='eef',offset_m=[0,0,.13],offset_frame='world',orientation='preserve')
    locations=[dict(semantic_step_index=s,waypoint_index=p,grounding_source_step=0)for s,p in [(0,0),(0,1),(1,0),(2,0)]]
    packet=dict(source_step=0,observation_id='old',eef={'position':['stale']},operation_reference_target_id='fixture',cloud_views=[dict(view_id='original')],robot_gripper_geometry={'stale':True},runtime_cache={'resolved_relative_eef':goal},carried_observed_geometry={'old':True},nested={'resolved_pose':goal,'raw_public':'keep'})
    stage=dict(semantic_plan=deepcopy(plan),plan={**deepcopy(plan),'steps':[deepcopy(move),deepcopy(move),deepcopy(opening),deepcopy(withdraw)]},source_step=0,observation_id='old',selections=[deepcopy(selection),deepcopy(selection),{'command':'open'},relative],conditions=[{'kind':'always'},{'kind':'previous_motion_converged'},{'kind':'always'},{'kind':'always'}],locations=locations,frozen_packets=[deepcopy(packet)for _ in range(4)],cloud_views=[[{'view_id':'original','source_step':0}]for _ in range(4)],execution_receipts=[{'old_cache':True}],_resolved_relative_eef=goal,needs_observation=False)
    previous={**deepcopy(state),'step':10}
    rows=[dict(completed=True,expanded_step_index=0,primitive='move',location=locations[0],parameters=goal,result=dict(converged=True,actions=10,state=previous)),dict(expanded_step_index=1,primitive='move',location=locations[1],parameters=goal,result=dict(converged=False,actions=30,state=deepcopy(state),continuation_goal=goal),recovery_failure=dict(failure_stage='motion',executed=True,original_absolute_goal=goal))]
    receipt=dict(steps=rows,failed_step_index=1,failed_location=locations[1],source_step=40,observation_id='stopped',commands_completed=False,remaining_suffix_executed=False)
    metadata=dict(source_state_sha256=digest(state),candidate_manifest_sha256='a'*64,original_goal=goal,source_step=40)
    return plan,stage,receipt,state,metadata


class ChildStageTests(unittest.TestCase):
    def test_complete_new_plan_preserves_semantics_and_original_suffix(self):
        args=example();before=deepcopy(args);out=build_child_stage(*args);self.assertEqual(out['decision'],'prepared')
        plan,stage=out['plan'],out['stage'];self.assertEqual(stage['semantic_plan'],plan);self.assertEqual(stage['plan'],plan)
        for key in ['hard_constraints','preferences','expected_effects','object_goals','custom_semantics','subtask']:self.assertEqual(plan[key],args[0][key])
        self.assertEqual(plan['source_step'],40);self.assertEqual(len(plan['steps']),4)
        self.assertEqual(stage['selections'][:2],[{k:args[3][k]for k in ['position','quaternion_xyzw']},args[4]['original_goal']])
        self.assertEqual(stage['selections'][2:],args[1]['selections'][2:]);self.assertEqual(stage['conditions'][2:],args[1]['conditions'][2:])
        self.assertEqual(stage['execution_receipts'],[]);self.assertEqual(stage['child_recovery']['completed_parent_prefix_indices'],[0]);self.assertEqual(args,before)
        for i,old in enumerate([1,1,2,3]):
            self.assertEqual(stage['locations'][i]['original_location'],args[1]['locations'][old]);self.assertEqual(stage['locations'][i]['original_selection'],args[1]['selections'][old]);self.assertEqual(stage['locations'][i]['parent_condition'],args[1]['conditions'][old])

    def test_plan_is_identical_before_and_after_id_choice(self):
        args=list(example());a=build_child_stage(*args);args[4]['candidate_id']='other-numeric-branch';b=build_child_stage(*args)
        self.assertEqual(a,b);self.assertEqual(a['plan_sha256'],digest(a['plan']));self.assertEqual(a['stage_sha256'],digest(a['stage']))

    def test_old_runtime_resolved_relative_and_geometry_are_not_copied(self):
        args=example();stage=build_child_stage(*args)['stage'];self.assertNotIn('_resolved_relative_eef',stage)
        for packet in stage['frozen_packets']:
            for key in ['eef','robot_gripper_geometry','runtime_cache','carried_observed_geometry','source_step','observation_id']:self.assertNotIn(key,packet)
            self.assertEqual(packet['nested'],{'raw_public':'keep'});self.assertEqual(packet['frozen_grounding_provenance'],{'source_step':0,'observation_id':'old'})
        self.assertEqual(stage['selections'][-1]['anchor'],{'kind':'current_eef'});self.assertNotIn('position',stage['selections'][-1])

    def test_unmatched_source_goal_location_prefix_or_condition_defers(self):
        mutations=[lambda a:a[4].update(source_state_sha256='bad'),lambda a:a[4].update(original_goal=dict(position=[.8,.2,.3],quaternion_xyzw=[0.,0.,0.,1.])),lambda a:a[2]['failed_location'].update(waypoint_index=9),lambda a:a[2]['steps'][0]['result'].update(converged=False),lambda a:a[1]['conditions'][1].update(kind='visual_check'),lambda a:a[2]['steps'][1]['result'].update(actions=0),lambda a:a[2]['steps'][1]['recovery_failure'].update(failure_stage='ik_path'),lambda a:a[2]['steps'][1]['result']['state'].update(gripper_command=-1.)]
        for mutate in mutations:
            args=list(deepcopy(example()));mutate(args);out=build_child_stage(*args);self.assertEqual(out['decision'],'defer');self.assertNotIn('stage',out)

    def test_open_gripper_and_normal_non_always_suffix_are_preserved(self):
        args=list(example(gripper=-1.));args[1]['conditions'][2]={'kind':'previous_motion_converged'}
        out=build_child_stage(*args);self.assertEqual(out['decision'],'prepared');self.assertEqual(out['stage']['conditions'][2],{'kind':'previous_motion_converged'})

    def test_public_boundary_excludes_only_evaluator_truth(self):
        args=list(example());args[3]['official_success']=True;out=build_child_stage(*args);self.assertEqual(out['decision'],'prepared');self.assertNotIn('official_success',out['stage']['child_recovery']['actual_source_state'])

    def test_native_motion_fields_namespace_preserves_its_original_hash(self):
        from child_stage import motion_source
        args=list(example());args[3]=motion_source(args[3]);args[4]['source_state_sha256']=digest(args[3])
        out=build_child_stage(*args);self.assertEqual(out['decision'],'prepared');self.assertEqual(out['stage']['child_recovery']['source_state_sha256'],args[4]['source_state_sha256'])

    def test_suffix_multiwaypoint_semantic_group_is_not_flattened_or_reresolved(self):
        args=list(example());stage=args[1];relative=deepcopy(stage['selections'][-1]);relative['offset_m']=[0,0,.05]
        stage['plan']['steps'].append(deepcopy(stage['plan']['steps'][-1]));stage['locations'].append(dict(semantic_step_index=2,waypoint_index=1,grounding_source_step=0));stage['selections'].append(relative);stage['conditions'].append({'kind':'previous_motion_converged'});stage['frozen_packets'].append(deepcopy(stage['frozen_packets'][-1]));stage['cloud_views'].append(deepcopy(stage['cloud_views'][-1]))
        out=build_child_stage(*args);self.assertEqual(out['decision'],'prepared');self.assertEqual(out['plan'],out['stage']['semantic_plan']);self.assertEqual(len(out['plan']['steps']),4);self.assertEqual(len(out['stage']['plan']['steps']),5)
        last=out['stage']['locations'][-2:];self.assertEqual([x['semantic_step_index']for x in last],[3,3]);self.assertEqual([x['waypoint_index']for x in last],[0,1]);self.assertEqual(out['stage']['selections'][-2:],stage['selections'][-2:]);self.assertEqual(out['stage']['conditions'][-2:],stage['conditions'][-2:])

    def test_continuous_contact_primitive_semantics_defer(self):
        args=list(example());args[0]['steps'][0]['linear_push']={'direction':'original'};args[1]['semantic_plan']=deepcopy(args[0]);args[1]['plan']['steps'][0]['linear_push']={'direction':'original'};args[1]['plan']['steps'][1]['linear_push']={'direction':'original'}
        self.assertEqual(build_child_stage(*args)['decision'],'defer')

    def test_roundoff_only_goal_representation_preserves_raw_parent_and_goal(self):
        args=list(deepcopy(example()))
        row=args[2]['steps'][-1]
        raw=[math.nextafter(.5,math.inf)]*4
        for value in [row['parameters'],row['recovery_failure']['original_absolute_goal']]:
            value['quaternion_xyzw']=list(raw)
        actual_goal={'position':list(row['parameters']['position']),'quaternion_xyzw':[v/math.hypot(*raw)for v in raw]}
        row['result']['continuation_goal']=deepcopy(actual_goal);args[4]['original_goal']=deepcopy(actual_goal)
        before=deepcopy(args);out=build_child_stage(*args)
        self.assertEqual(out['decision'],'prepared');self.assertEqual(args,before)
        self.assertEqual(out['stage']['selections'][1],actual_goal)
        provenance=out['stage']['child_recovery']
        self.assertEqual(provenance['parent_failure_receipt'],args[2])
        self.assertEqual(provenance['goal_representation_equivalence']['parent_receipt_sha256'],digest(args[2]))
        self.assertFalse(provenance['goal_representation_equivalence']['goal_moved'])
        self.assertNotEqual(provenance['goal_representation_equivalence']['representations'][0]['raw_pose_sha256'],provenance['goal_representation_equivalence']['representations'][-1]['raw_pose_sha256'])

    def test_tiny_real_goal_change_still_defers(self):
        args=list(deepcopy(example()));row=args[2]['steps'][-1];row['parameters']=deepcopy(row['parameters']);row['parameters']['quaternion_xyzw']=[0.,0.,math.sin(5e-13),math.cos(5e-13)]
        self.assertEqual(build_child_stage(*args)['decision'],'defer')


if __name__=='__main__':unittest.main()
