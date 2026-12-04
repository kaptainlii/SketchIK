"""Pure child-stage construction for one proven, executed stopped move.

No prepare_actions, IK, simulator, observation acquisition or execution occurs.
The child is independent of a candidate ID: it can be sealed before selection.
Native joint nodes remain private provider data, never semantic coordinates.
"""
from copy import deepcopy
import hashlib,json,math
from goal_pose import check_parent_goal_representations

STATE_FIELDS=('step','q','position','quaternion_xyzw','finger_joint_names','finger_joint_positions','gripper_command')
RUNTIME_PACKET_KEYS=frozenset({'eef','robot_gripper_geometry','carried_observed_geometry',
    'current_vertical_envelope','observed_surface_clearance','revalidated_native_point',
    'compiled_motion','compiled_pose','parameters','resolved_pose','resolved_parameters',
    'resolved_relative_eef','_resolved_relative_eef','checked_route','execution_receipts',
    'runtime_cache','_runtime_cache'})


def public(value):
    if isinstance(value,dict):return {k:public(v)for k,v in value.items()if k!='official_success'}
    if isinstance(value,list):return [public(v)for v in value]
    return deepcopy(value)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def motion_source(state):return {k:deepcopy(state[k])for k in STATE_FIELDS}
def full_pose(value):
    pose={k:deepcopy(value[k])for k in ['position','quaternion_xyzw']}
    for k,n in [('position',3),('quaternion_xyzw',4)]:
        if not isinstance(pose[k],list)or len(pose[k])!=n or any(type(v)not in(int,float)or not math.isfinite(v)for v in pose[k]):raise ValueError('Complete finite XYZ and xyzw pose required')
    if abs(sum(v*v for v in pose['quaternion_xyzw'])-1)>1e-5:raise ValueError('Unit xyzw quaternion required')
    return pose


def child_contract(stage):
    keys=['semantic_plan','plan','source_step','observation_id','selections','conditions','frozen_packets','cloud_views','locations','needs_observation','child_recovery']
    value={k:deepcopy(stage[k])for k in keys}
    value['child_recovery'].pop('frozen_child_contract_sha256',None)
    return value


def _fresh_packet(packet):
    """Keep frozen public references, discard per-runtime geometry/resolutions."""
    def strip(value):
        if isinstance(value,dict):return {k:strip(v)for k,v in value.items()if k not in RUNTIME_PACKET_KEYS and not k.startswith('_')and k!='official_success'}
        if isinstance(value,list):return [strip(v)for v in value]
        return deepcopy(value)
    result=strip(packet)
    provenance={k:result.pop(k)for k in ['source_step','observation_id']if k in result}
    if provenance:result['frozen_grounding_provenance']=provenance
    return result


def _build(parent_plan,binding,receipt,actual,metadata):
    if binding['semantic_plan']!=parent_plan:raise ValueError('Parent semantic plan differs from frozen binding')
    if binding.get('needs_observation'):raise ValueError('Parent has an unbound selection')
    state=public(actual);motion_source(state);full_pose(state)
    if type(state['step'])is not int or state.get('done')or type(state['gripper_command'])not in(int,float)or not math.isfinite(state['gripper_command']):raise ValueError('A live stop with finite unchanged gripper command is required')
    if len(state['q'])!=7 or any(not math.isfinite(v)for v in state['q']):raise ValueError('Seven finite actual joints required')
    if not state['finger_joint_names']or len(state['finger_joint_positions'])!=len(state['finger_joint_names']):raise ValueError('Actual finger state required')
    if metadata['source_state_sha256']!=digest(state):raise ValueError('Selected namespace belongs to another public source')
    if metadata.get('source_step',state['step'])!=state['step']:raise ValueError('Metadata source step differs')
    index=receipt['failed_step_index'];steps=binding['plan']['steps'];count=len(steps)
    if type(index)is not int or not 0<=index<count:raise ValueError('Exact failed expanded index required')
    for name in ['selections','conditions','locations','frozen_packets','cloud_views']:
        if len(binding[name])!=count:raise ValueError('Incomplete frozen expanded mapping: '+name)
    location=binding['locations'][index]
    if not all(k in location for k in ['semantic_step_index','waypoint_index','grounding_source_step']):raise ValueError('Exact parent semantic/point/source mapping required')
    semantic=location['semantic_step_index'];point=location['waypoint_index']
    if type(semantic)is not int or type(point)is not int or not 0<=semantic<len(parent_plan['steps'])or point<0:raise ValueError('Invalid original point mapping')
    indices=[loc['waypoint_index']for loc in binding['locations']if loc.get('semantic_step_index')==semantic]
    if indices!=list(range(len(indices))):raise ValueError('Parent original waypoint indices are not contiguous')
    if receipt.get('failed_location')!=location:raise ValueError('Receipt failed location differs from frozen point')
    if steps[index]!=parent_plan['steps'][semantic]or steps[index]['primitive']!='move':raise ValueError('Only an exact original move point is supported')
    if 'linear_push'in steps[index]:raise ValueError('Continuous contact/linear_push semantics need their original execution path')
    rows=receipt['steps']
    if [r.get('expanded_step_index')for r in rows]!=list(range(index+1)):raise ValueError('Actual contiguous completed prefix plus current failure required')
    for i,row in enumerate(rows):
        if row.get('location')!=binding['locations'][i]or row.get('primitive')!=steps[i]['primitive']:raise ValueError('Receipt/parent point mapping changed')
        if i<index and(row.get('completed')is not True or row.get('recovery_failure')or row.get('episode_ended')or row.get('result',{}).get('episode_ended')or(row['primitive']in ['move','rotate_roll','rotate_pitch','rotate_yaw']and row.get('result',{}).get('converged')is not True)):
            raise ValueError('Earlier parent point is not proven complete')
    failed=rows[-1];result=failed['result'];failure=failed.get('recovery_failure')or{}
    if result.get('episode_ended')or result.get('converged')is not False or type(result.get('actions'))is not int or result['actions']<=0:raise ValueError('An actually executed motion failure is required')
    if failure.get('failure_stage','motion')!='motion' or failure.get('executed',True)is not True:raise ValueError('Not an executed motion-stage failure')
    if motion_source(result['state'])!=motion_source(state)or receipt.get('source_step')!=state['step']:raise ValueError('Actual stop differs from failure receipt')
    goal=full_pose(metadata['original_goal'])
    goal_representations=check_parent_goal_representations(receipt,metadata['original_goal'])
    condition=binding['conditions'][index]
    if condition.get('kind','always')not in ['always','previous_motion_converged']:raise ValueError('Parent failed condition needs new semantic evidence')
    if condition.get('kind')=='previous_motion_converged':
        prior=[r for r in rows[:-1]if r['primitive']in ['move','rotate_roll','rotate_pitch','rotate_yaw']]
        if not prior or prior[-1]['result'].get('converged')is not True:raise ValueError('Failed point parent convergence prerequisite is not proven')
    observation=metadata.get('observation_id',receipt.get('observation_id'))
    if not isinstance(observation,str)or not observation:raise ValueError('Actual stopped observation identity required')
    if metadata.get('observation_source_step',state['step'])!=state['step']:raise ValueError('Stopped observation source differs')
    # Two internal moves each have one expanded point. Original suffix move
    # groups and original per-point indices remain intact: flattening them into
    # unrelated semantic moves would change endpoint slack/placement semantics.
    old_indices=[index,index]+list(range(index+1,count));phases=['self_motion','approach']+[None]*(count-index-1)
    child_steps=[deepcopy(steps[i])for i in old_indices]
    suffix_semantics=[]
    for old in range(index+1,count):
        original_semantic=binding['locations'][old]['semantic_step_index']
        if original_semantic not in suffix_semantics:suffix_semantics.append(original_semantic)
    suffix_map={old:new+2 for new,old in enumerate(suffix_semantics)}
    plan=deepcopy(parent_plan);plan['source_step']=state['step'];plan['steps']=[deepcopy(steps[index]),deepcopy(steps[index])]+[deepcopy(parent_plan['steps'][old])for old in suffix_semantics]
    selections=[full_pose(state),goal]+[deepcopy(binding['selections'][i])for i in range(index+1,count)]
    conditions=[{'kind':'always'},{'kind':'previous_motion_converged'}]+[deepcopy(binding['conditions'][i])for i in range(index+1,count)]
    locations=[]
    for child_index,(old,phase)in enumerate(zip(old_indices,phases)):
        original=deepcopy(binding['locations'][old]);loc=dict(semantic_step_index=child_index if phase else suffix_map[original['semantic_step_index']],waypoint_index=0 if phase else original['waypoint_index'],grounding_source_step=state['step']if phase else original['grounding_source_step'],original_expanded_step_index=old,original_location=original,original_selection=deepcopy(binding['selections'][old]),parent_condition=deepcopy(binding['conditions'][old]))
        if phase:loc['native_recovery_phase']=phase
        locations.append(loc)
    provenance=dict(schema='sketchik.child-nullspace-recovery.v1',parent_semantic_plan=deepcopy(parent_plan),parent_expanded_plan=deepcopy(binding['plan']),parent_failure_receipt=public(receipt),parent_failed_expanded_index=index,parent_failed_location=deepcopy(location),completed_parent_prefix_indices=list(range(index)),consumed_only_parent_failed_index=index,original_goal=goal,actual_source_state=state,source_state_sha256=digest(state),candidate_manifest_sha256=metadata['candidate_manifest_sha256'],internal_indices=[0,1],original_suffix_start=2,original_failed_result_unchanged=True,conditions_scope='Internal ordering is new; parent prerequisites are proven and retained per-point. Original suffix conditions are unchanged.')
    provenance['goal_representation_equivalence']=goal_representations
    expanded=deepcopy(plan);expanded['steps']=child_steps
    stage=dict(semantic_plan=deepcopy(plan),plan=expanded,source_step=state['step'],observation_id=observation,selections=selections,conditions=conditions,frozen_packets=[_fresh_packet(binding['frozen_packets'][i])for i in old_indices],cloud_views=[deepcopy(binding['cloud_views'][i])for i in old_indices],locations=locations,execution_receipts=[],needs_observation=False,child_recovery=provenance)
    stage['child_recovery']['frozen_child_contract_sha256']=digest(child_contract(stage))
    result=dict(decision='prepared',plan=plan,stage=stage)
    result['plan_sha256']=digest(plan);result['stage_sha256']=digest(stage)
    return result


def build_child_stage(parent_plan,frozen_binding,failure_receipt,actual_state,selected_metadata):
    """Return a complete sealed child or explicit defer, never a partial stage.

    selected_metadata requires source_state_sha256 (GT-stripped full actual
    state), candidate_manifest_sha256 and original_goal. Candidate ID is ignored
    here so every candidate in one strategy namespace shares the preselection
    plan. Numeric joint nodes/arrays belong only to the private provider.
    """
    try:return _build(parent_plan,frozen_binding,failure_receipt,actual_state,selected_metadata)
    except(KeyError,ValueError,TypeError,IndexError,OverflowError)as exc:return dict(decision='defer',reason=str(exc),actions=0)
