"""Private one-consumption native preparation for a standard child stage.

No robot.step, gripper, execute_sketch or execute_prepared_motion call occurs.
The caller's standard run_step owns dispatch, actual contact checks, recording,
T2 escalation and terminal completion. Injected numerical functions must be
sealed runtime dependencies, not model tools or arbitrary candidate generators.
"""
from copy import deepcopy
from pathlib import Path
import hashlib,json,math
import numpy as np
from sketchik.motion_record import source_state,record_digest,validate_motion
from child_stage import public,digest,full_pose,child_contract


class NativeProviderUnavailable(ValueError):
    """Refuse before dispatch; the standard runner must not use generic T1."""


def array_sha(values):return hashlib.sha256(np.asarray(values,dtype=np.float64).tobytes()).hexdigest()
def _same(a,b):return source_state(a)==source_state(b)


def combine_guards(*guards):
    guards=[g for g in guards if g is not None]
    if not guards:return None
    def check(state):
        found=[deepcopy(value)for guard in guards if(value:=guard(state))is not None]
        if not found:return None
        if len(found)==1:return found[0]
        return dict(reason='Multiple existing/native stop guards reported evidence',guard_evidence=found)
    return check


class NativeProvider:
    def __init__(self,executor,manifest,candidate_id,native_artifact_bytes,actual_source,*,
                 expected_manifest_sha256,compile_self_motion,actual_hold_guard,
                 phase_complete,compile_actual_approach,approach_complete,
                 on_actual_pre,audit_actual_approach=None,existing_stop_guard=None,expected_child_stage_sha256=None):
        self.executor=executor;self.manifest=deepcopy(manifest);self.source=public(actual_source)
        self._self_compile=compile_self_motion;self._hold=actual_hold_guard;self._phase_complete=phase_complete
        self._approach_compile=compile_actual_approach;self._approach_complete=approach_complete
        self._save_pre=on_actual_pre;self._audit_pre=audit_actual_approach;self._existing_guard=existing_stop_guard
        self._prepared={};self._completed={};self._failed=False;self._stage_hash=None;self._pre=None
        self._expected_child_stage_sha=expected_child_stage_sha256
        if record_digest(self.manifest)!=expected_manifest_sha256:raise NativeProviderUnavailable('Candidate manifest seal differs')
        self.manifest_hash=expected_manifest_sha256
        if self.manifest['source_state_sha256']!=digest(self.source)or self.manifest['source_step']!=self.source['step']:raise NativeProviderUnavailable('Manifest belongs to another actual public source')
        if self.source.get('done')or type(self.source['gripper_command'])not in(int,float)or not math.isfinite(self.source['gripper_command']):raise NativeProviderUnavailable('Live source with finite unchanged gripper command required')
        self.goal=full_pose(self.manifest['original_goal'])
        choices=[c for c in self.manifest['candidates']if c['candidate_id']==candidate_id]
        if len(choices)!=1:raise NativeProviderUnavailable('Exactly one sealed selected candidate required')
        self.candidate=choices[0]
        if 'display_candidate_ids'in self.manifest and candidate_id not in self.manifest['display_candidate_ids']:raise NativeProviderUnavailable('Selected ID was not in the sealed displayed pool')
        if self.candidate['original_goal']!=self.goal or self.candidate.get('phase2_dispatchable')is not False:raise NativeProviderUnavailable('Original goal or actual-entry-only strategy differs')
        if self.manifest.get('actual_phase1_boundary_must_recompile')is not True or self.manifest.get('phase2_dispatchable')is not False:raise NativeProviderUnavailable('Predicted approach must be undispatchable')
        if not isinstance(native_artifact_bytes,bytes):raise NativeProviderUnavailable('Original sealed native file bytes required')
        if hashlib.sha256(native_artifact_bytes).hexdigest()!=self.candidate['phase1_file_sha256']:raise NativeProviderUnavailable('Original phase1 file SHA differs')
        for alias in ['phase1_native_file_sha256','compiled_file_sha256']:
            if alias in self.candidate and self.candidate[alias]!=self.candidate['phase1_file_sha256']:raise NativeProviderUnavailable('Native file hash aliases contradict')
        native=json.loads(native_artifact_bytes);self._original=native
        if record_digest({k:v for k,v in native.items()if k!='artifact_id'})!=native['artifact_id']:raise NativeProviderUnavailable('Original native artifact seal differs')
        if native['source_state']!=source_state(self.source):raise NativeProviderUnavailable('Original native source differs')
        self._nodes=deepcopy(native['planned']['continuous_joint_nodes']);self._array=deepcopy(native['trajectory'])
        q=np.asarray(self._array,float)
        if q.ndim!=2 or q.shape[1]!=len(self.source['q'])or not np.isfinite(q).all():raise NativeProviderUnavailable('Invalid finite native joint array')
        if len(q)!=self.candidate['phase1_native_commands']or array_sha(q)!=self.candidate['phase1_array_sha256']:raise NativeProviderUnavailable('Selected phase1 array differs')
        if self.candidate.get('phase1_trajectory_sha256',digest(self._array))!=digest(self._array):raise NativeProviderUnavailable('Canonical native trajectory hash contradicts array bytes')
        if 'phase1_qnodes'in self.candidate and self.candidate['phase1_qnodes']!=self._nodes:raise NativeProviderUnavailable('Manifest node list contradicts selected native nodes')
        if digest(self._nodes)!=self.candidate['phase1_nodes_sha256']or len(self._nodes)!=self.candidate['requested_node']:raise NativeProviderUnavailable('Selected continuation nodes differ')
        if self._nodes[-1]!=self._array[-1]or native['planned']['joint_target_final']!=self._nodes[-1]or self.candidate['pre_q']!=self._nodes[-1]:raise NativeProviderUnavailable('Selected final configuration differs')
        if full_pose(dict(position=native['planned']['target_position'],quaternion_xyzw=native['planned']['target_quaternion_xyzw']))!=full_pose(self.source):raise NativeProviderUnavailable('Preconfiguration must retain complete actual source pose')
        if not callable(on_actual_pre):raise NativeProviderUnavailable('A real-pre snapshot callback is mandatory')

    def _bind(self,stage):
        if record_digest(self.manifest)!=self.manifest_hash:raise NativeProviderUnavailable('Private selected manifest changed after admission')
        info=stage.get('child_recovery')or{}
        if info.get('source_state_sha256')!=digest(self.source)or info.get('candidate_manifest_sha256')!=self.manifest_hash or info.get('original_goal')!=self.goal or info.get('internal_indices')!=[0,1]:raise NativeProviderUnavailable('Child strategy/source/goal binding differs')
        if stage['semantic_plan']['source_step']!=self.source['step']or stage['source_step']!=self.source['step']:raise NativeProviderUnavailable('Child source step differs')
        if info.get('frozen_child_contract_sha256')!=digest(child_contract(stage)):raise NativeProviderUnavailable('Sealed child contract changed before preparation')
        stable={k:stage[k]for k in ['semantic_plan','plan','source_step','observation_id','selections','conditions','frozen_packets','cloud_views','locations','needs_observation','child_recovery']}
        if self._expected_child_stage_sha is not None and digest({**stable,'execution_receipts':[]})!=self._expected_child_stage_sha:raise NativeProviderUnavailable('Externally sealed child stage differs')
        seal=digest(stable)
        if self._stage_hash is None:self._stage_hash=seal
        elif seal!=self._stage_hash:raise NativeProviderUnavailable('Child plan or frozen provenance changed')
        if [stage['locations'][i].get('native_recovery_phase')for i in [0,1]]!=['self_motion','approach']:raise NativeProviderUnavailable('Child phase mapping differs')
        if stage['selections'][:2]!=[full_pose(self.source),self.goal]:raise NativeProviderUnavailable('Child complete internal poses differ')

    def _compiled(self,artifact,phase,stage,index):
        state=self.executor.robot.state();validate_motion(artifact,state,id(self.executor))
        target=full_pose(dict(position=artifact['planned']['target_position'],quaternion_xyzw=artifact['planned']['target_quaternion_xyzw']))
        expected=full_pose(self.source)if phase=='self_motion'else self.goal
        if target!=expected or artifact['planned']['gripper_command']!=state['gripper_command']:raise NativeProviderUnavailable('Native complete target/gripper command differs')
        return dict(parameters=deepcopy(target),compiled_motion=artifact,needs_observation=False,checked_route=None,
            audit=dict(compiled_pose=deepcopy(target),source_step=state['step'],execution_source_step=state['step'],native_provider_phase=phase,original_goal=deepcopy(self.goal),candidate_id=self.candidate['candidate_id'],candidate_manifest_sha256=self.manifest_hash,original_location=deepcopy(stage['locations'][index]['original_location'])),
            check=dict(ik_pass=True,path_checked=True,collision_checked=False),parameter_source='sealed_native_child_provider',experimental_native_recovery=True,no_generic_T1=True)

    def prepare(self,stage,index,description,folder):
        """None for original suffix, or a trusted standard-dispatch preparation.

        complete(result,artifact,state) returns bool. It records private phase
        completion only; on_actual_pre(state,folder) must save native dual RGBD,
        q/fingers and return {state, native_dual_RGBD_saved:True}. Geometry audit
        callbacks are soft evidence and cannot replace/modify the native array.
        Errors are refusal, never permission to fall back to ordinary IK/T1.
        """
        if not stage.get('child_recovery'):return None
        self._bind(stage)
        if self._failed:raise NativeProviderUnavailable('A native child phase failed; original suffix is blocked')
        if index not in [0,1]:
            if self._completed.get(1)is not True:raise NativeProviderUnavailable('Original suffix requires complete actual goal phase')
            return None
        if index in self._prepared:raise NativeProviderUnavailable('Native child phase was already prepared/consumed')
        state=public(self.executor.robot.state())
        if state.get('done')or description['source_step']!=state['step']:raise NativeProviderUnavailable('Current live step observation required')
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        try:
            if index==0:
                if not _same(state,self.source):raise NativeProviderUnavailable('Actual source changed before phase1')
                artifact=self._self_compile(self.executor,deepcopy(self._nodes),expected_source=deepcopy(self.source),settle_steps=self._original['settle_steps'],expected_nodes_sha256=digest(self._nodes),expected_trajectory_sha256=digest(self._array))
                if artifact['trajectory']!=self._array or array_sha(artifact['trajectory'])!=self.candidate['phase1_array_sha256']:raise NativeProviderUnavailable('Re-sealed native commands changed')
                guard=combine_guards(self._hold(self.source),self._existing_guard);phase='self_motion'
            else:
                if self._completed.get(0)is not True or self._pre is None:raise NativeProviderUnavailable('Actual complete pre and saved native images required before approach compilation')
                if not _same(state,self._pre['state']):raise NativeProviderUnavailable('Measured pre changed before actual goal compilation')
                # Deliberately never read any predicted phase2 artifact/array.
                compiled=self._approach_compile(self.executor,deepcopy(state),deepcopy(self.goal))
                if compiled.get('status')!='compiled_from_actual_pre':raise NativeProviderUnavailable('Actual-pre goal approach could not compile')
                artifact=compiled['artifact'];audit=compiled['native_FK_audit']
                if audit.get('all_finite_and_actual_joint_limits')is not True or audit.get('native_configurations')!=len(artifact['trajectory']):raise NativeProviderUnavailable('Complete actual native FK/limit audit required')
                (folder/'actual-native-compilation.json').write_text(json.dumps(public(compiled),indent=2,allow_nan=False)+'\n')
                if self._audit_pre is not None:
                    before=digest(artifact);self._audit_pre(deepcopy(state),deepcopy(self._pre),deepcopy(compiled),folder)
                    if digest(artifact)!=before:raise NativeProviderUnavailable('Soft audit altered native artifact')
                if not _same(self.executor.robot.state(),state):raise NativeProviderUnavailable('Actual pre changed during compilation/soft audit')
                guard=self._existing_guard;phase='approach'
            prepared=self._compiled(artifact,phase,stage,index)
        except Exception:
            self._failed=True
            raise
        # Preserve the exact real-entry body before standard dispatch. Its
        # in-memory seal alone is insufficient for later independent review.
        (folder/'prepared-native-motion.json').write_text(json.dumps(artifact,indent=2,allow_nan=False)+'\n')
        self._prepared[index]=deepcopy(artifact)
        (folder/'native-provider-preparation.json').write_text(json.dumps(dict(phase=phase,source_state=source_state(state),candidate_id=self.candidate['candidate_id'],manifest_sha256=self.manifest_hash,artifact_id=artifact['artifact_id'],array_sha256=array_sha(artifact['trajectory']),no_generic_T1=True),indent=2)+'\n')
        def complete(result,sent_artifact,actual_state):
            if self._failed or index in self._completed:return False
            if sent_artifact!=self._prepared[index]or not _same(actual_state,self.executor.robot.state()):self._failed=True;return False
            if(result.get('converged')is not True or result.get('stop_evidence')is not None
                or actual_state.get('done')or result.get('episode_ended')
                or not _same(result.get('state',{}),actual_state)
                or result.get('actions')!=actual_state['step']-sent_artifact['source_state']['step']
                or result.get('actions',0)<len(sent_artifact['trajectory'])
                or result.get('tracking',{}).get('final_goal_commanded')is not True):
                self._failed=True;self._completed[index]=False;return False
            fn=self._phase_complete if index==0 else self._approach_complete
            okay=fn(result,sent_artifact,actual_state,episode_ended=bool(getattr(self.executor.robot,'done',False)))
            if okay is not True:self._failed=True;self._completed[index]=False;return False
            if index==0:
                current=public(actual_state)
                try:
                    saved=self._save_pre(deepcopy(current),folder/'actual-pre')
                    if not isinstance(saved,dict)or saved.get('native_dual_RGBD_saved')is not True or public(saved['state'])!=current:raise NativeProviderUnavailable('Actual pre snapshot did not bind current state and native dual RGBD')
                    if not _same(self.executor.robot.state(),current):raise NativeProviderUnavailable('Actual pre changed while saving observations')
                    self._pre=deepcopy(saved)
                except Exception:self._failed=True;raise
            self._completed[index]=True
            return True
        return dict(compiled=prepared,stop_condition=guard,complete=complete)
