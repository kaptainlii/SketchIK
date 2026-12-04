from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import hashlib,json,tempfile,unittest
import numpy as np
from sketchik.motion_record import seal_motion,source_state,record_digest,validate_motion
from child_stage import build_child_stage,digest,public
from test_child_stage import example
from native_provider import NativeProvider,NativeProviderUnavailable,array_sha,combine_guards


class FakeExecutor:
    def __init__(self,state):
        self.robot=SimpleNamespace(saved=deepcopy(state),done=False);self.robot.state=lambda:deepcopy(self.robot.saved)
        def forbidden(*a,**kw):raise AssertionError('Provider must never execute physical actions or gripper commands')
        self.robot.step=forbidden;self.execute_prepared_motion=forbidden;self.set_gripper=forbidden


def native(ex,state,commands,target,foreign=False):
    return seal_motion(dict(executor_identity=123 if foreign else id(ex),source_state=source_state(state),trajectory=deepcopy(commands),settle_steps=80,position_tolerance_m=.005,planned=dict(continuous_joint_nodes=deepcopy(commands),joint_target_final=deepcopy(commands[-1]),target_position=target['position'],target_quaternion_xyzw=target['quaternion_xyzw'],gripper_command=state['gripper_command'],planning_wall_s=0.)))


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.args=example();self.state=self.args[3];self.ex=FakeExecutor(self.state);self.goal=self.args[4]['original_goal'];nodes=[[.001]*7,[.002]*7]
        old=native(self.ex,self.state,nodes,{k:self.state[k]for k in ['position','quaternion_xyzw']},True);self.bytes=(json.dumps(old,indent=2)+'\n').encode()
        candidate=dict(candidate_id='branch',original_goal=deepcopy(self.goal),phase2_dispatchable=False,phase1_file_sha256=hashlib.sha256(self.bytes).hexdigest(),phase1_array_sha256=array_sha(nodes),phase1_native_commands=2,phase1_nodes_sha256=digest(nodes),requested_node=2,pre_q=nodes[-1])
        self.manifest=dict(source_step=self.state['step'],source_state_sha256=digest(self.state),original_goal=deepcopy(self.goal),phase2_dispatchable=False,actual_phase1_boundary_must_recompile=True,candidates=[candidate]);self.args[4]['candidate_manifest_sha256']=record_digest(self.manifest)
        self.stage=build_child_stage(*self.args)['stage'];self.calls=[];self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.kwargs=dict(expected_manifest_sha256=record_digest(self.manifest),compile_self_motion=self.self_compile,actual_hold_guard=self.hold,phase_complete=lambda *a,**kw:True,compile_actual_approach=self.approach_compile,approach_complete=lambda *a,**kw:True,on_actual_pre=self.snapshot)

    def self_compile(self,ex,nodes,**kw):
        self.calls.append('self_compile');self.assertEqual(kw['expected_nodes_sha256'],digest(nodes));self.assertEqual(kw['expected_trajectory_sha256'],digest(nodes));self.assertEqual(kw['expected_source'],self.state)
        return native(ex,ex.robot.state(),nodes,{k:self.state[k]for k in ['position','quaternion_xyzw']})

    def hold(self,reference):
        def guard(state):return None if state['gripper_command']==reference['gripper_command']else{'reason':'original command changed'}
        return guard

    def snapshot(self,state,folder):
        self.calls.append('save_real_pre');return dict(state=deepcopy(state),native_dual_RGBD_saved=True,observation_id='new-real-pre')

    def approach_compile(self,ex,state,goal):
        self.calls.append(('approach_compile',deepcopy(state)));self.assertEqual(goal,self.goal)
        commands=(np.asarray(state['q'])+np.array([.001,.002])[:,None]).tolist();artifact=native(ex,state,commands,goal)
        return dict(status='compiled_from_actual_pre',artifact=artifact,native_FK_audit=dict(all_finite_and_actual_joint_limits=True,native_configurations=len(commands)))

    def provider(self,**changes):return NativeProvider(self.ex,self.manifest,'branch',self.bytes,self.state,**{**self.kwargs,**changes})
    def prepare(self,provider,index):return provider.prepare(self.stage,index,{'source_step':self.ex.robot.saved['step']},Path(self.temp.name)/str(index))

    def finish(self,prepared,*,stop=None,actions=None):
        artifact=prepared['compiled']['compiled_motion'];state=self.ex.robot.saved;state['step']+=len(artifact['trajectory']);state['q']=(np.asarray(artifact['planned']['joint_target_final'])-.0001).tolist();state['position']=artifact['planned']['target_position'];state['quaternion_xyzw']=artifact['planned']['target_quaternion_xyzw']
        result=dict(converged=True,actions=len(artifact['trajectory'])if actions is None else actions,state=deepcopy(state),tracking={'final_goal_commanded':True})
        if stop is not None:result['stop_evidence']=stop
        return prepared['complete'](result,artifact,deepcopy(state))

    def test_prepare_has_no_actions_same_array_and_original_goal_compiles_only_at_saved_actual_pre(self):
        provider=self.provider();first=self.prepare(provider,0);self.assertEqual(self.calls,['self_compile']);self.assertEqual(first['compiled']['compiled_motion']['trajectory'],json.loads(self.bytes)['trajectory']);validate_motion(first['compiled']['compiled_motion'],self.ex.robot.state(),id(self.ex))
        self.assertEqual(json.loads((Path(self.temp.name)/'0/prepared-native-motion.json').read_text()),first['compiled']['compiled_motion'])
        self.assertTrue(self.finish(first));self.assertEqual(self.calls,['self_compile','save_real_pre']);real_pre=deepcopy(self.ex.robot.saved)
        self.assertNotEqual(real_pre['q'],self.manifest['candidates'][0]['pre_q'])
        second=self.prepare(provider,1);self.assertEqual(self.calls[-1],('approach_compile',real_pre));self.assertEqual(second['compiled']['parameters'],self.goal)
        self.assertEqual(json.loads((Path(self.temp.name)/'1/prepared-native-motion.json').read_text()),second['compiled']['compiled_motion'])
        self.assertTrue(self.finish(second));self.assertIsNone(self.prepare(provider,2));self.assertIsNone(self.prepare(provider,3))
        self.assertEqual(self.stage['selections'][-1],self.args[1]['selections'][-1])

    def test_both_hold_and_existing_stop_guards_preserve_their_evidence(self):
        p=self.provider(existing_stop_guard=lambda state:{'existing':'baseline change'});first=self.prepare(p,0);state=deepcopy(self.state);state['gripper_command']=-1.
        evidence=first['stop_condition'](state);self.assertEqual(evidence['guard_evidence'],[{'reason':'original command changed'},{'existing':'baseline change'}])

    def test_incomplete_or_stop_evidence_blocks_saved_pre_approach_and_original_suffix(self):
        for changes in [dict(stop={'reason':'existing guard'}),dict(actions=1)]:
            self.ex.robot.saved=deepcopy(self.state);provider=self.provider();first=self.prepare(provider,0)
            self.assertFalse(self.finish(first,**changes));self.assertNotIn('save_real_pre',self.calls)
            for index in [1,2,3]:
                with self.assertRaises(NativeProviderUnavailable):self.prepare(provider,index)
            self.calls=[]

    def test_cannot_skip_or_reprepare_internal_phase(self):
        p=self.provider()
        with self.assertRaises(NativeProviderUnavailable):self.prepare(p,1)
        p=self.provider();self.prepare(p,0)
        with self.assertRaises(NativeProviderUnavailable):self.prepare(p,0)

    def test_snapshot_failure_or_stale_pre_never_compiles_approach(self):
        def fail(state,folder):raise OSError('snapshot unavailable')
        p=self.provider(on_actual_pre=fail);first=self.prepare(p,0)
        with self.assertRaises(OSError):self.finish(first)
        with self.assertRaises(NativeProviderUnavailable):self.prepare(p,1)
        self.assertFalse(any(isinstance(x,tuple)for x in self.calls))

    def test_unrelated_stages_use_standard_grounder_and_open_gripper_is_supported(self):
        p=self.provider();self.assertIsNone(p.prepare({'plan':{}},0,{},Path(self.temp.name)))
        args=example(-1.);state=args[3];ex=FakeExecutor(state);payload=json.loads(self.bytes);payload['source_state']=source_state(state);payload['planned']['gripper_command']=-1.;payload=seal_motion({k:v for k,v in payload.items()if k!='artifact_id'});raw=json.dumps(payload).encode();manifest=deepcopy(self.manifest);manifest['source_state_sha256']=digest(state);manifest['candidates'][0]['phase1_file_sha256']=hashlib.sha256(raw).hexdigest()
        NativeProvider(ex,manifest,'branch',raw,state,**{**self.kwargs,'expected_manifest_sha256':digest(manifest)})

    def test_changed_manifest_source_nodes_array_or_child_binding_refuses(self):
        bad=deepcopy(self.manifest);bad['candidates'][0]['phase1_nodes_sha256']='wrong'
        with self.assertRaises(NativeProviderUnavailable):NativeProvider(self.ex,bad,'branch',self.bytes,self.state,**{**self.kwargs,'expected_manifest_sha256':digest(bad)})
        bad=deepcopy(self.manifest);bad['candidates'][0]['phase1_array_sha256']='wrong'
        with self.assertRaises(NativeProviderUnavailable):NativeProvider(self.ex,bad,'branch',self.bytes,self.state,**{**self.kwargs,'expected_manifest_sha256':digest(bad)})
        p=self.provider();original=deepcopy(self.stage);self.stage['selections'][-1]['offset_m'][2]=.9
        with self.assertRaises(NativeProviderUnavailable):self.prepare(p,0)
        self.stage=original;p=self.provider()
        first=self.prepare(p,0);self.assertTrue(self.finish(first));self.stage['conditions'][-1]={'kind':'changed'}
        with self.assertRaises(NativeProviderUnavailable):self.prepare(p,1)

    def test_soft_audit_receives_new_compilation_and_cannot_change_actual_source(self):
        def audit(state,saved,compiled,folder):self.calls.append('soft_audit');self.assertEqual(saved['state'],state);self.assertEqual(compiled['artifact']['source_state'],source_state(state));return {'risk':'unknown; advisory only'}
        p=self.provider(audit_actual_approach=audit);self.assertTrue(self.finish(self.prepare(p,0)));second=self.prepare(p,1);self.assertIn('soft_audit',self.calls);self.assertTrue(self.finish(second))

    def test_seven_field_namespace_with_live_full_robot_state_and_external_child_seal(self):
        manifest=deepcopy(self.manifest);source=source_state(self.state);manifest['source_state_sha256']=digest(source)
        args=list(example());args[3]=source;args[4].update(source_state_sha256=digest(source),candidate_manifest_sha256=digest(manifest))
        built=build_child_stage(*args);self.assertEqual(built['decision'],'prepared');self.stage=built['stage']
        self.ex.robot.saved['official_success']=True
        kwargs={**self.kwargs,'expected_manifest_sha256':digest(manifest),'expected_child_stage_sha256':built['stage_sha256']}
        def compile(ex,nodes,**kw):self.assertEqual(kw['expected_source'],source);return native(ex,ex.robot.state(),nodes,{k:source[k]for k in ['position','quaternion_xyzw']})
        kwargs['compile_self_motion']=compile
        p=NativeProvider(self.ex,manifest,'branch',self.bytes,source,**kwargs)
        first=self.prepare(p,0);self.assertTrue(self.finish(first));self.assertNotIn('official_success',p._pre['state'])
        self.stage['execution_receipts'].append({'actual_phase1':'complete'})
        self.prepare(p,1)

    def test_actual_generate_manifest_schema_admits_original_bytes_without_any_physics(self):
        from proposals import generate,BASE,util,ns
        from sketchik.primitives import MotionExecutor
        fixture=BASE/'nullspace-task3-v1/inputs/512'
        if not fixture.exists():self.skipTest('Public numeric robot/RGBD fixture missing')
        ex=MotionExecutor(util.FrozenRobot(fixture));state=ex.robot.state();util.configuration(ex.ik,state);goal={k:deepcopy(state[k])for k in ['position','quaternion_xyzw']}
        ex.robot.step=lambda *a,**kw:(_ for _ in()).throw(AssertionError('No physical step'))
        manifest,rows=generate(ex,state,goal,fixture,[],Path(self.temp.name)/'actual-generated',max_nodes=6,numerical_budget_s=2)
        self.assertTrue(manifest['shown_rows']);row=manifest['shown_rows'][0]
        provider=NativeProvider(ex,manifest,row['candidate_id'],Path(row['phase1_native_file']).read_bytes(),state,expected_manifest_sha256=record_digest(manifest),compile_self_motion=ns.compile_self_motion,actual_hold_guard=ns.actual_hold_guard,phase_complete=ns.phase_complete,compile_actual_approach=self.approach_compile,approach_complete=lambda *a,**kw:True,on_actual_pre=self.snapshot)
        self.assertEqual(provider._nodes,row['phase1_qnodes']);self.assertEqual(provider.manifest_hash,record_digest(manifest))


if __name__=='__main__':unittest.main()
