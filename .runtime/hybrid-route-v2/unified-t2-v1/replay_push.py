"""Exact own archived prefix, then one real same-object-goal T2 push recovery.

No high-A call, prior successful continuation or evaluation is supplied to B.
This isolates a real T2 branch; it is not a whole-task stability result.
"""
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import argparse,json,shutil,sys,time,hashlib,traceback,importlib.util


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--subtask',type=int,required=True)
    parser.add_argument('--point',type=int,required=True)
    parser.add_argument('--entry-step',type=int,required=True)
    parser.add_argument('--stop-step',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ordinary-t2',action='store_true',help='Validate ordinary same-full-goal T2 instead of a measured push')
    parser.add_argument('--original-suffix',action='store_true',help='Controlled ordinary archive test: execute only original unexecuted relative-EEF move suffix, no model')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(exist_ok=False)
    root=Path('/media/wsqlab/more/kaptainiii/projects/SketchIK');base=root/'.runtime/hybrid-route-v2'
    frozen=out/'source-root';frozen.mkdir()
    spec=importlib.util.spec_from_file_location('source_packager',base/'focused-terminal-live-v1/prepare_sources.py')
    packager=importlib.util.module_from_spec(spec);spec.loader.exec_module(packager)
    files=set(packager.source_files())|set((root/'src').rglob('*.py'))
    for name in ('live_recovery','unified-t2-v1','fast-semantic-route-v1'):files.update((base/name).glob('*.py'))
    for path in files:
        target=frozen/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
    def write(name,value):
        p=out/name;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    write('source-sha256.json',{str(p.relative_to(frozen)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in frozen.rglob('*.py')})
    sys.path[:0]=[str(frozen/'src'),*[str(frozen/'.runtime/hybrid-route-v2'/name)
        for name in ('unified-t2-v1','live_recovery','fast-semantic-route-v1')],str(frozen/'.runtime/hybrid-route-v2')]
    from sketchik import runtime
    write('gpu-configure.json',runtime.configure(root,'GPU-d3ae1b42-968e-7d78-e774-7626c1233431','pro'))
    import numpy as np
    from scipy.spatial.transform import Rotation
    import imageio.v2 as imageio
    from PIL import Image
    from sketchik.libero import LiberoRobot
    from sketchik.tools import public
    from sketchik.primitives import MotionExecutor
    from sketchik.motion_record import source_state,record_digest,validate_motion
    from sketchik.perception import saved_frame
    from sketchik.surface_relations import observed_surface_relations
    from sketchik.surface_alignment import alignment_references,measure_alignment
    from sketchik.linear_push import LinearPush
    from sketchik.observed_clearance import ObservedClearance
    from campus_choice import CampusChoice
    from unified_t2 import UnifiedT2
    from bounded_measurement import bounded_measurement
    read=lambda p:json.loads(Path(p).read_text())
    source=args.source_run.resolve();meta=read(source/'metadata.json')
    stage=read(source/f'execution/subtask_{args.subtask:02d}/binding/stage_binding.json')
    parent=read(source/f'agent_public/receipts/sketch_{args.subtask+1:03d}.json')['receipt']
    failed_row=next(row for row in parent['steps']if row['expanded_step_index']==args.point)
    original_output=deepcopy(failed_row['result'])
    original_failure=deepcopy(failed_row.get('recovery_failure')or{})
    if original_output['state']['step']!=args.stop_step:raise ValueError('Source failure boundary differs from requested stop')
    action=stage['plan']['steps'][args.point];target=action['target_id']
    assert ('linear_push'in action)!=args.ordinary_t2
    references=[]
    if not args.ordinary_t2:
        handoff=read(source/'handoff.json');objects=handoff['objects']
        object_index=next(i for i,item in enumerate(objects)if item['object_id']==target)
        folder=source/f'single_a_geometry/object_{object_index:02d}'
        dimensions=read(source/'dimensions.json')['objects'][target]['observed_surface_relations']
        initial_id=dimensions['observation_id'];initial_step=dimensions['source_step']
        frames=[saved_frame(source,initial_id,camera)for camera in ('agentview','robot0_eye_in_hand')]
        with np.load(folder/'current_surfaces.npz')as f:points=f['world_xyz_m']
        planes=[];observed_surface_relations(points,frames,source_step=initial_step,
            observation_id=initial_id,alignment_planes=planes)
        references=alignment_references(planes,fixed_camera_frame=frames[0])
    write('original-contract.json',{'source_run':str(source),'source_stage':stage,
        'entry_step':args.entry_step,'stop_step':args.stop_step,'measured_reference_count':len(references),
        'whole_task_success_certified':False,'prior_outcomes_given_to_B':False,'high_A_calls':0})
    robot=None;videos={};monitor=None;report={'status':'starting','new_steps':0,'model_calls':0}
    began=time.perf_counter()
    try:
        robot=LiberoRobot(meta['variant'],meta['suite'],meta['task'],meta['seed'],meta['init_state_id'],
            size=meta['image_size'],max_steps=meta['max_steps'],completion_diagnostic=True)
        robot.camera('agentview');executor=MotionExecutor(robot,settle_gripper=True,emit=lambda e:None)
        filter=ObservedClearance(executor.ik);obs={}
        events=(out/'events.jsonl').open('a')
        def emit(value):events.write(json.dumps(public(value),allow_nan=False)+'\n');events.flush()
        def observe():
            step=robot.steps;identity=f'frozen_{step:05d}'
            if identity not in obs:
                p=out/'observations'/identity;p.mkdir(parents=True)
                current={camera:robot.camera(camera)for camera in robot.cameras}
                for camera,frame in current.items():
                    Image.fromarray(frame['rgb']).save(p/f'{camera}.png')
                    np.savez_compressed(p/f'{camera}.npz',**{k:frame[k]for k in ('depth_m','K','world_from_camera')})
                (p/'observation.json').write_text(json.dumps({'source_step':step,'observation_id':identity,
                    'state':public(robot.state())},allow_nan=False))
                obs[identity]=current
            return {'source_step':step,'observation_id':identity,'state':public(robot.state()),
                'task_language':meta['task_language']},[]
        def measure(state):
            assert source_state(state)==source_state(robot.state())
            description,_=observe();full=robot.state()
            try:return measure_alignment(references,list(obs[description['observation_id']].values()),
                observation_id=description['observation_id'],source_step=robot.steps,
                frame_filter=lambda frame,p:filter.non_robot_mask(p,full,margin=.004))
            finally:filter.set_state(full)
        with (out/'prefix-checks.jsonl').open('w')as checks:
            for line in (source/'events.jsonl').open():
                old=json.loads(line)
                if old.get('event')!='physics_step':continue
                if old['step']>args.stop_step:break
                actual=robot.step(old['joint_target'],old['gripper_command'])
                errors={key:float(np.max(abs(np.asarray(actual[key])-old[key])))for key in
                    ('q','position','quaternion_xyzw','finger_joint_positions','gripper_command')}
                if any(errors.values())or actual['step']!=old['step']:raise ValueError('Prefix mismatch at '+str(old['step']))
                checks.write(json.dumps({'step':actual['step'],'errors':errors})+'\n')
                if robot.steps==args.entry_step and not args.ordinary_t2:
                    monitor=LinearPush(robot.state(),stage['selections'][args.point],action['linear_push'],measure)
        assert robot.steps==args.stop_step and (monitor is not None or args.ordinary_t2)
        write('exact-entrance.json',source_state(robot.state()))
        hub=SimpleNamespace(run=out,robot=robot,executor=executor,observe=observe,emit=emit,
            carried_surface_reference=None,carried_target_id=None)
        grounder=SimpleNamespace(artifacts=SimpleNamespace(surface_alignment_references={target:references}))
        from fast_semantic import FastSemanticCoordinator
        control=None
        if not args.original_suffix:
            choice=CampusChoice(model='gpt-4o')
            control=UnifiedT2(FastSemanticCoordinator(choose=choice)if args.ordinary_t2 else None,
                choose=choice,transit_routes=args.ordinary_t2)
        for camera in robot.cameras:videos[camera]=imageio.get_writer(str(out/f'{camera}-20fps.mp4'),
            fps=20,codec='libx264',quality=7)
        def on_step(state):
            origin,rotation=executor.ik.fk(state['q'])
            pe=float(np.linalg.norm(origin-state['position']))
            re=float((Rotation.from_matrix(rotation)*Rotation.from_quat(state['quaternion_xyzw']).inv()).magnitude())
            if pe>1e-6 or re>1e-6:raise ValueError('Actual robot FK mismatch')
            if not np.array_equal(robot.robot.part_controllers['right'].goal_qpos,state['joint_target']):
                raise ValueError('Actual controller received a different joint target')
            report['new_steps']+=1;emit({'event':'new_physics_step',**public(state),
                'FK_position_error_m':pe,'FK_rotation_error_rad':re})
            for camera,video in videos.items():
                frame=robot.camera(camera)
                if frame['step']!=state['step']:raise ValueError('Video calibration time mismatch')
                video.append_data(frame['rgb'])
        robot.on_step=on_step
        phase_sequence=0
        def run_phase(proposal,label):
            nonlocal phase_sequence
            phase_name=f'native_phase_{phase_sequence:03d}_{label}';phase_sequence+=1
            artifact=proposal['compiled']['compiled_motion'];validate_motion(artifact,robot.state(),id(executor))
            seal=record_digest(artifact);source_state_before=source_state(robot.state())
            if artifact['planned']['gripper_command']!=source_state_before['gripper_command']:raise ValueError('Gripper changed')
            write(f'{phase_name}/sealed-motion.json',artifact)
            result=executor.execute_prepared_motion(artifact,stop_condition=proposal.get('stop_condition'))
            if seal!=record_digest(artifact):raise ValueError('Motion artifact changed')
            stop=result.get('stop_evidence')or{}
            complete=((result.get('converged')is True and not stop or
                proposal.get('completion_kind')=='measured_push_goal'and stop.get('status')=='target_reached')
                and proposal['complete'](result,artifact,robot.state())is True)
            write(f'{phase_name}/result.json',public(result));observe()
            return {'compiled':proposal['compiled'],'output':public(result),'complete':complete}
        description,_=observe()
        def run_original_suffix(start):
            completed=[]
            for i in range(start,len(stage['plan']['steps'])):
                step=stage['plan']['steps'][i];selection=stage['selections'][i]
                if (step['primitive']!='move'or selection.get('anchor',{}).get('kind')!='current_eef'
                        or selection.get('reference')!='eef'or selection.get('offset_frame')!='world'
                        or selection.get('orientation')!='preserve'):
                    raise ValueError('Archive suffix control supports only unchanged original relative-EEF full-pose moves')
                actual=robot.state();pose=dict(position=(np.asarray(actual['position'])+selection['offset_m']).tolist(),
                    quaternion_xyzw=deepcopy(actual['quaternion_xyzw']))
                native=executor.prepare_motion([pose])
                result=run_phase(dict(compiled=dict(parameters=pose,compiled_motion=native),
                    complete=lambda *a:True),f'original_suffix_point_{i}')
                completed.append(dict(expanded_index=i,original_selection=selection,complete=result['complete']))
                if not result['complete']:break
            write('original-suffix-execution.json',completed)
            return completed
        with bounded_measurement(executor,emit=emit):
            if args.original_suffix:
                if not args.ordinary_t2:raise ValueError('Original-suffix control requires --ordinary-t2')
                completed=run_original_suffix(args.point+1)
                answer=dict(decision='original_suffix_executed',completed=completed)
            else:
                answer=control(hub=hub,grounder=grounder,stage=stage,index=args.point,
                    description=description,compiled={'parameters':deepcopy(failed_row['parameters'])},
                    output=original_output,failure=original_failure,
                    recovery=[],folder=out/'t2',run_phase=run_phase,push_monitor=monitor)
                if answer.get('decision')=='accept_current':
                    from sketchik.effect_acceptance import review_failed_move,accepted_dependency
                    grounder.experimental_effect_reviewer=control.effect_review
                    raw=deepcopy(failed_row)
                    proof=review_failed_move(hub,grounder,stage,parent['steps'],args.point,raw,out/'effect-consumption')
                    if proof is None:raise ValueError('Selected current-effect decision did not pass the source-bound core proof')
                    raw['semantic_effect_acceptance']=proof
                    resume=proof['original_suffix_start']
                    if not accepted_dependency(stage,resume,raw):raise ValueError('Original suffix dependency not admitted')
                    write('trusted-current-effect-proof.json',proof)
                    completed=run_original_suffix(resume)
                    answer.update(original_suffix_executed=completed,numeric_failure_preserved=True)
        report.update(status='completed_diagnostic',decision=answer,
            **({'original_full_goal_restored':answer.get('decision')=='repaired'}if args.ordinary_t2 else
                {'original_measured_goal_reached':monitor.measured_goal(robot.state())is not None}),
            model_calls=len(list((out/'t2').rglob('registration.json'))),
            final_step=robot.steps,whole_task_success_certified=False)
    except Exception:report.update(status='error_stopped',error=traceback.format_exc())
    finally:
        if robot is not None:
            robot.on_step=None
            try:observe();report['official_final_evaluation_only']=robot.state().get('official_success')
            finally:robot.close()
        for video in videos.values():video.close()
        report['model_calls']=len(list((out/'t2').rglob('registration.json')))
        report['wall_s']=time.perf_counter()-began;write('report.json',report)
        if 'events'in locals():events.close()


if __name__=='__main__':main()
