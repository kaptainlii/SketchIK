"""Private post-run evaluation only; no model, new task action or planning oracle.

Replay an own archived exact prefix, then inspect official predicates and actual
contacts. Output stays outside agent_public and is never task-agent input.
"""
from pathlib import Path
import argparse,json,sys,shutil,hashlib,time,traceback


def action_boundaries(source):
    """Only actual archived OPEN/push results, never planned/unexecuted suffixes."""
    boundaries={}
    for file in sorted((Path(source)/'agent_public/receipts').glob('sketch_*.json')):
        record=json.loads(file.read_text())
        for row in (record.get('receipt')or{}).get('steps',[]):
            result=row.get('result')or{}
            step=row.get('source_step')
            opening=(row.get('primitive')in('set_gripper','release')
                and(row.get('parameters')or{}).get('command','open'if row.get('primitive')=='release'else None)=='open')
            push=result.get('linear_push')
            if type(step)is not int or not result or not(opening or push):continue
            label='after_actual_open'if opening else'after_measured_push_'+str(push.get('status','unknown'))
            boundaries.setdefault(step,[]).append({'label':label,'receipt':file.name,
                'expanded_step_index':row.get('expanded_step_index')})
    return boundaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--stop-step',type=int)
    parser.add_argument('--checkpoint-step',type=int,action='append',default=[],
        help='Private exact-prefix evaluation checkpoint; never passed to a task model')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(exist_ok=False)
    root=Path('/media/wsqlab/more/kaptainiii/projects/SketchIK')
    snap=out/'source';shutil.copytree(root/'src',snap,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    sys.path.insert(0,str(snap))
    def write(name,value):(out/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    write('source-sha256.json',{str(p.relative_to(snap)):hashlib.sha256(p.read_bytes()).hexdigest()for p in snap.rglob('*.py')})
    from sketchik import runtime
    write('GPU.json',runtime.configure(root,'GPU-d3ae1b42-968e-7d78-e774-7626c1233431','pro'))
    import numpy as np
    from PIL import Image
    from sketchik.libero import LiberoRobot
    source=args.run.resolve();meta=json.loads((source/'metadata.json').read_text())
    if not args.stop_step and not(source/'result.json').exists():raise ValueError('Whole-task post-evaluation requires an ended source run')
    stop=args.stop_step or json.loads((source/'result.json').read_text())['actions']
    boundaries=action_boundaries(source)
    for step in args.checkpoint_step:
        if not 0<step<=stop:raise ValueError('Private checkpoint must be inside the archived prefix')
        boundaries.setdefault(step,[]).append({'label':'explicit_private_evaluation_checkpoint'})
    robot=None;began=time.perf_counter();report={'scope':'Private evaluation only; never A/B input',
        'new_planned_actions':0,'model_calls':0,'source_run':str(source),'requested_stop_step':stop}
    try:
        robot=LiberoRobot(meta['variant'],meta['suite'],meta['task'],meta['seed'],meta['init_state_id'],
            size=meta['image_size'],max_steps=meta['max_steps'],completion_diagnostic=True)
        robot.camera('agentview');replayed=0;checkpoints=[]
        def evaluate_here():
            atoms=[{'predicate':atom,'satisfied':bool(robot.env._eval_predicate(atom))}
                for atom in robot.env.parsed_problem.get('goal_state',[])]
            sim=robot.env.sim;contacts=[]
            for contact in sim.data.contact[:sim.data.ncon]:
                a,b=int(contact.geom1),int(contact.geom2)
                contacts.append({'geom_a':sim.model.geom_id2name(a),'geom_b':sim.model.geom_id2name(b),
                    'distance_m':float(contact.dist)})
            return {'actual_stop_step':robot.steps,'official_final':bool(robot.state()['official_success']),
                'official_predicates':atoms,'actual_contacts':contacts}
        def capture(folder):
            folder.mkdir(exist_ok=True)
            for camera in robot.cameras:
                frame=robot.camera(camera);Image.fromarray(frame['rgb']).save(folder/f'{camera}.png')
                np.savez_compressed(folder/f'{camera}.npz',**{k:frame[k]for k in ('depth_m','K','world_from_camera')})
        for line in (source/'events.jsonl').open():
            row=json.loads(line)
            if row.get('event')!='physics_step':continue
            if row['step']>stop:break
            state=robot.step(row['joint_target'],row['gripper_command']);replayed+=1
            for name in ('q','position','quaternion_xyzw','finger_joint_positions'):
                if not np.array_equal(state[name],row[name]):raise ValueError('Archived prefix differs at '+str(row['step'])+'/'+name)
            if robot.steps in boundaries:
                value={**evaluate_here(),'boundaries':boundaries[robot.steps]}
                checkpoints.append(value);capture(out/f'checkpoint_{robot.steps:06d}')
                write('private-boundary-evaluations.json',checkpoints)
        if robot.steps!=stop:raise ValueError('Source has no complete prefix to requested stop')
        value=evaluate_here();capture(out)
        report.update(status='exact_prefix_evaluated',actual_stop_step=robot.steps,
            replayed_archived_steps=replayed,**{k:v for k,v in value.items()if k!='actual_stop_step'},
            checkpoint_count=len(checkpoints))
    except Exception:report.update(status='evaluation_failed',error=traceback.format_exc())
    finally:
        if robot is not None:robot.close()
        report['evaluation_wall_s']=time.perf_counter()-began;write('private-evaluation.json',report)


if __name__=='__main__':main()
