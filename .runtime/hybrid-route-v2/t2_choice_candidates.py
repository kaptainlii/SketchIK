"""Finite geometric endpoint proposals from frozen public evidence only.
No simulation, model API, GT, contact certification or clearance veto.
"""
from pathlib import Path
from copy import deepcopy
from contextlib import contextmanager
import argparse,hashlib,json,sys,time
import numpy as np
from scipy.spatial import cKDTree,ConvexHull
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'src'))
from sketchik.primitives import MotionExecutor
from sketchik.pose_binding import compile_binding
from sketchik.cloud_selection import resolve_cloud_point
from sketchik.robot_geometry import gripper_geometry_in_eef
from sketchik.motion_record import record_digest,validate_motion
from sketchik.kinematics import IKError

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

class FrozenRobot:
 def __init__(self,fixture):
  from types import SimpleNamespace
  self.saved=read(fixture/'source_state.json');meta=read(fixture/'metadata.json');self.joint_names=meta['joint_names'];self.site=meta['eef_site'];self.steps=self.saved['step'];self.max_steps=meta['max_steps'];self.done=False
  xml=(fixture/'robot_only.xml').read_text();self.robot=SimpleNamespace(robot_model=SimpleNamespace(get_xml=lambda:xml))
 def state(self):return deepcopy(self.saved)
 def step(self,*args,**kwargs):raise AssertionError('Physical steps forbidden in proposal generator')

@contextmanager
def restore(ik):
 import mujoco
 before=ik.data.qpos.copy()
 try:yield
 finally:ik.data.qpos[:]=before;mujoco.mj_fwdPosition(ik.model,ik.data)

def configuration(ik,state,q=None,fingers=None):
 for name,value in zip(state['finger_joint_names'],state['finger_joint_positions']if fingers is None else fingers):ik.data.qpos[ik.model.joint(name).qposadr[0]]=value
 return ik.fk(state['q']if q is None else q)

def boxes(ik,state,q=None,fingers=None):
 p,r=configuration(ik,state,q,fingers);g=gripper_geometry_in_eef(ik,p,r,state)
 return {'finger1':np.array(g['fingers'][0]['bounds_in_eef_tool_m']),'finger2':np.array(g['fingers'][1]['bounds_in_eef_tool_m']),'palm':np.array(g['palm_and_fixed_hand']['bounds_in_eef_tool_m']),'wrist':np.array(g['rigid_wrist_link']['bounds_in_eef_tool_m'])}

def box_distance(points,bounds):
 center=np.mean(bounds,axis=0);half=(bounds[1]-bounds[0])/2;d=np.abs(points-center)-half
 return np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(d.max(axis=1),0)

def voxel(points,cell=.004):
 _,idx=np.unique(np.floor(points/cell).astype(np.int64),axis=0,return_index=True);return points[idx],idx

def cloud(fixture,state,actual_boxes,held):
 origin=np.array(state['position']);r=Rotation.from_quat(state['quaternion_xyzw']).as_matrix();radius=max(np.linalg.norm(held,axis=1).max(),max(np.linalg.norm(b,axis=1).max()for b in actual_boxes.values()))*2
 points=[];ids=[]
 for cam in ['agentview','robot0_eye_in_hand']:
  with np.load(fixture/'source-native'/f'{cam}.npz')as z:
   depth=z['depth_m'];K=z['K'];T=z['world_from_camera'];yy,xx=np.mgrid[0:depth.shape[0]:4,0:depth.shape[1]:4];zz=depth[yy,xx]
   p=np.stack([(xx-K[0,2])*zz/K[0,0],(yy-K[1,2])*zz/K[1,1],zz],axis=-1)@T[:3,:3].T+T[:3,3]
   mask=np.isfinite(p).all(axis=-1)&(zz>0)&(np.linalg.norm(p-origin,axis=-1)<radius);points.append(p[mask]);ids.extend([[cam,int(x),int(y)]for x,y in zip(xx[mask],yy[mask])])
 p=np.concatenate(points);p,idx=voxel(p);ids=[ids[i]for i in idx];local=(p-origin)@r
 robot=np.min([box_distance(local,b)for b in actual_boxes.values()],axis=0)<=.001
 near=cKDTree(held@r.T+origin).query(p)[0]<.012
 groups={'current_observed_ownership_unknown':p[~robot&~near],'near_template_ownership_unknown':p[~robot&near]}
 return groups,{'current_pixel_ids':ids,'group_source_indices':{k:np.flatnonzero(mask).tolist()for k,mask in [('current_observed_ownership_unknown',~robot&~near),('near_template_ownership_unknown',~robot&near)]},'robot_envelope_masked_indices':np.flatnonzero(robot).tolist(),'stride':4,'voxel_m':.004,'mask_m':.001,'crop_radius_m':float(radius),'mask_scope':'known hand/wrist conservative body envelopes only; masked points retained as uncertain, not identity proof'},p[robot]

def measures(groups,b,pose):
 r=Rotation.from_quat(pose['quaternion_xyzw']).as_matrix();result={}
 for group,p in groups.items():
  local=(p-pose['position'])@r;parts={}
  for part,bounds in b.items():
   if not len(p):parts[part]={'status':'unknown_no_points'};continue
   d=box_distance(local,bounds);i=int(np.argmin(d));parts[part]={'min_signed_envelope_distance_m':float(d[i]),'envelope_occupied_points':int((d<=0).sum()),'within_4mm_points':int((d<=.004).sum()),'witness_world_m':p[i].tolist(),'witness_group_index':i}
  result[group]=parts
 return result

def binding_context(fixture,state):
 stage=read(fixture/'stage_binding.json');frozen=read(fixture/'frozen.json');index=frozen['current_expanded_step_index'];packet=deepcopy(stage['frozen_packets'][index]);packet['source_step']=state['step'];packet['eef']={k:state[k]for k in ['position','quaternion_xyzw']}
 views=deepcopy(stage['cloud_views'][index])
 for view in views:
  for key in ['index_map_file','cloud_file','point_group_ids_file','image_file']:
   if key in view:
    local=fixture/'historical-destination'/Path(view[key]).name
    if local.exists():view[key]=str(local.resolve())
 selection=deepcopy(frozen['remaining_actions'][0]['original_selection']);point,provenance=resolve_cloud_point(selection['anchor'],packet['cloud_views'],views)
 return frozen,packet,views,selection,np.array(point),provenance

def held_reference_offset(held,quat):
 p=held@Rotation.from_quat(quat).as_matrix().T;low,high=p.min(axis=0),p.max(axis=0);return np.array([(low[0]+high[0])/2,(low[1]+high[1])/2,low[2]])

def propose(state,goal,held,remaining_open,packet,views,selection,anchor):
 origin=np.array(state['position']);residual=np.array(goal['position'])-origin;step=float(np.mean(remaining_open));lateral=residual.copy();lateral[2]=0
 if np.linalg.norm(lateral)<1e-10:lateral=np.asarray(state['tool_axes_world']['closing_axis'])*[1,1,0]
 lateral/=np.linalg.norm(lateral);quat=state['quaternion_xyzw'];rows=[]
 def add(kind,pose,**extra):
  delta=np.asarray(pose['position'])-origin;turn=Rotation.from_quat(pose['quaternion_xyzw'])*Rotation.from_quat(quat).inv()
  ref=held_reference_offset(held,pose['quaternion_xyzw']);offset=np.asarray(pose['position'])+ref-anchor
  rows.append({'candidate_id':f'C{len(rows)}','kind':kind,'pose':pose,'waypoints':[pose],'delta_from_actual_world_m':delta.tolist(),'delta_from_original_goal_world_m':(np.asarray(pose['position'])-goal['position']).tolist(),'world_rotation_vector_from_actual_rad':turn.as_rotvec().tolist(),'angle_from_actual_deg':float(np.rad2deg(turn.magnitude())),'original_anchor_reference':selection['anchor'],'held_bottom_alignment_world_m':(np.asarray(pose['position'])+ref).tolist(),'derived_selection':{**deepcopy(selection),'offset_m':offset.tolist(),'orientation':pose['quaternion_xyzw']},'binding_reference_scope':'Program held_bottom reference from original observed template AABB at target orientation; NOT a measured bottom-face point or complete object geometry',**extra})
 add('measured_zero_motion_control',{k:state[k]for k in ['position','quaternion_xyzw']},semantic_note='Original stopped waypoint replaced by actual pose; consumes zero physical steps')
 add('original_goal_retry_control',deepcopy(goal),known_stagnated_retry=True,priority_note='Same original goal already stopped; retained control, not preferred due to mere numerical convergence')
 add('half_measured_residual',{'position':(origin+.5*residual).tolist(),'quaternion_xyzw':quat})
 for sign in [1,-1]:add('lateral_residual_displacement',{'position':(origin+sign*step*lateral).tolist(),'quaternion_xyzw':quat},signed_direction=sign)
 add('worldZ_opposite_residual',{'position':(origin+np.array([0,0,-np.sign(residual[2] or 1)*step])).tolist(),'quaternion_xyzw':quat})
 radius=float(np.linalg.norm(held,axis=1).max());angle=float(np.arctan2(step,radius));finger=np.array(state['tool_axes_world']['finger_direction'])
 for axis in [0,1]:
  sign=-np.sign(finger[1])if axis==0 else np.sign(finger[0]);sign=sign or 1;rv=np.eye(3)[axis]*angle*sign;newq=(Rotation.from_rotvec(rv)*Rotation.from_quat(quat)).as_quat().tolist();binding={**deepcopy(selection),'orientation':newq}
  pose,audit=compile_binding(binding,packet,lambda *args:None,carried_local=held,cloud_views=views)
  add('world_axis_rotation_preserve_original_held_bottom_anchor',pose,axis='XYZ'[axis],angle_rad=float(angle*sign),pose_binding_audit=audit,angle_derivation={'formula':'atan2(mean actual remaining OPEN slider travel, max original carried-template radius from EEF)','translation_scale_m':step,'template_radius_m':radius,'sign_basis':'counter current finger-direction lateral lean, world-axis decomposition; geometric hypothesis'})
 return rows,{'remaining_open_travel_m':remaining_open.tolist(),'translation_scale_m':step,'translation_rule':'mean measured remaining mechanical OPEN slider travel; residual candidate uses half measured residual','rotation_angle_magnitude_rad':angle,'rotation_lever_m':radius}

def corners(bounds):
 from itertools import product
 return np.array(list(product(*zip(*bounds))))

def project(points,frame):
 p=(points-frame['world_from_camera'][:3,3])@frame['world_from_camera'][:3,:3];ok=p[:,2]>0;uv=np.zeros((len(p),2));uv[ok]=(p[ok]@frame['K'].T)[:,:2]/p[ok,2,None];return uv,ok

def render(out,fixture,rows,held,anchor,actual_boxes,ik,state):
 colours={'finger1':'#40ecff','finger2':'#40ecff','palm':'#35bfff','wrist':'#35bfff'}
 paths=[];fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
 try:font=ImageFont.truetype(fontpath,19)
 except OSError:font=ImageFont.load_default()
 for cam in ['agentview','robot0_eye_in_hand']:
  native=Image.open(fixture/'source-native'/f'{cam}.png').convert('RGB');frame=dict(np.load(fixture/'source-native'/f'{cam}.npz'));panels=[]
  for row in rows:
   panel=native.copy();draw=ImageDraw.Draw(panel);pose=row['pose'];r=Rotation.from_quat(pose['quaternion_xyzw']).as_matrix();origin=np.array(pose['position'])
   # Draw projected envelope edges; hidden geometry is intentionally still shown,
   # not depth-tested as if observed. Source pixels remain in original files.
   if row['status']in ['compiled','zero_motion_control']:
    b=boxes(ik,state,row['joint_target_final'])
    for part,bounds in b.items():
     uv,ok=project(corners(bounds)@r.T+origin,frame)
     if ok.all():
      h=ConvexHull(uv);poly=[tuple(v)for v in uv[h.vertices]];draw.line(poly+[poly[0]],fill=colours[part],width=3)
   hp=held@r.T+origin;uv,ok=project(hp,frame)
   for u,v in uv[ok][::max(1,len(hp)//1000)]:
    if 0<=u<panel.width and 0<=v<panel.height:draw.point((u,v),fill='#ffb340')
   mark=np.array([anchor,row['held_bottom_alignment_world_m'],pose['position']]);uv,ok=project(mark,frame)
   for (u,v),valid,colour,label in zip(uv,ok,['#ff65e7','#fff44f','#40ff70'],['original measured anchor','derived held_bottom target','EEF target']):
    if valid and 0<=u<panel.width and 0<=v<panel.height:draw.ellipse((u-5,v-5,u+5,v+5),outline=colour,width=3)
   d=(np.array(row['delta_from_actual_world_m'])*1000).round(2).tolist();rv=np.rad2deg(row['world_rotation_vector_from_actual_rad']).round(2).tolist()
   # Separate label band preserves the complete native frame below at 1:1.
   labelled=Image.new('RGB',(panel.width,panel.height+118),'#151b26');labelled.paste(panel,(0,118));ld=ImageDraw.Draw(labelled)
   lines=[row['candidate_id']+' PREDICTED / '+row['status'],f'dXYZ(actual)={d} mm; world rotvec={rv} deg','cyan=closed hand/wrist; orange=carried hypothesis; green=EEF','pink=original measured cloud anchor; yellow=derived held_bottom target']
   for n,line in enumerate(lines):ld.text((10,7+n*27),line,font=font,fill='white')
   panels.append(labelled)
  # Two native-size 2x2 sheets per camera = four B inputs, no source resizing.
  for page in [0,1]:
   sheet=Image.new('RGB',(panels[0].width*2,panels[0].height*2),'black')
   for j,panel in enumerate(panels[page*4:page*4+4]):sheet.paste(panel,((j%2)*panel.width,(j//2)*panel.height))
   path=out/f'PREDICTED-{cam}-{page+1}.png';sheet.save(path);paths.append(path.name)
 return paths

def main(base=None,compile_budget_s=8.):
 started=time.perf_counter();base=Path(base or ROOT/'t2-choice-soup');fixture=base/'fixture';out=base/'proposals-v1';out.mkdir(parents=True,exist_ok=True)
 source_manifest=read(base/'fixture-manifest.json');robot=FrozenRobot(fixture);state=robot.state();assert record_digest(state)==source_manifest['source_state_canonical_sha256'];executor=MotionExecutor(robot);ik=executor.ik;configuration(ik,state);before=ik.data.qpos.copy();before_fk=ik._site_pose()
 frozen,packet,views,selection,anchor,anchor_provenance=binding_context(fixture,state);goal=read(fixture/'original_parameters.json');held_full=np.load(fixture/'references/carried_reference.npz')['eef_xyz_m'];held,held_indices=voxel(held_full)
 open_end=[]
 for name in state['finger_joint_names']:
  lo,hi=ik.model.jnt_range[ik.model.joint(name).id];open_end.append(float(hi if lo==0 else lo))
 remaining=np.abs(np.array(open_end)-state['finger_joint_positions']);rows,scale=propose(state,goal,held_full,remaining,packet,views,selection,anchor)
 # Reproduce original saved target from original observed anchor/template and
 # original target orientation, guarding absolute-position/offset confusion.
 verify_binding={**deepcopy(selection),'orientation':goal['quaternion_xyzw']};rebound,audit=compile_binding(verify_binding,packet,lambda *a:None,carried_local=held_full,cloud_views=views)
 assert np.allclose(rebound['position'],goal['position'],atol=1e-8,rtol=0),'Original binding did not reproduce saved absolute target'
 with restore(ik):
  actual_boxes=boxes(ik,state);groups,cloudinfo,masked=cloud(fixture,state,actual_boxes,held);np.savez_compressed(out/'evidence.npz',**groups,robot_envelope_masked_uncertain=masked,carried_original_sample_indices=held_indices,carried_local=held);write(out/'evidence_indices.json',cloudinfo)
  compile_start=time.perf_counter();deadline=compile_start+compile_budget_s
  for row in rows:
   if row['candidate_id']=='C0':row.update(status='zero_motion_control',trajectory_steps=0,joint_target_final=state['q']);continue
   if time.perf_counter()>=deadline:row['status']='unknown_compile_budget_exhausted';continue
   try:
    with restore(ik),ik.limit_search(max(.001,deadline-time.perf_counter())):motion=executor.prepare_motion(row['waypoints'])
    validate_motion(motion,state,id(executor));path=out/f"{row['candidate_id']}-motion.json";write(path,motion)
    row.update(status='compiled',compiled_motion_file=path.name,compiled_file_sha256=sha(path),artifact_id=motion['artifact_id'],trajectory_array_sha256=hashlib.sha256(np.asarray(motion['trajectory'],np.float64).tobytes()).hexdigest(),trajectory_steps=len(motion['trajectory']),joint_target_final=motion['planned']['joint_target_final'],ik_endpoint_position_error_m=motion['planned']['ik_endpoint_position_error_m'],ik_endpoint_rotation_error_rad=motion['planned']['ik_endpoint_rotation_error_rad'])
   except (IKError,RuntimeError,ValueError)as exc:row.update(status='unknown_ik_timeout'if 'time budget'in str(exc)else 'invalid_numerical_or_episode_budget',error=str(exc))
  compile_wall=time.perf_counter()-compile_start
  grid=np.array(np.meshgrid(*[np.linspace(a,b,3)for a,b in zip(state['finger_joint_positions'],open_end)],indexing='ij')).reshape(2,-1).T
  for row in rows:
   if row['status']not in ['compiled','zero_motion_control']:continue
   q=row['joint_target_final'];pose=row['pose'];candidate_groups={**groups,'carried_template_expected_contact_prediction':held@Rotation.from_quat(pose['quaternion_xyzw']).as_matrix().T+pose['position']};samples=[]
   for fingers in grid:
    b=boxes(ik,state,q,fingers);samples.append({'finger_joint_positions_m':fingers.tolist(),'metrics':measures(candidate_groups,b,pose)})
   row['opening_sweep_file']=f"{row['candidate_id']}-opening-sweep.json";write(out/row['opening_sweep_file'],samples)
   row['opening_summary']={group:{part:{'min_signed_envelope_distance_m':min((s['metrics'][group][part]['min_signed_envelope_distance_m']for s in samples if 'min_signed_envelope_distance_m'in s['metrics'][group][part]),default=None),'max_envelope_occupied_points':max(s['metrics'][group][part].get('envelope_occupied_points',0)for s in samples)}for part in actual_boxes}for group in candidate_groups}
   finger_counts=[sum(s['metrics']['current_observed_ownership_unknown'][part].get('envelope_occupied_points',0)for part in ['finger1','finger2'])for s in samples]
   row['soft_score']={'mean_current_observed_finger_envelope_points':float(np.mean(finger_counts)),'max_current_observed_finger_envelope_points':max(finger_counts),'known_stagnated_retry_penalty':int(row.get('known_stagnated_retry',False))}
  images=render(out,fixture,rows,held,anchor,actual_boxes,ik,state)
 assert np.array_equal(before,ik.data.qpos)
 assert all(np.array_equal(a,b)for a,b in zip(before_fk,ik._site_pose()))
 valid=[r for r in rows if r['status']in ['compiled','zero_motion_control']];ranking=sorted(valid,key=lambda r:(r['soft_score']['known_stagnated_retry_penalty'],r['soft_score']['mean_current_observed_finger_envelope_points'],np.linalg.norm(r['delta_from_actual_world_m']),int(r['candidate_id'][1:])))
 manifest={'schema':'sketchik.finite-geometric-choice.v1','program_sha256':sha(__file__),'source_fixture_manifest_sha256':sha(base/'fixture-manifest.json'),'source_state_sha256':record_digest(state),'source_step':state['step'],'source_state':state,'input_file_sha256':{str(p.relative_to(fixture)):sha(p)for p in fixture.rglob('*')if p.is_file()},'candidates':rows,'program_ranking':[r['candidate_id']for r in ranking],'program_ranking_before_B':[r['candidate_id']for r in ranking],'ranking_rule':'Soft lexicographic: known-stagnated original-goal retry placed after alternatives; mean observed unknown-ownership finger envelope occupancy during 3x3 independent opening; then actual translation. No geometry veto or support gate; expected contacts separate.','scale_derivation':scale,'original_goal':goal,'original_selection':selection,'original_anchor_world_m':anchor.tolist(),'original_anchor_provenance':anchor_provenance,'original_binding_reproduction':{'pose':rebound,'audit':audit,'max_position_error_m':float(np.max(np.abs(np.array(rebound['position'])-goal['position'])))},'original_complete_sketch':frozen['original_complete_sketch'],'remaining_original_events':frozen['remaining_actions'][1:],'withdrawal':'UNBOUND until actual post-OPEN source; original expression preserved, no future absolute position compiled','opening':{'actual_joint_m':state['finger_joint_positions'],'mechanical_open_joint_m':open_end,'independent_grid':grid.tolist(),'scope':'Hypothetical kinematic configurations to mechanical range endpoints, not actual opening dynamics, reachability under contact or time prediction'},'uncertainty':'Current depth incomplete; all ownership unknown. Near-template points retained separately, not removed or treated as independent walls. Body-oriented conservative collision envelopes are not solid occupancy/contact. Retained template predicts shape, not current holding or complete identity. Held_bottom is a derived observed-shape AABB reference, not a measured support sample. Original selected cloud anchor is an actual historical sample; its support/identity/current validity not certified. No GT or post-OPEN observations.','B_images':images,'compile_budget_s':compile_budget_s,'compile_wall_s':compile_wall,'total_wall_s':time.perf_counter()-started,'max_candidates':8,'max_opening_samples_each':9,'physical_steps':0,'model_requests':0,'state_restore':{'whole_qpos_exact':True,'actual_fk_exact':True,'actual_fingers_exact':True,'original_qpos_sha256':hashlib.sha256(before.tobytes()).hexdigest()},'selection':None}
 write(out/'manifest.json',manifest);compact={'manifest_sha256':record_digest(manifest),'source_state_sha256':manifest['source_state_sha256'],'program_ranking':manifest['program_ranking'],'anchor':{'original_selection':selection,'original_measured_world_m':anchor.tolist(),'scope':manifest['uncertainty']},'candidates':[{k:r[k]for k in ['candidate_id','kind','status','pose','delta_from_actual_world_m','delta_from_original_goal_world_m','world_rotation_vector_from_actual_rad','angle_from_actual_deg','held_bottom_alignment_world_m','opening_summary','soft_score']if k in r}for r in rows],'original_future_events':manifest['remaining_original_events'],'images':images};write(out/'metrics.json',compact)
 print(json.dumps({'output':str(out),'ranking':manifest['program_ranking'],'source':manifest['source_state_sha256'],'canonical_manifest_sha256':record_digest(manifest),'file_manifest_sha256':sha(out/'manifest.json'),'images':images,'total_s':manifest['total_wall_s'],'compile_s':compile_wall}))
 return manifest

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path);p.add_argument('--compile-budget-s',type=float,default=8.);a=p.parse_args();main(a.base,a.compile_budget_s)
