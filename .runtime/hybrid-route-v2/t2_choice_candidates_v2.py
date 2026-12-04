"""Generic finite endpoint/IK-branch proposals and baseline-relative soft evidence.

Import-safe. No physical step, model API, GT, collision veto or success claim.
All source/public fixtures must be sealed by their owner before generate().
"""
from pathlib import Path
from copy import deepcopy
import argparse,hashlib,json,time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import t2_choice_candidates as util
from sketchik.kinematics import joint_trajectory,IKError
from sketchik.motion_record import source_state,seal_motion,validate_motion,record_digest
from sketchik.observed_clearance import ObservedClearance
from sketchik.scene_cloud import frame_points
from sketchik.primitives import MotionExecutor

def sampled_frame_points(frame,depth_sample_offset_px=None):
 """Derived RGBD points with explicit ray sampling; original pixel identity stays.

 None delegates verbatim to the existing cached native implementation. An offset
 changes only the ray for the depth sample, never K, RGB, depth or pixel IDs.
 """
 if depth_sample_offset_px is None:return frame_points(frame)
 offset=np.asarray(depth_sample_offset_px,dtype=float)
 if offset.shape!=(2,)or not np.isfinite(offset).all():raise ValueError('depth_sample_offset_px must be finite [dx,dy]')
 depth=np.asarray(frame['depth_m']).squeeze();rgb=np.asarray(frame['rgb'])
 if depth.ndim!=2 or rgb.shape!=(*depth.shape,3):raise ValueError('Native RGB and depth must have matching dimensions')
 y,x=np.nonzero(np.isfinite(depth)&(depth>0));rays=np.linalg.solve(frame['K'],np.vstack([x+offset[0],y+offset[1],np.ones(len(x))])).T
 camera=rays*depth[y,x,None];transform=np.asarray(frame['world_from_camera']);xyz=camera@transform[:3,:3].T+transform[:3,3]
 result=(xyz.astype(np.float32),rgb[y,x].astype(np.uint8),np.column_stack([x,y]).astype(np.uint16))
 for value in result:value.flags.writeable=False
 return result

class Evidence:
 """All moving collision shapes, frozen point IDs and current-pose baseline.

 Uses ObservedClearance's native shape/inside operators; does NOT use its early
 overlap return or its 20mm add_frame robot deletion as candidate eligibility.
 """
 def __init__(self,ik,state,fixture,held,*,depth_sample_offset_px=None):
  self.ik,self.state=ik,state;self.g=ObservedClearance(ik,margin_m=.004)
  points=[];ids=[];self.depth_sample_offsets={}
  for cam in ['agentview','robot0_eye_in_hand']:
   with np.load(fixture/'source-native'/f'{cam}.npz')as z:frame={k:z[k].copy()for k in z.files}
   from PIL import Image
   frame.update(rgb=np.array(Image.open(fixture/'source-native'/f'{cam}.png')),camera=cam,step=state['step'])
   offset=depth_sample_offset_px.get(cam)if isinstance(depth_sample_offset_px,dict)else depth_sample_offset_px
   self.depth_sample_offsets[cam]=None if offset is None else np.asarray(offset,float).tolist()
   p,_,pixels=sampled_frame_points(frame,offset);stride=2 if frame['depth_m'].shape==(512,512)else 4;keep=(pixels[:,0]%stride==0)&(pixels[:,1]%stride==0)
   points.append(p[keep]);ids.extend([[cam,int(x),int(y)]for x,y in pixels[keep]])
  self.points,indices=util.voxel(np.concatenate(points));self.ids=[ids[i]for i in indices];self.tree=cKDTree(self.points)
  self.shapes=[s for s in self.g.shapes if s['collision']and int(ik.model.geom_bodyid[s['index']])in self.g.moving_bodies]
  self.parts={s['index']:self.part(s['index'])for s in self.shapes}
  roots=[int(ik.model.jnt_bodyid[ik.model.joint(name).id])for name in state['finger_joint_names']]
  def descendant(body,root):
   while body and body!=root:body=int(ik.model.body_parentid[body])
   return body==root
  self.dependencies={s['index']:tuple(i for i,root in enumerate(roots)if descendant(int(ik.model.geom_bodyid[s['index']]),root))for s in self.shapes}
  self._occupancy_cache={};self.cache_hits=0;self.cache_misses=0
  util.configuration(ik,state);r=Rotation.from_quat(state['quaternion_xyzw']).as_matrix();held_world=held@r.T+state['position']
  near=cKDTree(held_world).query(self.points)[0]<.012
  robot=~self.g.non_robot_mask(self.points,state,margin=.001)
  # Masked source robot/contact points stay present and are not assumed static.
  self.groups=np.where(robot,2,np.where(near,1,0));self.group_names=['current_observed_ownership_unknown','near_template_ownership_unknown','source_robot_or_contact_unknown']
  self.baseline=self.occupants(state['q']);self.baseline_contacts=self.native_contacts()
 def part(self,index):
  name=self.ik.model.geom(index).name or ''
  if 'finger1'in name:return 'finger1'
  if 'finger2'in name:return 'finger2'
  if 'hand_collision'in name:return 'palm'
  if 'link7_collision'in name:return 'wrist'
  return self.ik.model.body(int(self.ik.model.geom_bodyid[index])).name or f'body_{int(self.ik.model.geom_bodyid[index])}'
 def native_contacts(self):return {tuple(sorted((int(c.geom1),int(c.geom2))))for c in self.ik.data.contact if c.dist<=0}
 def distances(self,shape,points):
  idx=shape['index'];d=self.ik.data;local=(points-d.geom_xpos[idx])@d.geom_xmat[idx].reshape(3,3);size=shape['size'];kind=shape['kind']
  if kind==7:
   planes=shape['equations'];value=np.empty(len(local))
   for start in range(0,len(local),1024):value[start:start+1024]=(local[start:start+1024]@planes[:,:3].T+planes[:,3]).max(axis=1)
   return value
  if kind==6:return util.box_distance(local,np.array([-size,size]))
  if kind==2:return np.linalg.norm(local,axis=1)-size[0]
  if kind==3:local[:,2]-=np.clip(local[:,2],-size[1],size[1]);return np.linalg.norm(local,axis=1)-size[0]
  if kind==5:
   d2=np.column_stack([np.linalg.norm(local[:,:2],axis=1)-size[0],np.abs(local[:,2])-size[1]])
   return np.minimum(d2.max(axis=1),0)+np.linalg.norm(np.maximum(d2,0),axis=1)
  return (np.linalg.norm(local/size,axis=1)-1)*np.min(size)
 def occupants(self,q,fingers=None):
  util.configuration(self.ik,self.state,q,fingers);values={};qkey=np.asarray(q,dtype=np.float64).tobytes();finger_values=self.state['finger_joint_positions']if fingers is None else fingers
  for shape in self.shapes:
   index=shape['index'];part=self.parts[index];key=(qkey,index,tuple(float(finger_values[i])for i in self.dependencies[index]))
   if key in self._occupancy_cache:
    self.cache_hits+=1;cached=self._occupancy_cache[key];old=values.setdefault(part,{})
    for i,d in cached.items():old[i]=min(old.get(i,float('inf')),d)
    continue
   self.cache_misses+=1
   radius=sum(shape['size'][:2])if shape['kind']==3 else shape['radius'];ids=np.asarray(self.tree.query_ball_point(self.ik.data.geom_xpos[index],radius+.004),int)
   if not len(ids):self._occupancy_cache[key]={};continue
   # Native shape occupancy and signed-separation evidence share frozen points.
   selected=self.g.inside(shape,self.points[ids],.004);ids=ids[selected]
   if not len(ids):self._occupancy_cache[key]={};continue
   distances=self.distances(shape,self.points[ids]);part=self.parts[index];old=values.setdefault(part,{})
   cached={int(i):float(d)for i,d in zip(ids,distances)};self._occupancy_cache[key]=cached
   for i,d in cached.items():old[i]=min(old.get(i,float('inf')),d)
  return values
 def compare(self,q,fingers=None):
  occupied=self.occupants(q,fingers);report={};ordinary_new=[];ordinary_worse=[]
  for part in sorted(set(occupied)|set(self.baseline)|set(self.parts.values())):
   now,base=occupied.get(part,{}),self.baseline.get(part,{})
   groups={}
   for group,name in enumerate(self.group_names):
    current={i for i in now if self.groups[i]==group};initial={i for i in base if self.groups[i]==group};new=current-initial;persist=current&initial;left=initial-current
    worsening=max((max(0.,base[i]-now[i])for i in persist),default=0.)
    witness=sorted(new,key=lambda i:now[i])[:3]
    groups[name]={'baseline_expanded_envelope_points':len(initial),'current_expanded_envelope_points':len(current),'new_point_ids_count':len(new),'persistent_point_ids_count':len(persist),'exited_point_ids_count':len(left),'maximum_baseline_separation_worsening_m':worsening,'minimum_signed_separation_m':min((now[i]for i in current),default=None),'new_witnesses':[{'point_id':i,'pixel_id':self.ids[i],'world_m':self.points[i].tolist(),'signed_separation_m':now[i]}for i in witness]}
    if group==0:ordinary_new.append(len(new));ordinary_worse.append(worsening)
   report[part]=groups
  contacts=self.native_contacts();new_contacts=contacts-self.baseline_contacts
  return {'parts':report,'new_native_robot_contact_pairs':[list(pair)for pair in sorted(new_contacts)],'source_native_robot_contact_pairs':[list(pair)for pair in sorted(self.baseline_contacts)],'soft_vector':{'max_new_points_any_moving_part':max(ordinary_new,default=0),'sum_new_points_all_moving_parts':sum(ordinary_new),'max_baseline_separation_worsening_m':max(ordinary_worse,default=0.),'new_native_robot_contact_pairs':len(new_contacts)}}


def compile_joint_branch(executor,goal,seed,deadline,*,via=None):
 """Native solve + native quintic arrays + native seal; NEVER physics/clearance veto.

 All array targets are freshly solved from this actual source. A historical
 entry contributes only a full pose, never old joint commands or completed events.
 """
 began=time.perf_counter();ik=executor.ik;state=executor.robot.state();q0=np.array(state['q']);targets=[];solutions=[]
 if via is not None:
  with ik.limit_search(max(.001,deadline-time.perf_counter())):solution=ik.solve(via['position'],via['quaternion_xyzw'],q0)
  targets.append(solution.q.copy());solutions.append(solution)
 with ik.limit_search(max(.001,deadline-time.perf_counter())):solution=ik.solve(goal['position'],goal['quaternion_xyzw'],seed)
 targets.append(solution.q.copy());solutions.append(solution);trajectory=joint_trajectory(q0,targets);trajectory[-1]=targets[-1]
 if len(trajectory)+80>executor.robot.max_steps-state['step']:raise RuntimeError('Insufficient episode budget for exact frozen trajectory')
 if not np.isfinite(trajectory).all()or np.any(trajectory<ik.lower)or np.any(trajectory>ik.upper):raise ValueError('Nonfinite or joint-limit-invalid trajectory')
 p,r=ik.fk(targets[-1]);pe=float(np.linalg.norm(p-goal['position']));re=float((Rotation.from_matrix(r)*Rotation.from_quat(goal['quaternion_xyzw']).inv()).magnitude())
 if pe>.0005 or re>np.deg2rad(.5):raise IKError('Endpoint FK exceeds existing native solve tolerance')
 planned={'event':'motion_planned','source_step':state['step'],'target_position':deepcopy(goal['position']),'target_quaternion_xyzw':deepcopy(goal['quaternion_xyzw']),'waypoints':([via]if via is not None else [])+[deepcopy(goal)],'trajectory_steps':len(trajectory),'planning_wall_s':time.perf_counter()-began,'ik_wall_s':sum(s.elapsed_s for s in solutions),'ik_solves':len(solutions),'joint_target_final':targets[-1].tolist(),'ik_endpoint_position_error_m':pe,'ik_endpoint_rotation_error_rad':re,'gripper_command':state['gripper_command'],'collision_checked':False,'tracking_tolerances':executor._tracking_tolerances(.005),'planning_method':'fresh exact-full-goal IK branch, native rest-to-rest joint interpolation; intermediate EEF is NOT the original Cartesian line'}
 return seal_motion({'version':1,'executor_identity':id(executor),'source_state':source_state(state),'planned':planned,'trajectory':trajectory.tolist(),'settle_steps':80,'position_tolerance_m':.005})


def summarize(reports):
 vectors=[r['soft_vector']for r in reports]
 return {'checked_configurations':len(vectors),'max_new_points_any_moving_part':max((v['max_new_points_any_moving_part']for v in vectors),default=0),'max_sum_new_points_all_moving_parts':max((v['sum_new_points_all_moving_parts']for v in vectors),default=0),'mean_sum_new_points_all_moving_parts':float(np.mean([v['sum_new_points_all_moving_parts']for v in vectors]))if vectors else None,'max_baseline_separation_worsening_m':max((v['max_baseline_separation_worsening_m']for v in vectors),default=0.),'max_new_native_robot_contact_pairs':max((v['new_native_robot_contact_pairs']for v in vectors),default=0)}


def propose_geometry(state,goal,held,remaining_open):
 state=deepcopy(state)
 if 'tool_axes_world'not in state:
  r=Rotation.from_quat(state['quaternion_xyzw']).as_matrix();state['tool_axes_world']={'closing_axis':r[:,0].tolist(),'finger_direction':r[:,2].tolist()}
 origin=np.array(state['position']);quat=state['quaternion_xyzw'];residual=np.array(goal['position'])-origin;scale=float(np.mean(remaining_open));rows=[]
 def add(kind,pose,**extra):
  rotation=Rotation.from_quat(pose['quaternion_xyzw'])*Rotation.from_quat(quat).inv();ref=util.held_reference_offset(held,pose['quaternion_xyzw'])
  rows.append({'candidate_id':f'C{len(rows)}','kind':kind,'pose':deepcopy(pose),'waypoints':[deepcopy(pose)],'delta_from_actual_world_m':(np.array(pose['position'])-origin).tolist(),'delta_from_original_goal_world_m':(np.array(pose['position'])-goal['position']).tolist(),'world_rotation_vector_from_actual_rad':rotation.as_rotvec().tolist(),'angle_from_actual_deg':float(np.rad2deg(rotation.magnitude())),'held_bottom_alignment_world_m':(np.array(pose['position'])+ref).tolist(),**extra})
 add('measured_zero_motion_control',{k:state[k]for k in ['position','quaternion_xyzw']})
 add('original_goal_retry_control',goal,known_stagnated_retry=True)
 add('half_measured_residual',{'position':(origin+.5*residual).tolist(),'quaternion_xyzw':quat})
 horizontal=residual.copy();horizontal[2]=0
 if np.linalg.norm(horizontal)<1e-10:horizontal=np.asarray(state['tool_axes_world']['closing_axis'])*[1,1,0]
 if np.linalg.norm(horizontal)<1e-10:horizontal=np.array([1.,0,0])
 horizontal/=np.linalg.norm(horizontal);add('opposite_lateral_residual',{'position':(origin-scale*horizontal).tolist(),'quaternion_xyzw':quat})
 radius=float(np.linalg.norm(held,axis=1).max());angle=float(np.arctan2(scale,radius));finger=np.asarray(state['tool_axes_world']['finger_direction']);axis=0 if abs(finger[1])>=abs(finger[0])else 1;sign=-np.sign(finger[1])if axis==0 else np.sign(finger[0]);sign=sign or 1
 newq=(Rotation.from_rotvec(np.eye(3)[axis]*angle*sign)*Rotation.from_quat(quat)).as_quat().tolist();anchor=np.asarray(goal['position'])+util.held_reference_offset(held,goal['quaternion_xyzw']);pos=anchor-util.held_reference_offset(held,newq)
 add('world_axis_rotation_preserve_derived_original_goal_reference',{'position':pos.tolist(),'quaternion_xyzw':newq},rotation_axis='XYZ'[axis],rotation_angle_rad=float(angle*sign),derived_goal_reference_world_m=anchor.tolist(),anchor_scope='Derived original-goal held_bottom shape reference, not a new measured support anchor; original selection semantics require B review')
 return rows,{'remaining_open_travel_m':remaining_open.tolist(),'translation_scale_m':scale,'rotation_angle_rad':angle,'rotation_radius_m':radius,'source':'actual slider remaining mechanical OPEN travel; original carried-template radius; actual goal residual; no task coordinates or generic mm/degree clip'}


def render_predictions(out,fixture,rows,held,reference,ik,state):
 """Full native images, predicted envelopes; reference labelled as derived."""
 from PIL import Image,ImageDraw,ImageFont
 from scipy.spatial import ConvexHull
 try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
 except OSError:font=ImageFont.load_default()
 paths=[]
 for cam in ['agentview','robot0_eye_in_hand']:
  native=Image.open(fixture/'source-native'/f'{cam}.png').convert('RGB')
  with np.load(fixture/'source-native'/f'{cam}.npz')as z:frame={k:z[k].copy()for k in z.files}
  panels=[]
  for row in rows:
   panel=native.copy();draw=ImageDraw.Draw(panel);pose=row['pose'];rotation=Rotation.from_quat(pose['quaternion_xyzw']).as_matrix();origin=np.array(pose['position'])
   if row['status']in ['compiled','zero_motion_control']:
    for bounds in util.boxes(ik,state,row['joint_target_final']).values():
     uv,ok=util.project(util.corners(bounds)@rotation.T+origin,frame)
     if ok.all():
      hull=ConvexHull(uv);poly=[tuple(v)for v in uv[hull.vertices]];draw.line(poly+[poly[0]],fill='#40dcff',width=2)
   uv,ok=util.project(held@rotation.T+origin,frame)
   for u,v in uv[ok][::max(1,len(held)//700)]:
    if 0<=u<panel.width and 0<=v<panel.height:draw.point((u,v),fill='#ffb340')
   uv,ok=util.project(np.array([reference,row['held_bottom_alignment_world_m'],origin]),frame)
   for (u,v),valid,colour in zip(uv,ok,['#ff65e7','#fff44f','#40ff70']):
    if valid and 0<=u<panel.width and 0<=v<panel.height:draw.ellipse((u-4,v-4,u+4,v+4),outline=colour,width=2)
   label=Image.new('RGB',(panel.width,panel.height+125),'#131b28');label.paste(panel,(0,125));d=ImageDraw.Draw(label)
   delta=(np.array(row['delta_from_actual_world_m'])*1000).round(2).tolist();angle=np.rad2deg(row['world_rotation_vector_from_actual_rad']).round(2).tolist()
   lines=[row['candidate_id']+' PREDICTED / '+row['status'],f'dXYZ(actual)={delta} mm',f'world rotvec={angle} deg','cyan=known hand; orange=carried hypothesis','pink=DERIVED original-goal shape reference','yellow=derived held-bottom; green=EEF target']
   for i,line in enumerate(lines):d.text((7,4+i*20),line,font=font,fill='white')
   panels.append(label)
  for page in range((len(panels)+3)//4):
   sheet=Image.new('RGB',(native.width*2,(native.height+125)*2),'#131b28')
   for j,panel in enumerate(panels[page*4:page*4+4]):sheet.paste(panel,((j%2)*panel.width,(j//2)*panel.height))
   path=out/f'PREDICTED-{cam}-{page+1}.png';sheet.save(path);paths.append(path.name)
 return paths


def generate(base,numerical_budget_s=15.):
 """Caller must wait for fixture seal. Produces at most 8 proposals, no dispatch."""
 began=time.perf_counter();deadline=began+numerical_budget_s;base=Path(base);fixture=base/'fixture';out=base/'proposals-v1';out.mkdir(parents=True,exist_ok=True)
 owner=util.read(base/'fixture-manifest.json');state=util.read(fixture/'source_state.json');assert record_digest(state)==owner['source_state_canonical_sha256'];robot=util.FrozenRobot(fixture);executor=MotionExecutor(robot);ik=executor.ik;util.configuration(ik,state);before=ik.data.qpos.copy();before_fk=ik._site_pose()
 goal=util.read(fixture/'original_parameters.json');held_full=np.load(fixture/'references/carried_reference.npz')['eef_xyz_m'];held,held_ids=util.voxel(held_full);open_end=[]
 for name in state['finger_joint_names']:
  lo,hi=ik.model.jnt_range[ik.model.joint(name).id];open_end.append(float(hi if lo==0 else lo))
 rows,scale=propose_geometry(state,goal,held_full,np.abs(np.asarray(open_end)-state['finger_joint_positions']));attempts=[];native={}
 compile_started=time.perf_counter()
 with util.restore(ik):
  for row in rows:
   if row['candidate_id']=='C0':row.update(status='zero_motion_control',trajectory_steps=0,joint_target_final=state['q']);continue
   if time.perf_counter()>=deadline-8:row['status']='unknown_numerical_budget_exhausted';continue
   try:
    with util.restore(ik),ik.limit_search(max(.001,min(.7,deadline-8-time.perf_counter()))):motion=executor.prepare_motion(row['waypoints'])
    native[row['candidate_id']]=motion;row['status']='compiled'
   except (IKError,ValueError,RuntimeError)as exc:row.update(status='unknown_ik_timeout'if 'time budget'in str(exc)else 'invalid_numerical_or_episode_budget',error=str(exc))
  nominal=native.get('C1');nominal_q=np.array(nominal['planned']['joint_target_final'])if nominal else np.asarray(state['q']);span=ik.upper-ik.lower;branch_motions=[]
  for joint,sign in [(0,1),(2,-1),(4,1),(0,-1),(2,1),(4,-1)]:
   if len(branch_motions)>=2 or time.perf_counter()>=deadline-7:break
   seed=np.clip(np.asarray(state['q'])+np.eye(7)[joint]*sign*.2*span,ik.lower,ik.upper);attempt={'joint_index':joint,'sign':sign,'seed_q':seed.tolist()};attempts.append(attempt)
   try:
    with util.restore(ik):motion=compile_joint_branch(executor,goal,seed,min(deadline-7,time.perf_counter()+.5))
    end=np.asarray(motion['planned']['joint_target_final']);difference=float(np.max(np.abs(end-nominal_q)))
    if difference<=.02 or any(np.max(np.abs(end-np.asarray(old['planned']['joint_target_final'])))<=.02 for old in branch_motions):attempt.update(status='same_branch_within_existing_joint_tracking_tolerance',max_delta_from_nominal_rad=difference);continue
    template=deepcopy(rows[1]);template.update(candidate_id=f'C{len(rows)}',kind='new_exact_original_full_EEF_goal_joint_branch',known_stagnated_retry=False,status='compiled',joint_branch_max_delta_from_nominal_rad=difference,branch_seed=attempt,waypoints=[deepcopy(goal)]);rows.append(template);native[template['candidate_id']]=motion;branch_motions.append(motion);attempt['status']='distinct_branch_compiled'
   except (IKError,ValueError,RuntimeError)as exc:attempt.update(status='unknown_ik_timeout'if 'time budget'in str(exc)else 'no_solution_for_this_start',error=str(exc))
  # If no meaningful new branch was found, make the uncertainty explicit.
  branch_status={'requested':2,'compiled_distinct':len(branch_motions),'not_found_within_budget_is_physical_impossibility':False}
  history_paths=list(fixture.glob('history-entry-*.json'));history_path=max(history_paths,key=lambda p:util.read(p)['step'])if history_paths else fixture/'history_entry.json'
  if history_path.exists()and len(rows)<8 and time.perf_counter()<deadline-6:
   entry=util.read(history_path);entry_pose=entry.get('pose',{k:entry[k]for k in ['position','quaternion_xyzw']});seed=np.asarray(branch_motions[0]['planned']['joint_target_final'])if branch_motions else np.clip(np.asarray(state['q'])+.2*span*np.array([1,0,-1,0,1,0,0]),ik.lower,ik.upper)
   try:
    with util.restore(ik):motion=compile_joint_branch(executor,goal,seed,min(deadline-6,time.perf_counter()+.7),via=entry_pose)
    template=deepcopy(rows[1]);template.update(candidate_id=f'C{len(rows)}',kind='NEW_retreat_to_actual_prior_entry_then_new_joint_branch',known_stagnated_retry=False,status='compiled',waypoints=[entry_pose,deepcopy(goal)],history_entry=entry,event_scope='New motion from current source, not replay of previously completed event or old arrays');rows.append(template);native[template['candidate_id']]=motion
   except (IKError,ValueError,RuntimeError)as exc:branch_status['retreat_candidate_status']='unknown_or_numerical_failure';branch_status['retreat_error']=str(exc)
  for row in rows:
   if row['status']!='compiled':continue
   motion=native[row['candidate_id']];validate_motion(motion,state,id(executor));path=out/f"{row['candidate_id']}-motion.json";util.write(path,motion);row.update(compiled_motion_file=path.name,compiled_file_sha256=util.sha(path),artifact_id=motion['artifact_id'],trajectory_array_sha256=hashlib.sha256(np.asarray(motion['trajectory'],np.float64).tobytes()).hexdigest(),trajectory_steps=len(motion['trajectory']),joint_target_final=motion['planned']['joint_target_final'],ik_endpoint_position_error_m=motion['planned']['ik_endpoint_position_error_m'],ik_endpoint_rotation_error_rad=motion['planned']['ik_endpoint_rotation_error_rad'],planning_method=motion['planned'].get('planning_method','native Cartesian prepare_motion'))
  compile_wall_s=time.perf_counter()-compile_started;evidence_started=time.perf_counter()
  evidence=Evidence(ik,state,fixture,held);np.savez_compressed(out/'evidence.npz',world_points_m=evidence.points,ownership_group=evidence.groups,carried_original_sample_indices=held_ids,carried_local=held);util.write(out/'evidence_indices.json',{'pixel_ids':evidence.ids,'group_names':evidence.group_names,'grid_m':.004,'robot_or_contact_margin_m':.001,'near_template_radius_m':.012,'baseline_scope':'expanded known robot shape proximity, not actual contact or independent obstacle identity'})
  valid=[row for row in rows if row['status']in ['compiled','zero_motion_control']];route_reports={r['candidate_id']:[]for r in valid};open_reports={r['candidate_id']:[]for r in valid};cursors={r['candidate_id']:0 for r in valid};commands={r['candidate_id']:np.vstack([state['q'],native[r['candidate_id']]['trajectory']])if r['status']=='compiled'else np.array([state['q']])for r in valid}
  # OPEN extremes first, then complete independent grid; no dynamics implied.
  grid=np.array(np.meshgrid(*[np.linspace(a,b,3)for a,b in zip(state['finger_joint_positions'],open_end)],indexing='ij')).reshape(2,-1).T
  # Endpoint OPEN evidence also includes every arm/hand/wrist shape, not fingers only.
  for index in [0,8,2,6,4,1,3,5,7]:
   fingers=grid[index]
   for row in valid:
    if time.perf_counter()>=deadline-2:continue
    open_reports[row['candidate_id']].append({'sample_index':index,'finger_joint_m':fingers.tolist(),**evidence.compare(row['joint_target_final'],fingers)})
  # Remaining budget: round-robin actual sealed native command arrays.
  while time.perf_counter()<deadline-1:
   progress=False
   for row in valid:
    cid=row['candidate_id'];cursor=cursors[cid]
    if cursor>=len(commands[cid])or time.perf_counter()>=deadline-1:continue
    report=evidence.compare(commands[cid][cursor]);eef_position,eef_rotation=ik._site_pose();route_reports[cid].append({'command_index':cursor-1,'eef_position_world_m':eef_position.tolist(),'eef_quaternion_xyzw':Rotation.from_matrix(eef_rotation).as_quat().tolist(),**report});cursors[cid]+=1;progress=True
   if not progress:break
  for row in valid:
   cid=row['candidate_id'];route=route_reports[cid];opening=open_reports[cid];row['route_summary']={**summarize(route),'required_configurations':len(commands[cid]),'checked_fraction':len(route)/len(commands[cid]),'coverage':'complete_native_commands'if len(route)==len(commands[cid])else 'partial_budget_unknown','continuous_swept_collision_certified':False};row['opening_summary']={**summarize(opening),'required_configurations':9,'checked_fraction':len(opening)/9,'coverage':'complete_independent_grid'if len(opening)==9 else 'partial_budget_unknown','actual_opening_predicted':False};util.write(out/f'{cid}-all-part-evidence.json',{'route':route,'opening':opening});row['all_part_evidence_file']=f'{cid}-all-part-evidence.json'
   if route:
    positions=np.array([sample['eef_position_world_m']for sample in route]);rotations=Rotation.from_quat([sample['eef_quaternion_xyzw']for sample in route]);row['route_summary']['eef_path_evidence']={'bounds_world_m':[positions.min(axis=0).tolist(),positions.max(axis=0).tolist()],'sampled_path_length_m':float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),'max_rotation_from_source_deg':float(np.rad2deg((rotations*Rotation.from_quat(state['quaternion_xyzw']).inv()).magnitude()).max()),'max_rotation_from_original_goal_deg':float(np.rad2deg((rotations*Rotation.from_quat(goal['quaternion_xyzw']).inv()).magnitude()).max()),'scope':'Same checked exact native command prefix; full only when route coverage is complete, no physical execution'}
  evidence_wall_s=time.perf_counter()-evidence_started;render_started=time.perf_counter()
  actual_boxes=util.boxes(ik,state);anchor=np.asarray(goal['position'])+util.held_reference_offset(held_full,goal['quaternion_xyzw']);images=render_predictions(out,fixture,rows,held,anchor,ik,state);render_wall_s=time.perf_counter()-render_started
 assert np.array_equal(before,ik.data.qpos);assert all(np.array_equal(a,b)for a,b in zip(before_fk,ik._site_pose()))
 def rankkey(row):
  a,b=row['route_summary'],row['opening_summary'];complete=a['coverage']=='complete_native_commands'and b['coverage']=='complete_independent_grid'
  if not complete:return (1,-min(a['checked_fraction'],b['checked_fraction']),0,0,0.,0.,int(row['candidate_id'][1:]))
  return (0,0,max(a['max_new_native_robot_contact_pairs'],b['max_new_native_robot_contact_pairs']),max(a['max_new_points_any_moving_part'],b['max_new_points_any_moving_part']),max(a['max_baseline_separation_worsening_m'],b['max_baseline_separation_worsening_m']),a['max_sum_new_points_all_moving_parts']+b['max_sum_new_points_all_moving_parts'],int(row['candidate_id'][1:]))
 ranking=sorted(valid,key=rankkey)
 # Event records come from owner fixture, never guessed or prebound here.
 event_path=fixture/'original_following_events.json';events=util.read(event_path)if event_path.exists()else {'status':'unknown_missing_explicit_original_following_events','no_future_absolute_binding':True}
 manifest={'schema':'sketchik.finite-geometric-choice.v2','source_step':state['step'],'source_state':state,'source_state_sha256':record_digest(state),'source_fixture_manifest_sha256':util.sha(base/'fixture-manifest.json'),'program_sha256':util.sha(__file__),'utility_dependency_sha256':util.sha(util.__file__),'input_file_sha256':{str(p.relative_to(fixture)):util.sha(p)for p in fixture.rglob('*')if p.is_file()},'candidates':rows,'program_ranking':[r['candidate_id']for r in ranking],'program_ranking_before_B':[r['candidate_id']for r in ranking],'ranking_vectors':{r['candidate_id']:list(rankkey(r))for r in ranking},'ranking_rule':'Complete evidence ranked by soft lexicographic new native robot contact pairs, worst single moving-part new observed point count, worst persistent-baseline separation worsening, total new moving-part point exposure, then candidate ID. Partial evidence is ordered only by checked fraction and ID, NEVER by low partial overlap counts. Complete and partial coverage classes are explicit. ALL moving links/fingers/palm/wrist included. Existing source baseline alone is not a new overlap. Near-template/source-robot-or-contact groups fully recorded but ownership unknown and excluded from independent-obstacle score; no geometry veto. Incomplete evidence is unknown, not clear or physical no-solution.','original_goal':goal,'original_following_events':events,'future_relative_bindings':'UNBOUND until their actual original event entry','scale_derivation':scale,'branch_attempts':attempts,'branch_status':branch_status,'opening_joint_grid_m':grid.tolist(),'B_images':images,'numerical_budget_s':numerical_budget_s,'numerical_budget_policy':'Deadline for compile and round-robin all-command evidence; final bounded four-image rendering/serialization can finish after deadline. Coverage explicit, never infer untested clearance.','compile_wall_s':compile_wall_s,'evidence_wall_s':evidence_wall_s,'render_wall_s':render_wall_s,'geometry_cache':{'method':'exact arm q bytes + per-shape actual finger-joint body ancestry dependencies','hits':evidence.cache_hits,'misses':evidence.cache_misses,'shape_finger_dependencies':{str(i):list(v)for i,v in evidence.dependencies.items()},'finger_joints':state['finger_joint_names']},'total_wall_s':time.perf_counter()-began,'physical_steps':0,'model_requests':0,'state_restore':{'whole_qpos_exact':True,'actual_fk_exact':True,'actual_fingers_exact':True},'selection':None,'limitations':['Frozen observations and original point IDs only; occlusion, dynamics, identity, actual grasp/slip and support unknown.','Signed mesh plane separations are conservative lower bounds, not exact exterior surface distance.','Every route command checked only if reported complete; continuous swept motion unknown.','Joint branch interpolation can deviate from Cartesian path and intermediate orientation.','Retained carried template is a geometric hypothesis; no contact/holding/success certification.', 'Robot all-part checks do not audit carried-object/environment or new carried-object/arm intersections.','Current task tests do not establish general stable T2 or multipoint grasp capability.']}
 snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
 import shutil
 shutil.copy2(__file__,snapshot/Path(__file__).name);shutil.copy2(util.__file__,snapshot/Path(util.__file__).name)
 util.write(out/'manifest.json',manifest);util.write(out/'metrics.json',{'manifest_sha256':record_digest(manifest),'source_state_sha256':manifest['source_state_sha256'],'program_ranking':manifest['program_ranking'],'candidates':[{k:r[k]for k in ['candidate_id','kind','status','pose','waypoints','delta_from_actual_world_m','world_rotation_vector_from_actual_rad','route_summary','opening_summary','joint_branch_max_delta_from_nominal_rad','planning_method']if k in r}for r in rows],'original_goal':goal,'original_following_events':events,'limitations':manifest['limitations'],'images':images})
 print(json.dumps({'manifest_file_sha256':util.sha(out/'manifest.json'),'canonical_manifest_sha256':record_digest(manifest),'ranking':manifest['program_ranking'],'total_s':manifest['total_wall_s'],'branch_status':branch_status,'images':images}));return manifest

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',required=True,type=Path);p.add_argument('--numerical-budget-s',type=float,default=15.);a=p.parse_args();generate(a.base,a.numerical_budget_s)
