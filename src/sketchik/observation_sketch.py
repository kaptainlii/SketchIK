"""A bounded pre-manipulation camera stage with exact visible point anchors."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .cloud_selection import resolve_cloud_point, write_views
from .guided_observation import camera_route
from .libero import back_project
from .observed_clearance import ObservedClearance
from .planning import image_part, planning_dialogue
from .program_scan import look_at, unit
from .robot_geometry import hand_bounds_in_eef
from .scene_catalog import refresh_component_evidence
from .scene_cloud import frame_points
from .stage_context import ACQUISITION_RECORD
from .tools import obj, public


CAMERAS = ('agentview', 'robot0_eye_in_hand')


def toolset(identities):
    text = {'type':'string', 'minLength':1}
    step = {'type':'integer', 'minimum':0}
    pixel = {'type':'array', 'minItems':2, 'maxItems':2,
        'items':{'type':'integer', 'minimum':0, 'maximum':1023}}
    image = obj({'kind':{'const':'image_point'}, 'observation_id':text,
        'camera':{'enum':list(CAMERAS)}, 'pixel_xy':pixel}, ['kind','observation_id','camera','pixel_xy'])
    cloud = obj({'kind':{'const':'cloud_point'}, 'view_id':text, 'pixel_xy':pixel,
        'group_id':{'type':'integer', 'minimum':0}}, ['kind','view_id','pixel_xy'])
    observe = obj({'source_step':step, 'object_id':{'enum':sorted(identities)}, 'anchor':{'oneOf':[image, cloud]},
        'view_from_world':{'type':'array', 'minItems':3, 'maxItems':3, 'items':{'type':'number'},
            'description':'Direction FROM the selected point TOWARD the desired wrist camera, in world axes. '
                'Use the displayed compass and observed surfaces to choose the side.'},
        'standoff_m':{'type':'number', 'minimum':.18, 'maximum':.75,
            'description':'Optional framing distance in metres; program can increase it for the observed target and hand.'},
        'intent':text}, ['source_step','object_id','anchor','view_from_world','intent'])
    done = obj({'source_step':step}, ['source_step'])
    return [{'type':'function', 'function':{'name':name, 'description':description, 'parameters':schema}}
        for name, description, schema in (
            ('observe_sketch', 'One optional pre-manipulation camera sketch. Select an already displayed point and viewing side, '
                'keep the gripper open. Program checks IK and returns actual RGB-D and a rebuilt detail point view.', observe),
            ('finish_observation', 'Finish the observation stage and return to the manipulation start pose.', done))]


class ObservationSketches:
    def __init__(self, hub, catalog, handoff, messages, max_captures, max_ik_candidates):
        self.hub, self.robot, self.catalog = hub, hub.robot, catalog
        self.emit = hub.emit
        self.messages = messages
        self.fatal = False
        self.objects = {item['object_id']:item for item in handoff['objects']}
        self.max_captures, self.max_ik_candidates = max_captures, max_ik_candidates
        self.captures = []
        self.attempts = []
        self.folder = hub.run/'observation_sketches'
        self.folder.mkdir(exist_ok=True)
        self.schemas = toolset(self.objects)
        sent = {part['image_url']['url'] for msg in messages if isinstance(msg.get('content'), list)
            for part in msg['content'] if part.get('type')=='image_url'}
        self.views = {view['view_id']:{**view, 'selectable':True} for view in catalog['views']
            if 'view_id' in view and image_part(Path(view['image_file']))['image_url']['url'] in sent}

    def _shown_rgb(self):
        shown = {part['image_url']['url'] for msg in self.messages if isinstance(msg.get('content'), list)
            for part in msg['content'] if part.get('type')=='image_url'}
        return {key for key, (_, picture) in self.hub._display_cache.items()
            if picture['image_url']['url'] in shown}

    def _anchor(self, anchor):
        if anchor['kind']=='cloud_point':
            views = list(self.views.values())
            point, data = resolve_cloud_point(anchor, views, views)
            return point, {key: value for key, value in data.items() if key != 'cloud_file'}
        key = anchor['observation_id'], anchor['camera']
        if key not in self._shown_rgb():
            raise ValueError('Observation anchor must come from a displayed native RGB image')
        display, _ = self.hub._display_cache[key]
        if 'panel_bounds_xyxy' in display:
            left, top, right, bottom = display['panel_bounds_xyxy']
            x, y = anchor['pixel_xy']
            if left <= x < right and top <= y < bottom:
                raise ValueError('The world compass is not an observed point')
        frame = self.hub.observations[key[0]][key[1]]
        return back_project(frame, anchor['pixel_xy']), {**anchor, 'source_step':frame['step']}

    def _prepare(self, aim, bearing, distance, components, state, clearance, wrist):
        rotation = Rotation.from_quat(state['quaternion_xyzw']).as_matrix()
        bounds = hand_bounds_in_eef(self.hub.executor.ik, *self.hub.executor.ik.fk(state['q']))
        if bounds is None:
            raise ValueError('Known hand extent is required for observation framing')
        old_camera = np.asarray(wrist['world_from_camera'])
        eef = np.eye(4)
        eef[:3,:3], eef[:3,3] = rotation, state['position']
        mount = np.linalg.inv(old_camera) @ eef
        corners = np.asarray(list(product(*zip(*bounds))))
        reach = float((corners @ mount[:3,:3].T + mount[:3,3])[:,2].max())
        target = np.concatenate([np.asarray(list(product(*zip(*component['observed_bounds_world_m']))))
            for component in components])
        height = max(item['observed_bounds_world_m'][1][2] for item in self.catalog['components'].values()) + .15
        # Try modest roll, distance and azimuth variants on the requested side only.
        variants = [(0,0,0), (0,0,22), (0,0,-22), (0,.07,0),
            (-12,0,0), (12,0,0), (-12,.07,22), (12,.07,-22)]
        attempts = []
        for azimuth, more, roll in variants[:self.max_ik_candidates]:
            direction = Rotation.from_euler('z', azimuth, degrees=True).apply(bearing)
            standoff = max(distance + more, float(((target-aim) @ direction).max()) + reach + .03)
            eye = aim + standoff * direction
            right = np.cross(-direction, [0.,0.,1.])
            if np.linalg.norm(right) < 1e-6:
                right = old_camera[:3,0]
            right = Rotation.from_rotvec(direction * np.deg2rad(roll)).apply(right)
            camera = look_at(eye, aim, right)
            desired = camera @ mount
            pose = {'position':desired[:3,3].tolist(),
                'quaternion_xyzw':Rotation.from_matrix(desired[:3,:3]).as_quat().tolist()}
            attempt = {'camera_position_m':eye.tolist(), 'azimuth_adjustment_deg':azimuth, 'roll_deg':roll}
            attempts.append(attempt)
            try:
                route = camera_route(self.hub, clearance, state, pose, height)
                motion = self.hub.executor.prepare_motion(route['waypoints'], position_tolerance_m=.012)
            except (ValueError, RuntimeError) as exc:
                if not isinstance(exc, ValueError) and type(exc).__name__ != 'IKError':
                    raise
                attempt['error'] = str(exc)
                continue
            attempt['compiled_motion_id'] = motion['artifact_id']
            return motion, attempts
        return None, attempts

    def _preview(self, identity, target, components, clearance):
        state = self.robot.state()
        low = np.min([v['observed_bounds_world_m'][0] for v in components], axis=0)-.035
        high = np.max([v['observed_bounds_world_m'][1] for v in components], axis=0)+.035
        chunks, sources = [], []
        for index, camera in enumerate(CAMERAS):
            frame = self.hub.observations[identity][camera]
            if frame['step'] != state['step']:
                raise RuntimeError('Observation preview requires same-step dual RGB-D')
            points, rgb, uv = frame_points(frame)
            ids = np.flatnonzero(np.all((points >= low) & (points <= high), axis=1)
                & (uv[:,0]%2 == 0) & (uv[:,1]%2 == 0))
            ids = ids[clearance.non_robot_mask(points[ids], state)]
            chunks.append((points[ids],rgb[ids],uv[ids],np.full(len(ids),index,np.uint16)))
            sources.append({'observation_id':identity,'camera':camera,'source_step':state['step']})
        xyz, rgb, uv, ids = map(np.concatenate, zip(*chunks))
        prefix = f'observe_{identity}'
        path = self.folder/(prefix+'_points.npz')
        np.savez(path, world_xyz_m=xyz, rgb=rgb, pixel_xy=uv, source_index=ids)
        wrist = self.hub.observations[identity][CAMERAS[1]]
        eye = -np.asarray(wrist['world_from_camera'])[:3,2]
        views = write_views(path, sources, self.folder, prefix, eye,
            role='New measured local context; point anchors for observation',
            directions=[('detail', eye), ('top',(0,0,1.))], size=getattr(self.hub.robot,'size',1024))
        cards, images = [], []
        for view in views:
            self.views[view['view_id']] = view
            card = {key:view[key] for key in ('view_id','width','height','point_count','source_observations')
                if key in view}
            card.update(object_hint=target, sources=sources, selectable_for_observation=True)
            cards.append(card)
            images.extend([{'type':'text','text':json.dumps(card)}, image_part(Path(view['image_file']))])
        return cards, images

    def call(self, name, args):
        before = self.robot.steps
        record = {'status':'rejected','source_step':before,'robot_actions':0,'sketch':deepcopy(args)}
        self.attempts.append(record)
        try:
            return self._call(name, args, record)
        finally:
            (self.folder/'attempts.json').write_text(json.dumps(public(self.attempts),indent=2))
            self.emit({'event':'initial_observation_sketch',**record})

    def _call(self, name, args, record):
        before = record['source_step']
        try:
            if name != 'observe_sketch' or args['source_step'] != before or self.exhausted():
                raise ValueError('Stale observation sketch or acquisition budget reached')
            state = self.robot.state()
            if state.get('gripper_command') != -1.:
                raise ValueError('Observation sketches require the open-gripper acquisition phase')
            point, anchor = self._anchor(args['anchor'])
            bearing = unit(args['view_from_world'])
            target = args['object_id']
            components = [self.catalog['components'][key] for key in self.objects[target]['component_ids']]
            wrist = self.robot.camera(CAMERAS[1])
            clearance = ObservedClearance(self.hub.executor.ik)
            for camera in CAMERAS:
                clearance.add_frame(wrist if camera==CAMERAS[1] else self.robot.camera(camera), state)
            clearance.build()
            motion, attempts = self._prepare(point, bearing, args.get('standoff_m', .32),
                components, state, clearance, wrist)
            record.update(ik_checks=attempts, anchor_source=anchor)
            if motion is None:
                raise ValueError('No checked IK route from this side; try a different viewing direction')
        except ValueError as exc:
            record['reason'] = str(exc)
            return {key:record[key] for key in ('status','source_step','robot_actions','reason')}, []
        actual_motion = self.hub.executor.execute_prepared_motion(motion)
        actual, images = self.hub.observe_scene()
        identity = actual['observation_id']
        record.update(observation_id=identity, robot_actions=self.robot.steps-before,
            actual_source_step=self.robot.steps, compiled_motion_id=motion['artifact_id'],
            status='view_captured' if actual_motion['converged'] else 'motion_failed')
        if not actual_motion['converged']:
            self.fatal = True
            return {**record,'scope':'Failed capture retained for diagnosis only'}, images
        if any(self.hub.observations[identity][camera]['step'] != self.robot.steps for camera in CAMERAS):
            raise RuntimeError('Successful acquisition must save both native views at the actual stop')
        self.captures.append({'observation_id':identity,'object_id':target})
        refresh_component_evidence(self.hub,self.catalog,self.objects[target]['component_ids'],identity,clearance)
        for component in components:
            for source in component['sources']:
                if source['observation_id']==identity:
                    reference = {key:source[key] for key in ('observation_id','camera','bounds_xyxy')}
                    reference.update(surface_role='overall_shape', observation_sketch_context=True,
                        visible_evidence='Fresh target framing after the Agent observation sketch')
                    if reference not in self.objects[target]['evidence']:
                        self.objects[target]['evidence'].append(reference)
        views, preview = self._preview(identity,target,components,clearance)
        return {key:record[key] for key in ('status','actual_source_step','observation_id','robot_actions')} | {
            'views':views,'remaining_captures':self.max_captures-len(self.captures)}, [*images,*preview]

    def exhausted(self):
        return len(self.captures) >= self.max_captures


def run_observation_sketches(client, hub, catalog, handoff, messages, *, max_captures,
                             max_ik_candidates, max_turns, max_tool_calls):
    stage = ObservationSketches(hub,catalog,handoff,messages,max_captures,max_ik_candidates)
    observe, done = stage.schemas
    stage.schemas = [observe]
    messages.append({'role':'user','content':json.dumps({'phase':ACQUISITION_RECORD,
        'kind':'pre_manipulation_observation_sketch',
        'source_step':hub.robot.steps, 'remaining_captures':max_captures,
        'baseline_point_views':[{'view_id':view['view_id'],'group_ids':view.get('group_ids',[])}
            for view in stage.views.values()],
        'instruction':'If a necessary surface is still hidden, submit one camera sketch using a shown RGB or point-cloud pixel. '
            'Use the current source step and the world compass to specify the viewing side. For a G-labelled view, include the numeric group_id. '
            'Consider viewing toward the missing surface from its exposed side. This stage keeps the hand open and returns measured data. '
            'Finish observation when enough is visible or another view is unlikely to help.'},ensure_ascii=False)})
    _, _, timing = planning_dialogue(client,stage,messages,done,max_turns=max_turns,max_tool_calls=max_tool_calls,
        allow_actions=True,extra_observation_tools={'observe_sketch'},
        exclusive_tools={'observe_sketch','finish_observation'},optional_submission=True,exhausted=stage.exhausted)
    return stage.captures, timing, [observe, done]
