"""Two visual same-EEF posture proposals; explicit experimental backend only.

The original full goal, events and suffix stay unchanged. Sparse observed
geometry ranks proposals; uninspected configurations remain unknown. Neither
model selection nor the preview certifies collision, holding or task success.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from coordinator import Coordinator
from local_choice import LocalChoice, write
from proposals import generate as native_generate
from sketchik.motion_record import record_digest, source_state


def shown_pair(manifest):
    """Prefer the best available member of each nullspace direction."""
    rows = {row['candidate_id']: row for row in manifest['candidates']}
    ranking = manifest['program_ranking']
    chosen = []
    directions = set()
    for cid in ranking:
        direction = rows[cid]['direction']
        if direction not in directions:
            chosen.append(cid)
            directions.add(direction)
        if len(chosen) == 2:
            break
    return chosen


def previews(executor, state, fixture, rows, folder, *, pose_scope='same EEF'):
    """Project robot-only FK over actual RGB; never render task-state hypotheses."""
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw
    from itertools import product
    from scipy.spatial import ConvexHull
    from sketchik.robot_geometry import gripper_geometry_in_eef
    from t2_choice_candidates import restore
    ik = executor.ik
    original_qpos = ik.data.qpos.copy()
    actual_state = source_state(executor.robot.state())
    assert actual_state == source_state(state)
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    images = []
    with restore(ik):
        ik.fk(state['q'])
        actual = ik.data.xpos.copy()
        predictions = []
        for row in rows:
            origin,rotation=ik.fk(row['pre_q'])
            geometry=gripper_geometry_in_eef(ik,origin,rotation,state)
            bounds=[p['bounds_in_eef_tool_m']for p in geometry['fingers']]
            bounds.extend(geometry[key]['bounds_in_eef_tool_m']for key in ('palm_and_fixed_hand','rigid_wrist_link'))
            envelopes=[np.asarray(list(product(*zip(*np.asarray(b)))) )@rotation.T+origin for b in bounds]
            predictions.append((row, ik.data.xpos.copy(),envelopes))
        parents = ik.model.body_parentid.copy()
        for camera in ('agentview', 'robot0_eye_in_hand'):
            source = Path(fixture)/'source-native'/f'{camera}.png'
            with np.load(source.with_suffix('.npz')) as frame:
                K, transform = frame['K'], frame['world_from_camera']
            with Image.open(source) as image:
                image = image.convert('RGB')
                width, height = image.size
                strip = Image.new('RGB', (width*len(rows), height+42), (20, 25, 33))

                def project(points):
                    local = (points-transform[:3,3])@transform[:3,:3]
                    pixel = local@K.T
                    xy = pixel[:,:2]/np.where(pixel[:,2:3]>1e-6,pixel[:,2:3],1.)
                    return xy, local[:,2]>1e-6

                def skeleton(draw, points, color):
                    xy, visible = project(points)
                    for index in range(1, len(points)):
                        parent = int(parents[index])
                        if parent == 0 or not (visible[index] and visible[parent]):
                            continue
                        # PIL clips off-image lines. Finite points only.
                        if not np.isfinite(xy[[index,parent]]).all():
                            raise ValueError('Nonfinite projected robot geometry')
                        if np.max(np.abs(xy[[index,parent]])) > 1e5:
                            continue
                        draw.line([tuple(xy[parent]),tuple(xy[index])],fill=color,width=3)

                for index, (row, predicted,envelopes) in enumerate(predictions):
                    cid=row['candidate_id']
                    pane = image.copy()
                    draw = ImageDraw.Draw(pane,'RGBA')
                    skeleton(draw, actual, (180,180,180))
                    skeleton(draw, predicted, (0,235,235))
                    for corners in envelopes:
                        xy,visible=project(corners)
                        if not visible.all()or not np.isfinite(xy).all()or np.max(np.abs(xy))>1e5:continue
                        if np.linalg.matrix_rank(xy-xy.mean(axis=0))<2:continue
                        hull=ConvexHull(xy)
                        polygon=[tuple(p)for p in xy[hull.vertices]]
                        draw.polygon(polygon,fill=(0,235,235,18))
                        draw.line(polygon+[polygon[0]],fill=(0,235,235,220),width=2)
                    for witness in row.get('witnesses',[]):
                        pixel=witness['pixel_id']
                        if pixel[0]==camera:
                            x,y=pixel[1:];draw.ellipse((x-3,y-3,x+3,y+3),fill=(255,60,40,240))
                    strip.paste(pane, (index*width,42))
                    header = ImageDraw.Draw(strip)
                    header.text((index*width+7,5), cid+' | predicted cyan / current gray',fill='white')
                    header.text((index*width+7,21), 'Hand/wrist envelopes; red=depth witness; '+pose_scope,fill='white')
                target = folder/f'{camera}-candidate-previews.png'
                strip.save(target)
                images.append(dict(path=str(target.resolve()),label=f'{camera}: hypothesis comparison, not new RGB. Cyan FK centerlines and known hand/wrist bounding envelopes, gray actual centerlines. Red pixels are inspected ownership-unknown depth witnesses, not certified contacts. Object pixels remain from STOP; no collision/task certificate.'))
    if not np.array_equal(original_qpos,ik.data.qpos) or source_state(executor.robot.state()) != actual_state:
        raise ValueError('Preview changed FK state or real robot state')
    return images


class FastSemanticCoordinator(Coordinator):
    def __init__(self, *, worker=None, choose=None, **options):
        self.extra_images = []
        self.native_choice = choose if choose is not None else LocalChoice(worker)
        super().__init__(worker=worker, choose=self.choose_two,
            generate_proposals=self.generate_two, audit_actual=False,
            audit_budget_s=1., include_terminal=False)

    def generate_two(self, executor, state, original_goal, fixture, held_xyz, out, **unused):
        self.extra_images = []
        began = time.perf_counter()
        manifest, rows = native_generate(executor,state,original_goal,fixture,held_xyz,out,
            max_nodes=12,numerical_budget_s=1.5,audit_budget_s=1.)
        chosen = shown_pair(manifest)
        visible = [next(row for row in rows if row['candidate_id']==cid) for cid in chosen]
        original_hash = record_digest(manifest)
        write(Path(out)/'base-manifest-before-two-selection.json',manifest)
        manifest = deepcopy(manifest)
        manifest.update(display_candidate_ids=chosen,shown_rows=visible,
            fast_semantic=dict(base_manifest_sha256=original_hash,
                candidate_rule='At most two; first native ranking member from each available direction',
                numerical_budget_s=1.5,soft_audit_budget_s=1.,
                original_target_and_full_orientation_unchanged=True,
                extra_OPEN_or_early_release_authorization=False))
        if visible:
            self.extra_images = previews(executor,state,fixture,visible,Path(out)/'previews')
        write(Path(out)/'two-candidate-manifest.json',manifest)
        write(Path(out)/'fast-preparation-timing.json',dict(wall_s=time.perf_counter()-began,
            preview_images=self.extra_images,candidates=len(chosen),physical_steps=0,
            shown_image_sha256={item['path']:hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()
                for item in self.extra_images}))
        return manifest, rows

    def choose_two(self, request, folder, candidate_ids):
        if not 1 <= len(candidate_ids) <= 2:
            raise ValueError('Exactly one or two connected proposals required')
        request = deepcopy(request)
        request['images'].extend(deepcopy(self.extra_images))
        request['prompt'] += ('\nThe final two images are program FK previews on unchanged STOP images. '
            'Cyan shows arm centerlines and known hand/wrist bounding envelopes. Red depth witnesses, if present, are not contact certification. '
            'They show robot posture, not new observed object effects or collision-free space. '
            'Choose which proposed arm reconfiguration best preserves the original ongoing interaction. '
            'Both keep the original full target and all original gripper events. '
            'Do not require proving whole-task completion or granting a new release. '
            'If both have an evident semantic problem, defer. Unknown partial geometry is unknown, not free space.')
        request['reply_contract'] = 'two_visual_same_goal_routes_v1'
        return self.native_choice(request,folder,candidate_ids)
