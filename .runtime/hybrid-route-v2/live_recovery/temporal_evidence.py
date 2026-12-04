"""Reuse the failed motion's real before/stop observations, never later frames."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

from sketchik.motion_record import source_state


def append_public_hand(evidence, images, files, state, out):
    """Copy one already-published same-stop card, without drawing or solving IK."""
    evidence['hand_card_status']='not_available'
    if files is None:return
    for name,item in sorted(files.entries.items()):
        if (item.get('kind')!='hand_geometry' or item.get('source_step')!=state['step']
                or not name.endswith('.png')):
            continue
        frame=files.path(name)
        if hashlib.sha256(frame.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Published same-stop hand card hash changed')
        copied=Path(out)/'same-stop-hand.png';shutil.copy2(frame,copied)
        images.append(dict(label='SAME STOP geometry comparison: blue actual hand/arm, orange recorded failed goal; world XY/XZ/YZ and 3D panels. Not RGB, not a collision certificate.',path=str(copied.resolve())))
        evidence.update(hand_card_status='existing_same_stop_public_card',
            hand_card_public_path=name,hand_card_source_step=state['step'],
            hand_card_sha256=item['sha256'])
        evidence['image_sha256'][str(copied.resolve())]=item['sha256']
        return


def collect(run, receipt, state, stopped_fixture, out):
    run, out = Path(run), Path(out)
    out.mkdir(exist_ok=False)
    failed = next(r for r in receipt['steps']
                  if r['expanded_step_index'] == receipt['failed_step_index'])
    tracking = failed.get('result', {}).get('tracking', {})
    start = tracking.get('source_step_start')
    current = source_state(state)
    evidence = dict(source_step=current['step'], before_source_step=start,
                    before_status='unknown', existing_surface_relations=[],
                    object_motion_inferred_from_robot=False,
                    scope='Observed history only. EEF displacement is not object displacement. '
                          'Moving-camera pixels/depth are not direct correspondences. '
                          'Plane offsets do not establish component identity or task success.')
    images = []
    if type(start) is int and 0 <= start < current['step']:
        matches = []
        for path in sorted((run/'observations').glob('*/observation.json')):
            data = json.loads(path.read_text())
            if data.get('source_step') != start or data.get('state', {}).get('step') != start:
                continue
            frames = [path.parent/f'{c}.png' for c in ('agentview', 'robot0_eye_in_hand')]
            if all(f.is_file() for f in frames):
                matches.append((data, frames))
        identities = {tuple(hashlib.sha256(f.read_bytes()).hexdigest() for f in frames)
                      for _, frames in matches}
        if len(identities) == 1:
            data, frames = matches[0]
            before = source_state(data['state'])
            evidence.update(before_status='exact_failed_motion_entry',
                before_observation_id=data['observation_id'], before_robot_state=before,
                measured_eef_world_delta_m=[b-a for a,b in zip(before['position'], current['position'])])
            for frame in frames:
                copied = out/('before-'+frame.name)
                shutil.copy2(frame, copied)
                images.append(dict(label=f'BEFORE failed move, {frame.stem}, step {start}', path=str(copied.resolve())))
        elif identities:
            evidence['before_status'] = 'ambiguous_multiple_observations'
        else:
            evidence['before_status'] = 'entry_observation_not_saved'
    for camera in ('agentview', 'robot0_eye_in_hand'):
        frame = Path(stopped_fixture)/'source-native'/f'{camera}.png'
        images.append(dict(label=f'STOP after failed move, {camera}, step {current["step"]}',
                           path=str(frame.resolve())))
    # Read only the same-stop observed relation event. Never expose evaluation,
    # posthoc contacts, later success or other event kinds to the selector.
    events = run/'events.jsonl'
    if events.exists():
        for line in events.read_text().splitlines():
            event = json.loads(line)
            if (event.get('event') == 'articulated_surface_alignment_measured'
                    and event.get('source_step') == current['step']):
                evidence['existing_surface_relations'].append(dict(
                    observation_id=event.get('observation_id'),
                    source_step=current['step'], evidence=deepcopy(event.get('evidence', {}))))
    evidence['image_sha256'] = {i['path']:hashlib.sha256(Path(i['path']).read_bytes()).hexdigest()
                                for i in images}
    (out/'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return evidence, images
