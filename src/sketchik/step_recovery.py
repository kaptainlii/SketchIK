"""Recover a motion within its authorization before returning to the same agent."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path

from .kinematics import IKError
from .tools import public
from .timing import timings_for


def repeats_stalled_goal(failure, compiled, current):
    """Equivalent expressions do not become a new physical recovery target."""
    if (failure.get('failure_stage')!='motion' or not failure.get('executed')
            or failure.get('actual_motion',{}).get('motion_progress',{}).get('recent_progress') is not False):
        return False
    from scipy.spatial.transform import Rotation
    import numpy as np
    goal=failure.get('original_absolute_goal')
    candidate=(compiled.get('audit') or {}).get('compiled_pose')
    if not goal or not candidate:return False
    if np.linalg.norm(np.asarray(candidate['position'])-goal['position'])>1e-4:return False
    rotation=Rotation.from_quat(candidate['quaternion_xyzw'])
    return any((rotation*Rotation.from_quat(pose['quaternion_xyzw']).inv()).magnitude()<=1e-4
               for pose in (goal,current))


def run_step(hub, grounder, stage, index, description, pictures, folder, *, subtask_index=None):
    from .task_execution import BindingUnavailable, POSE_ACTIONS
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    step=stage['plan']['steps'][index]
    trace=[];last_output=None;last_compiled=None;failure=None;t1_used=False;t2_used=False
    actual_description,actual_pictures=description,pictures

    def record(tier, decision, **evidence):
        item={'tier':tier,'decision':decision,'source_step':hub.robot.steps,**public(evidence)}
        trace.append(item)
        (folder/'recovery.json').write_text(json.dumps(trace,indent=2,allow_nan=False))
        hub.emit({'event':'step_recovery','index':index,**item})

    def classify(exc):
        return deepcopy(getattr(exc,'failure',None) or {
            'failure_stage':'binding','error':str(exc),'executed':False})

    def summary():
        result=[]
        for item in trace:
            small={key:item[key] for key in ('tier','decision','source_step','reason',
                'absolute_goal_preserved','recent_progress','phase') if key in item}
            if item.get('failure'):
                small['failure']={key:item['failure'][key] for key in
                    ('failure_stage','error','executed','physical_cause','ik_path_failure',
                     'observed_route_rejection','stationary_surface_evidence') if key in item['failure']}
                pose=(item['failure'].get('compiled_from_selection') or {}).get('compiled_pose')
                if pose:small['failure']['compiled_pose']=deepcopy(pose)
            result.append(small)
        return result

    def escalate(error):
        nonlocal last_output,last_compiled,t2_used
        t2_reason=None
        handler=getattr(grounder,'experimental_t2',None)
        pushing='linear_push'in step
        from .linear_push import recoverable_push_stop
        push_failure=(pushing and error.get('failure_stage')=='linear_push'
            and recoverable_push_stop((last_output or{}).get('linear_push',{})))
        eligible=(handler is not None and not t2_used and step['primitive']=='move'
            and last_output is not None
            and (pushing or last_output.get('converged')is False)and last_output.get('actions',0)>0
            and not last_output.get('stop_evidence') and not last_output.get('episode_ended')
            and (error.get('failure_stage')=='motion'and not pushing or push_failure)
            and error.get('executed')is True)
        if eligible:
            from .motion_record import source_state,record_digest,validate_motion
            from scipy.spatial.transform import Rotation
            import numpy as np
            t2_used=True;entry=source_state(hub.robot.state());sent_steps=0;sent_phases=0
            original_push_monitor=last_compiled.get('linear_push_monitor')
            original_goal=deepcopy(last_output.get('continuation_goal')or last_compiled['parameters'])
            before={'compiled':deepcopy({k:v for k,v in last_compiled.items()if k!='linear_push_monitor'}),
                'output':deepcopy(last_output),'failure':deepcopy(error)}
            (folder/'t2-original-attempt.json').write_text(json.dumps(public(before),indent=2,allow_nan=False))
            record('T2','review_current_or_repair',failure=error)

            def run_phase(proposal,label):
                nonlocal last_output,last_compiled,sent_steps,sent_phases
                actual=source_state(hub.robot.state());compiled=proposal['compiled']
                artifact=compiled['compiled_motion']
                validate_motion(artifact,hub.robot.state(),id(hub.executor))
                if artifact['planned']['gripper_command']!=entry['gripper_command']:
                    raise ValueError('T2 native repair cannot change the original gripper command')
                if not callable(proposal.get('complete')):raise ValueError('T2 native phase needs a completion check')
                provider_guard=proposal.get('stop_condition')
                push_phase=proposal.get('completion_kind')=='measured_push_goal'
                if push_phase and not pushing:raise ValueError('Measured push completion requires an original push')
                if provider_guard is not None and not callable(provider_guard):raise ValueError('T2 native guard invalid')
                contact_guard=grounder.continuation_guard()if hasattr(grounder,'continuation_guard')else None
                def guard(state):
                    contact=contact_guard(state)if contact_guard else None
                    extra=provider_guard(state)if provider_guard else None
                    return {'contact':contact,'native':extra}if contact is not None and extra is not None else contact if contact is not None else extra
                last_compiled=compiled
                result=dispatch(compiled,stop_condition=guard)
                last_output=result;sent_phases+=1;sent_steps+=hub.robot.steps-actual['step']
                check_actual();state=source_state(hub.robot.state())
                native_stop=(result.get('stop_evidence')or{}).get('status')
                measured_push_stop=push_phase and native_stop=='target_reached'
                complete=((result.get('converged')is True and not result.get('stop_evidence')or measured_push_stop)
                    and not result.get('episode_ended')and not hub.robot.done
                    and result.get('actions')==state['step']-actual['step']
                    and source_state(result.get('state',{}))==state
                    and proposal['complete'](deepcopy(result),deepcopy(artifact),deepcopy(hub.robot.state()))is True)
                if source_state(hub.robot.state())!=state:raise RuntimeError('T2 completion changed the robot state')
                record('T2','native_phase_completed'if complete else'native_phase_failed',phase=label,result=result)
                return {'compiled':compiled,'output':result,'complete':complete}

            try:
                decision=handler(hub=hub,grounder=grounder,stage=stage,index=index,
                    description=actual_description,compiled=deepcopy(before['compiled']),output=deepcopy(last_output),
                    failure=deepcopy(error),recovery=summary(),folder=folder/'t2',run_phase=run_phase,
                    **({'push_monitor':original_push_monitor}if pushing else{}))
            except Exception as exc:
                decision={'decision':'return_A','reason':f'{type(exc).__name__}: {exc}'}
            if hub.robot.steps-entry['step']!=sent_steps:
                raise RuntimeError('T2 recovery advanced the robot outside standard native dispatch')
            kind=decision.get('decision')if isinstance(decision,dict)else None
            if isinstance(decision,dict):t2_reason=decision.get('reason')
            if kind=='accept_current' and sent_phases==0 and source_state(hub.robot.state())==entry:
                record('T2','effect_acceptance_pending_consumption',reason=decision.get('reason'))
                return {'compiled':last_compiled,'output':last_output,'recovery':summary(),'failure':error}
            if kind=='push_goal_reached'and pushing:
                monitor=original_push_monitor
                relation=monitor.measured_goal(hub.robot.state())if monitor is not None else None
                if relation is not None and not hub.robot.done:
                    last_output['linear_push']={**monitor.report('target_reached'),
                        'target_id':step['target_id'],'actual_goal_relation':relation,
                        'recovered_with_same_object_goal':True}
                    last_output.pop('stop_evidence',None)
                    record('T2','original_push_effect_reached',evidence=relation)
                    return {'compiled':last_compiled,'output':last_output,'recovery':summary()}
            if kind=='repaired' and sent_phases and last_output.get('converged')is True:
                target=last_compiled['parameters']
                same_goal=(np.linalg.norm(np.asarray(target['position'])-original_goal['position'])<=1e-10
                    and (Rotation.from_quat(target['quaternion_xyzw'])*Rotation.from_quat(original_goal['quaternion_xyzw']).inv()).magnitude()<=1e-10)
                if same_goal and not last_output.get('stop_evidence')and not hub.robot.done:
                    record('T2','original_goal_restored',absolute_goal_preserved=True)
                    return complete_motion(check_actual())
            if sent_phases:
                if pushing:
                    # Native recontact/continuation phases must not erase the
                    # original object-effect failure from the final receipt.
                    # Their own numeric convergence remains recorded as such.
                    last_output['linear_push']={**original_push_monitor.report('recovery_incomplete'),
                        'source_step':hub.robot.steps,'target_id':step['target_id'],
                        'original_attempt':deepcopy(before['output'].get('linear_push')),
                        'task_success_certified':False}
                error={'failure_stage':'linear_push'if pushing else'motion','executed':True,'physical_cause':'not_determined',
                    'error':('T2 did not reach the original measured push goal'if pushing else
                        'T2 native repair did not restore the original goal'),'actual_motion':last_output,
                    'original_absolute_goal':original_goal}
        record('T3'if handler is not None else'T2','return_to_A',failure=error,
            **({'reason':'T2 assessment (not a contact or task certificate): '+str(t2_reason)}if t2_reason else{}))
        if last_output is not None:
            return {'compiled':last_compiled,'output':last_output,'recovery':summary(),'failure':error}
        exc=BindingUnavailable(json.dumps(error,allow_nan=False));exc.failure=error;exc.recovery=summary()
        raise exc

    def check_actual():
        nonlocal actual_description,actual_pictures
        if actual_description['source_step']!=hub.robot.steps:
            actual_description,actual_pictures=hub.observe()
        if hasattr(grounder,'check_actual_contact') and step['primitive'] in POSE_ACTIONS:
            return grounder.check_actual_contact(stage,index,actual_description,
                folder/('contact_'+str(hub.robot.steps)))

    def dispatch(compiled, *, stop_condition=None):
        params=compiled['parameters']
        if hasattr(grounder, 'record_dispatch'):
            grounder.record_dispatch(stage, index, compiled)
        hub.emit({'event':'bound_step_execution_started','index':index,
            'subtask':subtask_index,'primitive':step['primitive'],'parameters':params,
            'parameter_source':compiled.get('parameter_source','agent_a'),
            'binding_source_step':stage.get('source_step')})
        route=compiled.get('checked_route') or getattr(hub,'_bound_checked_route',None)
        hub._bound_checked_route=None
        source=hub.robot.steps
        search=(hub.executor.ik.recovery_search(timeout_s=5.)
            if compiled.get('ik_recovery_search') else nullcontext())
        try:
            with search, timings_for(hub).scope('controller_IK_and_physics'):
                if compiled.get('compiled_motion') is not None:
                    prepared = compiled['compiled_motion']
                    repair = (compiled.get('audit') or {}).get('local_transit_detour')
                    options = {'stop_condition': stop_condition} if stop_condition is not None else {}
                    release = (repair or {}).get('release_check')
                    if release and release.get('reference') is not None and step['primitive'] == 'move':
                        from .primitives import short_landing_drop
                        if short_landing_drop(prepared) is not None:
                            options['settle_short_landing'] = True
                            if stop_condition is None and hasattr(grounder, 'continuation_guard'):
                                guard = grounder.continuation_guard()
                                if guard is not None:
                                    options['stop_condition'] = guard
                    output = public(hub.executor.execute_prepared_motion(prepared, **options))
                    if repair is not None:
                        output['local_transit_detour'] = public(repair)
                    if output.get('converged') is False and compiled.get('observed_trajectory_overlap'):
                        output['observed_trajectory_overlap'] = public(compiled['observed_trajectory_overlap'])
                    return output
                if step['primitive'] in POSE_ACTIONS and route:
                    options={'settle_steps':params['settle_steps']} if 'settle_steps' in params else {}
                    return public(hub.executor.move_waypoints(route['waypoints'],**options))
                return public(getattr(hub.executor,step['primitive'])(**params))
        except IKError as exc:
            if hub.robot.steps!=source:
                raise RuntimeError('IK exception after physical state advanced; no automatic replay') from exc
            blocked=BindingUnavailable(str(exc))
            blocked.failure={'failure_stage':'ik_path','error':str(exc),'executed':False,
                             'compiled_from_selection':compiled.get('audit')}
            if getattr(exc, 'path_failure', None):
                blocked.failure['ik_path_failure'] = exc.path_failure
            raise blocked from exc

    def complete_motion(clearance):
        audit = last_compiled.get('audit') or {}
        detour = audit.get('local_transit_detour') or {}
        release = detour.get('release_check')
        if release is not None:
            if release.get('verify_opening'):
                from .contained_release import verify_opening
                region = verify_opening(grounder, stage, index, last_compiled, last_output, clearance)
                if region is None:
                    return escalate({'failure_stage': 'placement_release', 'executed': True,
                        'error': 'The original opening or release column could not be verified at the actual pose',
                        'original_absolute_goal': detour['original_goal'], 'actual_motion': last_output})
                last_output['placement_region'] = region
                record('placement', 'original_open_verified_inside_opening', evidence=region)
                return {'compiled': last_compiled, 'output': last_output, 'recovery': summary()}
            from .placement_repair import verify_release
            partial_coverage = ('insufficient_support_samples', 'incomplete_support_coverage')
            views = stage['cloud_views'][index] if release.get('pair_support') or release.get('measured_support') else ()
            frames = getattr(hub, 'observations', {}).get(actual_description['observation_id'])
            diagnostic = {}
            evidence = (verify_release(hub, clearance, release, views=views,
                observation_frames=frames.values() if frames is not None else None, diagnostic=diagnostic)
                        if last_output.get('converged') is True else None)
            support_review = audit.get('placement_stop_review') or {}
            proof = support_review.get('support_anchor_provenance')
            if (evidence is None and not release.get('pair_support') and proof
                    and diagnostic.get('status') in partial_coverage
                    and all(support_review.get(key) == release.get(key)
                            for key in ('reference', 'target_id', 'anchor', 'max_release_gap_m'))):
                current_support = diagnostic
                diagnostic = {}
                evidence = verify_release(hub, clearance, {**release, 'support_anchor_provenance': proof},
                    views=stage['cloud_views'][index],
                    observation_frames=frames.values() if frames is not None else None, diagnostic=diagnostic)
                diagnostic['current_support_before_history'] = current_support
                if evidence is not None:
                    evidence['support_history'] = diagnostic['support_history']
            if (evidence is None and last_output.get('converged') is True and release.get('temporal_carry_check')
                    and diagnostic.get('status') not in ('held_reference_unavailable',
                        'current_geometry_unavailable', 'current_dual_depth_unavailable')
                    and hasattr(grounder, 'review_carry_samples')):
                reviewed, review = grounder.review_carry_samples(clearance)
                if reviewed is not None:
                    diagnostic['initial_support_check'] = diagnostic.copy()
                    evidence = verify_release(hub, reviewed, release, views=views, diagnostic=diagnostic)
                diagnostic['carry_sample_review'] = review
            if evidence is None:
                last_output['placement_release_diagnostic'] = diagnostic
                executed_id = last_output.get('compiled_motion_id')
                original_route = (detour.get('status') == 'no_overlap_at_samples'
                                  and executed_id == detour.get('original_artifact_id'))
                same_goal_detour = (detour.get('status') == 'repaired'
                                    and executed_id == detour.get('chosen_artifact_id')
                                    and detour.get('original_goal') is not None
                                    and detour['original_goal'] == detour.get('chosen_goal')
                                    and detour.get('endpoint_adjusted') is False)
                unchanged_landing = (executed_id is not None and (original_route or same_goal_detour)
                    and not detour.get('endpoint_adjusted')
                    and not release.get('pair_support') and not release.get('support_at_displaced_landing'))
                if (unchanged_landing and diagnostic.get('status') in partial_coverage
                        and not (diagnostic.get('support_history') or {}).get('contradicted')):
                    record('placement', 'nominal_release_support_not_reobserved', evidence=diagnostic)
                else:
                    record('placement', 'release_not_supported', evidence=diagnostic)
                    return escalate({'failure_stage': 'placement_release', 'executed': True,
                        'error': 'Current holding or support evidence did not verify the authorized release',
                        'original_absolute_goal': detour['original_goal'], 'actual_motion': last_output})
            else:
                last_output['placement_release_evidence'] = evidence
                record('placement', 'release_supported', evidence=evidence)
        return {'compiled':last_compiled,'output':last_output,'recovery':summary()}

    # The provider is installed on the trusted grounder, never read from the sketch.
    provider = getattr(grounder, 'experimental_step_provider', None)
    if provider is not None:
        from .motion_record import source_state, validate_motion

        entry = public(hub.robot.state())
        try:
            proposal = provider.prepare(stage, index, description, folder)
            if public(hub.robot.state()) != entry:
                raise ValueError('Robot state changed while preparing experimental step')
            if proposal is not None:
                if step['primitive'] != 'move' or 'linear_push' in step:
                    raise ValueError('Experimental prepared step requires an ordinary move')
                compiled = proposal['compiled']
                artifact = compiled['compiled_motion']
                validate_motion(artifact, entry, id(hub.executor))
                if not callable(proposal['complete']):
                    raise ValueError('Missing experimental completion check')
                provider_guard = proposal['stop_condition']
                if provider_guard is not None and not callable(provider_guard):
                    raise ValueError('Invalid experimental stop condition')
                last_compiled = compiled
                check_actual()
                contact_guard = grounder.continuation_guard() if hasattr(grounder, 'continuation_guard') else None

                def stop_condition(state):
                    contact = contact_guard(state) if contact_guard is not None else None
                    provider_stop = provider_guard(state) if provider_guard is not None else None
                    if contact is not None and provider_stop is not None:
                        return {'contact': contact, 'experimental': provider_stop}
                    return contact if contact is not None else provider_stop

                validate_motion(artifact, hub.robot.state(), id(hub.executor))
                last_output = dispatch(compiled, stop_condition=stop_condition)
                clearance = check_actual()
                state = public(hub.robot.state())
                advanced = state['step'] - entry['step']
                if (last_output.get('converged') is not True or last_output.get('stop_evidence') is not None
                        or hub.robot.done or last_output.get('episode_ended')
                        or last_output.get('actions') != advanced or advanced < len(artifact['trajectory'])
                        or source_state(last_output['state']) != source_state(state)
                        or proposal['complete'](deepcopy(last_output), deepcopy(artifact), deepcopy(state)) is not True):
                    raise ValueError('Experimental step did not complete at its measured boundary')
                if public(hub.robot.state()) != state:
                    raise ValueError('Robot state changed during experimental completion check')
                return complete_motion(clearance)
        except Exception as exc:
            actual = public(hub.robot.state())
            advanced = actual['step'] - entry['step']
            error = deepcopy(getattr(exc, 'failure', None) or {
                'failure_stage': 'experimental_step', 'error': str(exc)})
            error.update(executed=advanced > 0, actual_stop=actual, physical_steps_advanced=advanced)
            # An interruption in the executor may occur before it returns a result.
            # Record the measured boundary; never infer a successful motion or retry.
            if last_output is None and advanced and last_compiled is not None:
                last_output = {'event': 'experimental_step_interrupted', 'converged': False,
                               'actions': advanced, 'state': actual, 'error': str(exc)}
            if last_output is not None:
                error['actual_motion'] = last_output
            return escalate(error)

    try:
        compiled=grounder.compile_step(stage,index,description,folder)
    except BindingUnavailable as exc:
        failure=classify(exc)
        if failure.get('failure_stage') in ('carried_contact', 'stalled_goal', 'local_transit', 'linear_push',
                                            'native_point_revalidation'):
            return escalate(failure)
        if (step['primitive'] not in POSE_ACTIONS
                or failure.get('failure_stage') not in ('ik_endpoint','ik_path')):
            raise
        if hasattr(grounder,'recover_compile'):
            t1_used=True
            record('T1','retry_same_pose_IK',failure=failure,absolute_goal_preserved=True)
            try:
                compiled=grounder.recover_compile(exc,folder/'t1_ik')
                failure=None
                record('T1','same_pose_IK_passed',absolute_goal_preserved=True)
            except BindingUnavailable as retry:
                failure=classify(retry)
                record('T1','same_pose_IK_rejected',failure=failure)
        else:record('T1','unavailable',reason='No alternative-seed compilation backend')
    if failure is None:
        if compiled.get('needs_observation'):
            return {'compiled':compiled,'output':None,'recovery':summary()}
        last_compiled=compiled
        push = None
        seating = None
        steps = stage['plan']['steps']
        if index + 1 < len(steps) and 'seat_tolerance_m' in steps[index + 1].get('linear_push', {}):
            try:
                seating = grounder.monitor_linear_push(steps[index + 1], stage['selections'][index + 1])
            except ValueError as exc:
                record('linear_push_seat', 'baseline_unavailable', reason=str(exc))
        if 'linear_push' in step:
            push = compiled.get('linear_push_monitor')
            reached = compiled.get('linear_push_at_entry')
            if push is None and compiled.get('compiled_motion') is not None:
                try:
                    push = grounder.monitor_linear_push(step, stage['selections'][index])
                except ValueError as exc:
                    return escalate({'failure_stage': 'linear_push', 'executed': False, 'error': str(exc)})
                reached = push.at_entry()
            if push is not None:
                last_compiled['linear_push_monitor']=push
            if reached is not None:
                last_output = {'event': 'linear_push_finished', 'actions': 0, 'state': hub.robot.state(),
                    'linear_push': {'target_id': step['target_id'], **reached}}
                hub.emit({**last_output, 'source_step': hub.robot.steps})
                return {'compiled': compiled, 'output': last_output, 'recovery': summary()}
            if compiled.get('compiled_motion') is None:
                return escalate({'failure_stage': 'linear_push', 'executed': False,
                    'error': 'linear_push requires a sealed IK motion'})
        try:last_output=dispatch(compiled, stop_condition=push.check if push is not None else None)
        except BindingUnavailable as exc:failure=classify(exc)
        if last_output is not None:
            if push is not None:
                from .push_execution import continue_push
                last_compiled,last_output,push_result=continue_push(hub.executor,push,last_compiled,
                    last_output,dispatch,folder/'push_segments',robot=hub.robot,timings=timings_for(hub))
                last_output['linear_push'] = {'target_id': step['target_id'], **push_result}
                hub.emit({'event': 'linear_push_finished', 'source_step': hub.robot.steps,
                    'linear_push': last_output['linear_push']})
            if last_output.get('episode_ended') or hub.robot.done:
                return {'compiled':compiled,'output':last_output,'recovery':summary()}
            try:clearance=check_actual()
            except BindingUnavailable as exc:return escalate(classify(exc))
            if last_output.get('placement_settling') and last_output.get('stop_evidence'):
                return escalate({**last_output['stop_evidence'], 'executed': True, 'actual_motion': last_output})
            if push is not None:
                if push_result['status'] == 'target_reached':
                    return {'compiled': compiled, 'output': last_output, 'recovery': summary()}
                return escalate({'failure_stage': 'linear_push', 'executed': last_output['actions'] > 0,
                    'error': 'Monitored push stopped: ' + push_result['status'],
                    'actual_motion': last_output})
            if seating is not None and last_output.get('converged') is False and last_output['actions'] > 0:
                evidence = seating.seating_evidence(hub.robot.state(), compiled['parameters'])
                if evidence is not None:
                    last_output['linear_push_seating'] = {'target_id': step['target_id'], **evidence}
                    record('linear_push_seat', 'continue_from_measured_contact', evidence=evidence)
                    return {'compiled': compiled, 'output': last_output, 'recovery': summary()}
            if last_output.get('converged') is not False:
                return complete_motion(clearance)
            failure={'failure_stage':'motion','error':'Motion did not converge',
                'physical_cause':'not_determined','executed':True,
                'original_absolute_goal':(compiled.get('audit') or {}).get('compiled_pose') or
                    last_output.get('continuation_goal'),
                'parameters':compiled['parameters'],'actual_motion':last_output}
            progressing=last_output.get('motion_progress',{}).get('recent_progress') is True
            repair_status = (last_output.get('local_transit_detour') or {}).get('status')
            # The inferred placement may have kept the original IK motion at entry.
            # A measured stall is a new starting pose for the same bounded search.
            stalled_nominal_placement = (repair_status == 'nominal_after_no_repair'
                and last_output.get('motion_progress', {}).get('recent_progress') is False
                and bool(((compiled.get('audit') or {}).get('placement_stop_review') or {}).get('reference')))
            if repair_status in ('repaired', 'no_overlap_at_samples', 'separating_proxy_overlap') or stalled_nominal_placement:
                if not t1_used and hasattr(grounder, 'recover_stopped_move'):
                    record('T1', 'recompile_checked_move_from_stop', failure=failure)
                    try:
                        recovery = grounder.recover_stopped_move(stage, index, actual_description,
                            folder/'t1_actual_stop', compiled, progressing)
                        if recovery.get('needs_observation'):
                            raise BindingUnavailable(recovery['reason'])
                        guard = grounder.continuation_guard() if hasattr(grounder, 'continuation_guard') else None
                        retried = dispatch(recovery, stop_condition=guard)
                    except BindingUnavailable as exc:
                        record('T1', 'new_route_unavailable', failure=classify(exc))
                    else:
                        from .motion_record import merge_tracking
                        initial = last_output
                        last_compiled = recovery
                        last_output = {**retried,
                            'tracking': merge_tracking(initial.get('tracking'), retried.get('tracking')),
                            'actions': initial['actions'] + retried['actions'],
                            'execution_wall_s': initial.get('execution_wall_s', 0.) + retried.get('execution_wall_s', 0.),
                            'motion_attempts': [initial, deepcopy(retried)]}
                        if retried.get('episode_ended') or hub.robot.done:
                            return {'compiled':last_compiled,'output':last_output,'recovery':summary()}
                        try:clearance = check_actual()
                        except BindingUnavailable as exc:return escalate(classify(exc))
                        if retried.get('converged') is True and retried.get('stop_evidence') is None:
                            record('T1', 'new_route_finished',
                                   absolute_goal_preserved=recovery['parameters'] == compiled['parameters'])
                            return complete_motion(clearance)
                        failure = {**failure, 'actual_motion': last_output}
                        record('T1', 'new_route_incomplete', failure=failure)
                else:
                    record('T1', 'skip_continuation',
                           reason='A checked transit needs a remaining allowance and a fresh prepared route')
            elif (step['primitive'] in POSE_ACTIONS and not t1_used and progressing
                    and hasattr(hub.executor,'continue_motion')):
                t1_used=True
                record('T1','continue_same_absolute_goal',failure=failure)
                options = {'max_steps': 40}
                guard = grounder.continuation_guard() if hasattr(grounder, 'continuation_guard') else None
                if guard is not None:
                    options['stop_condition'] = guard
                continued=public(hub.executor.continue_motion(last_output,**options))
                from .motion_record import merge_tracking
                continued={**continued,
                    'tracking':merge_tracking(last_output.get('tracking'),continued.get('tracking')),
                    **({'compiled_motion_id':last_output['compiled_motion_id']} if last_output.get('compiled_motion_id') else {}),
                    'actions':last_output.get('actions',0)+continued.get('actions',0),
                    'execution_wall_s':last_output.get('execution_wall_s',0)+continued.get('execution_wall_s',0),
                    'motion_attempts':[last_output,deepcopy(continued)]}
                last_output=continued
                if continued.get('episode_ended') or hub.robot.done:
                    return {'compiled':compiled,'output':continued,'recovery':summary()}
                try:clearance=check_actual()
                except BindingUnavailable as exc:return escalate(classify(exc))
                if continued.get('continuation_interruption'):
                    return escalate({**continued['continuation_interruption'],
                        'executed': True, 'actual_motion': continued})
                if continued.get('converged'):
                    record('T1','continuation_finished',result=continued)
                    return complete_motion(clearance)
                failure={**failure,'actual_motion':continued}
                record('T1','continuation_incomplete',failure=failure)
            else:
                record('T1','skip_continuation',recent_progress=progressing,
                    reason='No remaining T1 allowance or no measured recent progress; do not repeat a stalled command')
            placement = (last_compiled.get('audit') or {}).get('placement_stop_review')
            if placement is not None:
                from .placement_repair import stopped_at_verified_landing, verify_release
                diagnostic = {}
                support = verify_release(hub, clearance, placement, views=stage['cloud_views'][index],
                                         diagnostic=diagnostic)
                if hasattr(grounder, 'stopped_placement_overlap'):
                    overlap = grounder.stopped_placement_overlap(stage, index, clearance, placement)
                    if overlap is not None:
                        diagnostic['measured_destination_overlap'] = overlap
                last_output['placement_release_diagnostic'] = diagnostic
                record('placement', 'review_at_motion_stop', evidence=diagnostic)
                if support is not None:
                    landing = stopped_at_verified_landing(stage, index, last_output, last_compiled['audit'],
                                                          clearance, diagnostic)
                    if landing is not None:
                        last_output['verified_landing_at_stop'] = landing
                        record('placement', 'continue_to_authored_open', evidence=landing)
                        return {'compiled': last_compiled, 'output': last_output, 'recovery': summary()}
    return escalate(failure)
