"""Execute one measured push goal through successive actual-entry IK segments."""
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path
import json
from .tools import public


def continue_push(executor, monitor, compiled, output, dispatch, folder, *, robot, timings=None):
    """No model call, gripper change or goal change between internal segments.

    Every real command/result is archived before another is compiled. Numeric
    arrival at a segment endpoint does not finish the original object goal.
    """
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    segments=[];total=0
    while True:
        raw=deepcopy(output);total+=output.get('actions',0)
        segment={'compiled':public({k:v for k,v in compiled.items()if k!='linear_push_monitor'}),
            'result':public(raw)}
        (folder/f'segment_{len(segments):03d}.json').write_text(json.dumps(segment,indent=2,allow_nan=False))
        segments.append({'compiled_motion_id':(compiled.get('compiled_motion')or{}).get('artifact_id'),
            'actions':output.get('actions',0),'state':public(output.get('state',{})),
            'converged':output.get('converged')})
        stopped=output.pop('stop_evidence',None)
        if output.get('episode_ended')or robot.done:
            report=monitor.report('episode_ended')
        else:report=stopped or monitor.check(robot.state(),checkpoint=True)
        if report is not None and 'status'not in report:
            report={**monitor.report('contact_boundary_changed'),'stop_evidence':report}
        if report is None and output.get('converged')is not True:
            report=monitor.report('motion_stalled')
        if report is None and output.get('actions',0)<=0:report=monitor.report('surface_stalled')
        goal=None if report is not None else monitor.next_goal(robot.state())
        if report is None and goal is None:report=monitor.report('travel_limit')
        if report is not None:
            output.update(actions=total,linear_push_segments=segments)
            return compiled,output,report
        try:
            search=executor.ik.limit_search(timeout_s=2.)if hasattr(executor.ik,'limit_search')else nullcontext()
            scope=timings.scope('numerical_motion_compilation')if timings is not None else nullcontext()
            with search,scope:artifact=executor.prepare_motion([goal])
        except Exception as exc:
            if type(exc).__name__ not in ('IKError','ValueError','RuntimeError'):raise
            if type(exc)is RuntimeError and not str(exc).startswith('Insufficient episode budget'):raise
            status='episode_budget'if type(exc)is RuntimeError else'ik_path_unavailable'
            report={**monitor.report(status),'compile_error_type':type(exc).__name__,
                'compile_error':str(exc),'undispatched_goal':goal}
            output.update(actions=total,linear_push_segments=segments)
            return compiled,output,report
        compiled={'parameters':goal,'compiled_motion':artifact,
            'audit':{'compiled_pose':goal,'source_step':robot.steps},
            'parameter_source':'program_same_measured_push_goal','linear_push_monitor':monitor}
        output=dispatch(compiled,stop_condition=monitor.check)
