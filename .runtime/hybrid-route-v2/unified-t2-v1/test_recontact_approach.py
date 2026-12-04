from copy import deepcopy
import pytest
from push_recovery import recontact_approach_evidence


def data():
    row=dict(contact_reference=dict(point=[0.,0.,0.]),contact_world_m=[0.,.1,1.],
        waypoints=[dict(quaternion_xyzw=[0.,0.,0.,1.])])
    output=dict(converged=False,tracking=dict(final_goal_commanded=True))
    state=dict(position=[0.,.092,1.],quaternion_xyzw=[0.,0.,0.,1.])
    return row,output,state


def test_internal_approach_gap_can_be_attempted_without_claiming_numeric_or_object_success():
    row,output,state=data();original=deepcopy(output)
    evidence=recontact_approach_evidence(row,output,state,[0.,-1.,0.],.04)
    assert evidence['outward_approach_gap_m']==pytest.approx(.008)
    assert evidence['original_numeric_converged']is False
    assert evidence['contact_certified']is False
    assert evidence['original_measured_object_goal_still_required']is True
    assert output==original


@pytest.mark.parametrize('case',['stop','episode','uncommanded','sideways','past_surface','travel_exhausted','rotation'])
def test_an_unrelated_stop_or_lost_corridor_never_authorizes_continuation(case):
    row,output,state=data();remaining=.04
    if case=='stop':output['stop_evidence']={'contact':'changed'}
    if case=='episode':output['episode_ended']=True
    if case=='uncommanded':output['tracking']['final_goal_commanded']=False
    if case=='sideways':state['position'][0]=.03
    if case=='past_surface':state['position'][1]=.11
    if case=='travel_exhausted':remaining=.007
    if case=='rotation':state['quaternion_xyzw']=[.1,0.,0.,(1-.1**2)**.5]
    assert recontact_approach_evidence(row,output,state,[0.,-1.,0.],remaining)is None
