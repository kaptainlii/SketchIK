import numpy as np
from scipy.spatial.transform import Rotation
from push_recovery import panel_contact_points,panel_postures


def data():
    relation=dict(outward_normal_world=[-1.,0.,0.],initial_outer_patch_world_m=[.1,0.,1.],
        signed_offset_m=.04,initial_signed_offset_m=.08)
    reference=dict(basis=np.array([[0.,0.,-1.],[1.,0.,0.],[0.,1.,0.]]),
        outer_xy=np.array([[0.,1.],[.01,1.],[0.,1.01]]))
    # Panel has moved from X=.1 to X=.14. Other depths and out-of-footprint
    # points cannot become contact points solely because they are nearby.
    points=np.array([[.14,0.,1.],[.14,.01,1.],[.14,0.,1.01],[.1,0.,1.],[.14,.3,1.]])
    return relation,reference,points


def test_recontact_requires_current_depth_and_same_measured_footprint():
    relation,reference,points=data()
    assert np.array_equal(panel_contact_points(relation,reference,points),points[:3])
    assert len(panel_contact_points(relation,reference,points[3:]))==0
    relation.pop('initial_signed_offset_m')
    assert len(panel_contact_points(relation,reference,points))==0


def test_normal_aligned_posture_keeps_actual_finger_surface_on_observed_panel():
    relation,reference,points=data()
    state=dict(position=[.2,0.,1.],quaternion_xyzw=[0.,0.,0.,1.])
    samples=[dict(point=[.01,0.,.06]),dict(point=[.01,0.,.10])]
    rows=panel_postures(state,relation,reference,points,samples)
    assert rows
    for row in rows:
        final=row['waypoints'][-1];r=Rotation.from_quat(final['quaternion_xyzw'])
        assert np.allclose(r.apply([0.,0.,1.]),[1.,0.,0.])
        actual_surface=np.asarray(final['position'])+r.apply(row['contact_reference']['point'])
        assert np.allclose(actual_surface,row['contact_world_m'])
        assert len(row['waypoints'])==3
        assert row['original_panel_footprint_preserved']
        assert row['current_depth_supported']


def test_a_historical_patch_without_current_points_cannot_generate_a_push():
    relation,reference,_=data()
    assert panel_postures({},relation,reference,np.empty((0,3)),[dict(point=[0.,0.,.1])])==[]


def test_same_panel_may_advance_during_recontact_but_not_jump_or_change_identity():
    from copy import deepcopy
    from push_recovery import recontact_relation_supported
    before,_,_=data();before['initial_reference_patch_world_m']=[.2,0.,1.]
    after=deepcopy(before);after['signed_offset_m']-=.022
    assert recontact_relation_supported(before,after,.03,.08)
    assert not recontact_relation_supported(before,after,.005,.08)
    assert not recontact_relation_supported(before,after,.03,.01)
    after['initial_reference_patch_world_m']=[.3,0.,1.]
    assert not recontact_relation_supported(before,after,.03,.08)
    assert not recontact_relation_supported(before,None,.03,.08)
