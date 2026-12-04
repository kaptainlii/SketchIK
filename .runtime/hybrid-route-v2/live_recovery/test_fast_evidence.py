"""Robot-only/FK geometry equivalence; no scene simulator or model request."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import pytest
from scipy.spatial import ConvexHull
from cpu_math import blas_scope
from fast_evidence import FastEvidence,convex_inside_distances
from t2_choice_candidates_v2 import Evidence
import t2_choice_candidates as util
from sketchik.primitives import MotionExecutor
from sketchik.observed_clearance import _convex_mesh_inside

BASE=Path(__file__).resolve().parent.parent
FIXTURE=BASE/'nullspace-task3-v1/inputs/512'

def assert_equivalent(a,b,atol=1e-14):
 if isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:assert_equivalent(a[k],b[k],atol)
 elif isinstance(a,list):
  assert len(a)==len(b)
  for x,y in zip(a,b):assert_equivalent(x,y,atol)
 elif isinstance(a,float):assert abs(a-b)<=atol
 else:assert a==b

def test_convex_exact_masks_on_blocks_and_nextafter_boundary():
 rng=np.random.default_rng(20261130);vertices=rng.normal(size=(130,3));vertices/=np.linalg.norm(vertices,axis=1)[:,None];hull=ConvexHull(vertices);planes=hull.equations;margin=.004
 centers=vertices[hull.simplices].mean(axis=1);normal=planes[:,:3];boundary=centers+margin*normal
 near=np.concatenate([boundary,np.nextafter(boundary,np.inf),np.nextafter(boundary,-np.inf),boundary+normal*1e-13,boundary-normal*1e-13]);points=np.vstack([rng.uniform(-1.2,1.2,(8200,3)),near]);before=points.copy()
 with blas_scope():
  selected,d=convex_inside_distances(points,planes,margin);native=_convex_mesh_inside(points,planes,margin)
  assert np.array_equal(selected,native)
  expected=np.concatenate([(points[selected][i:i+1024]@planes[:,:3].T+planes[:,3]).max(axis=1)for i in range(0,selected.sum(),1024)])
  np.testing.assert_allclose(d,expected,rtol=0,atol=1e-14)
 assert np.array_equal(points,before)

@pytest.fixture(scope='module')
def pair():
 if not FIXTURE.exists():pytest.skip('Archived public robot FK unavailable')
 with blas_scope():
  a=MotionExecutor(util.FrozenRobot(FIXTURE));b=MotionExecutor(util.FrozenRobot(FIXTURE));state=a.robot.state();held=np.empty((0,3));base=Evidence(a.ik,state,FIXTURE,held);fast=FastEvidence(b.ik,state,FIXTURE,held)
  assert np.array_equal(base.points,fast.points)and np.array_equal(base.groups,fast.groups)and base.ids==fast.ids
  assert_equivalent(base.baseline,fast.baseline,atol=0)
  yield base,fast,state

def test_primitives_keep_native_membership_including_cylinder_corners(pair):
 base,fast,state=pair;util.configuration(fast.ik,state);rng=np.random.default_rng(17)
 # Test all native primitive families even if this robot uses only a subset.
 for kind,size in [(2,[.03,0,0]),(3,[.03,.04,0]),(4,[.03,.04,.05]),(5,[.03,.04,0]),(6,[.03,.04,.05])]:
  index=fast.shapes[0]['index'];shape={'index':index,'kind':kind,'size':np.array(size)};local=rng.uniform(-.07,.07,(500,3));local=np.vstack([local,[.034,0,.044],[.03399,0,.04399],[.034,0,0],[0,0,.044]])
  world=local@fast.ik.data.geom_xmat[index].reshape(3,3).T+fast.ik.data.geom_xpos[index];selected,d=fast._selected_distances(shape,world);old=fast.g.inside(shape,world,.004)
  assert np.array_equal(selected,old);np.testing.assert_array_equal(d,fast.distances(shape,world[old]))
  if kind==5:
   # Original expanded radial/axial test admits a corner beyond SDF margin.
   assert old[-3]and fast.distances(shape,world[-3:-2])[0]>.004

def test_independent_fingers_compare_cache_and_requested_FK_postcondition(pair):
 base,fast,state=pair;ik=fast.ik;q=np.array(state['q']);m=ik.model;openings=[m.jnt_range[m.joint(n).id][1 if i==0 else 0]for i,n in enumerate(state['finger_joint_names'])];closed=state['finger_joint_positions'];samples=[closed,[openings[0],closed[1]],[closed[0],openings[1]],openings];other=q.copy();other[0]+=.001
 assert any(dep==(0,)for dep in fast.dependencies.values())and any(dep==(1,)for dep in fast.dependencies.values())and any(dep==()for dep in fast.dependencies.values())
 with blas_scope():
  for f in samples:
   assert_equivalent(base.compare(q,f),fast.compare(q,f))
  assert_equivalent(base.compare(other),fast.compare(other))
  original=fast.compare(q,closed);poisoned=fast.compare(q,closed);poisoned['soft_vector']['sum_new_points_all_moving_parts']=-123;poisoned['parts'].clear();fast.compare(other,openings)
  again=fast.compare(q,closed);assert_equivalent(original,again,atol=0)
  assert np.array_equal(ik.data.qpos[ik.q_index],q)
  for name,v in zip(state['finger_joint_names'],closed):assert ik.data.qpos[m.joint(name).qposadr[0]]==v
  assert fast.compare_cache_hits>=3

def test_exception_restores_entire_qpos_and_FK_on_cached_hit(pair,monkeypatch):
 base,fast,state=pair;fast.compare(state['q']);before=fast.ik.data.qpos.copy();fk=fast.ik._site_pose()
 def broken(*args,**kwargs):
  fast.ik.data.qpos[:]+=.01;fast.ik.fk(fast.ik.data.qpos[fast.ik.q_index]);raise RuntimeError('injected FK failure')
 monkeypatch.setattr(util,'configuration',broken)
 with pytest.raises(RuntimeError,match='injected'):fast.compare(state['q'])
 assert np.array_equal(before,fast.ik.data.qpos)and all(np.array_equal(a,b)for a,b in zip(fk,fast.ik._site_pose()))
