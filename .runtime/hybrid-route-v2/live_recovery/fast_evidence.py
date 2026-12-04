"""Standalone equivalent soft-evidence prototype; no geometry/threshold change.

Source sampling/ownership/baseline stay in Evidence. Convex route occupancy uses
the original4096-point/64-face active pruning and reuses its plane evaluations
for signed separation. Primitive membership stays the original native inside.
No collision veto, action, model call or task-specific route is introduced.
"""
from contextlib import contextmanager
from copy import deepcopy
import numpy as np
import mujoco
from t2_choice_candidates_v2 import Evidence
import t2_choice_candidates as util


def convex_inside_distances(local,equations,margin):
    """Exact native inside mask plus selected points' max plane separation.

    Keep the SAME multiplication shapes/order as _convex_mesh_inside for every
    original passes test. Face blocking can change separation's last float bit
    relative to the old all-face distance matrix; it cannot alter membership.
    """
    inside=np.ones(len(local),dtype=bool)
    maximum=np.full(len(local),-np.inf)
    for start in range(0,len(local),4096):
        active=np.arange(start,min(start+4096,len(local)))
        for face_start in range(0,len(equations),64):
            if not len(active):break
            planes=equations[face_start:face_start+64]
            value=local[active]@planes[:,:3].T+planes[:,3]
            passes=np.all(value<=margin,axis=1)
            inside[active[~passes]]=False
            block_max=value.max(axis=1)
            active_pass=active[passes]
            maximum[active_pass]=np.maximum(maximum[active_pass],block_max[passes])
            active=active_pass
    return inside,maximum[inside]


@contextmanager
def _restore_on_error(ik):
    qpos=ik.data.qpos.copy()
    try:yield
    except BaseException:
        ik.data.qpos[:]=qpos
        mujoco.mj_fwdPosition(ik.model,ik.data)
        raise


class FastEvidence(Evidence):
    """Same public Evidence API, whole-body/finger caches and unknown groups."""
    def __init__(self,ik,state,fixture,held,*,depth_sample_offset_px=None):
        self._initializing=True
        with _restore_on_error(ik):
            super().__init__(ik,state,fixture,held,depth_sample_offset_px=depth_sample_offset_px)
        self._initializing=False
        self._compare_cache={}
        self.compare_cache_hits=0
        self.compare_cache_misses=0

    def _selected_distances(self,shape,points):
        if shape['kind']!=7:
            # In particular, cylinder expanded radial/axial corners differ from
            # signed-distance<=margin. Keep every original primitive predicate.
            selected=self.g.inside(shape,points,.004)
            return selected,self.distances(shape,points[selected])
        index=shape['index'];data=self.ik.data
        local=(points-data.geom_xpos[index])@data.geom_xmat[index].reshape(3,3)
        return convex_inside_distances(local,shape['equations'],.004)

    def occupants(self,q,fingers=None):
        if self._initializing:return super().occupants(q,fingers)
        with _restore_on_error(self.ik):
            util.configuration(self.ik,self.state,q,fingers)
            values={};qkey=np.asarray(q,dtype=np.float64).tobytes()
            finger_values=self.state['finger_joint_positions']if fingers is None else fingers
            for shape in self.shapes:
                index=shape['index'];part=self.parts[index]
                key=(qkey,index,tuple(float(finger_values[i])for i in self.dependencies[index]))
                hit=key in self._occupancy_cache
                if hit:
                    self.cache_hits+=1;cached=self._occupancy_cache[key]
                else:
                    self.cache_misses+=1
                    radius=sum(shape['size'][:2])if shape['kind']==3 else shape['radius']
                    ids=np.asarray(self.tree.query_ball_point(self.ik.data.geom_xpos[index],radius+.004),int)
                    if len(ids):
                        selected,distances=self._selected_distances(shape,self.points[ids]);ids=ids[selected]
                        cached={int(i):float(d)for i,d in zip(ids,distances)}
                    else:cached={}
                    self._occupancy_cache[key]=cached
                # Preserve the base implementation's empty part-key behavior.
                if cached or hit:
                    old=values.setdefault(part,{})
                    for i,d in cached.items():old[i]=min(old.get(i,float('inf')),d)
            return values

    def compare(self,q,fingers=None):
        actual_fingers=self.state['finger_joint_positions']if fingers is None else fingers
        key=(np.asarray(q,dtype=np.float64).tobytes(),tuple(float(v)for v in actual_fingers))
        with _restore_on_error(self.ik):
            if key in self._compare_cache:
                self.compare_cache_hits+=1
                # Public postcondition is the requested actual FK/finger state,
                # including cache hits after another configuration was visited.
                util.configuration(self.ik,self.state,q,fingers)
                return deepcopy(self._compare_cache[key])
            self.compare_cache_misses+=1
            report=super().compare(q,fingers)
            self._compare_cache[key]=deepcopy(report)
            return report
