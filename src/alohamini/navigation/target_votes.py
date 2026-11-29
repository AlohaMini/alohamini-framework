"""Attribute measured obstacle cells to a visually confirmed target."""
import math
import cv2
import numpy as np
from .local_grid import aligned_points, ground_ray_distance, vote_mask
from .state import Pose


class TargetVoteHistory:
    """Read-only provenance for occupied cells in one odometry epoch."""
    def __init__(self):
        self.previous=set()
        self.owned={}
        self.unattributed_pending=set()

    def reconcile(self, occupied, target_counts, mixed, minimum, anchor, stamp_ns):
        self.owned={key:proof for key,proof in self.owned.items()
                    if key in occupied and key not in mixed and 0<=stamp_ns-proof[2]<500_000_000}
        if anchor is not None:
            for key,count in target_counts.items():
                if (count>=minimum and key in occupied and key not in mixed
                        and (key not in self.previous or key in self.owned)):
                    self.owned[key]=(anchor.x,anchor.y,stamp_ns)
        self.previous=occupied

    def update(self, grid, mapper, image, depth, camera, delta, fit, pose, detector, stamp_ns, max_range, footprint=None):
        ox,oy=(round(o/grid.resolution) for o in grid.origin)
        occupied={(i+ox,j+oy) for i,j in grid.occupied}
        hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        mask=cv2.inRange(hsv,(detector.hue[0],detector.saturation,detector.value),
                        (detector.hue[1],255,255))
        mask[camera.arrival_excluded]=0
        count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
        anchor=None
        label=0
        if count>1:
            label=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
            x,y,w,h,area=stats[label]
            if area>=detector.min_area and x>0 and y>0 and x+w<image.shape[1] and y+h<image.shape[0]:
                bottom=int(y+h-1)
                _,xs=np.nonzero(labels[max(0,bottom-2):bottom+1]==label)
                ray=ground_ray_distance(float(np.median(xs)),bottom,camera.K,camera.T,delta)
                if ray and ray[0][0]>0 and ray[1]<=.8:
                    anchor=pose.transform(Pose(*ray[0],0.))
        if anchor is None and not self.owned:
            self.previous=occupied
            self.unattributed_pending.intersection_update(mapper.pending)
            self.unattributed_pending.update(k for k,(_,last) in mapper.pending.items()
                                             if last==mapper.stamp)
            return []
        # Use the accepted fit and the very same rectified RGB and depth samples
        # as the occupancy update. A single non-target hit in a cell vetoes it.
        v,u=np.mgrid[:depth.shape[0]:mapper.stride,:depth.shape[1]:mapper.stride]
        valid=np.isfinite(depth[v,u]) & (depth[v,u]>0) & ~camera.excluded[v,u]
        u,v=u[valid],v[valid]
        rel=(np.column_stack((u,v,np.ones_like(u)))@np.linalg.inv(camera.K).T*depth[v,u,None])@camera.T[:3,:3].T
        translation=camera.T[:3,3].copy()
        translation[2]+=delta
        base=aligned_points(rel,translation,fit)
        selected=(base[:,2]>mapper.obstacle_min_z_m)&(base[:,2]<=1.25)
        selected &= vote_mask(base, depth[v,u], footprint, max_range)
        c,s=math.cos(pose.yaw),math.sin(pose.yaw)
        xy=base[selected,:2]@np.array([[c,s],[-s,c]])+[pose.x,pose.y]
        ij=np.floor(xy/grid.resolution).astype(np.int64)
        is_target=(labels[v[selected],u[selected]]==label) & (anchor is not None)
        keys,counts=np.unique(ij[is_target],axis=0,return_counts=True)
        votes={tuple(k):n for k,n in zip(keys,counts)}
        mixed=set(map(tuple,np.unique(ij[~is_target],axis=0)))
        # Both exposures contributing to a newly confirmed cell must support
        # target-only attribution before the chair supervisor may exempt it.
        self.reconcile(occupied,votes,mixed|self.unattributed_pending,mapper.min_occupied_points,anchor,stamp_ns)
        self.unattributed_pending.intersection_update(mapper.pending)
        self.unattributed_pending.update(key for key,(_,last) in mapper.pending.items()
                                         if last==mapper.stamp and (key in mixed
                                             or votes.get(key,0)<mapper.min_occupied_points))
        return [[int(i-ox),int(j-oy),x,y,t] for (i,j),(x,y,t) in self.owned.items()]
