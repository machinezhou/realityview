"""Rigid yaw and translation for a level, moving rig. No appearance or scene inputs."""
import numpy as np
from numba import njit


def level_path(poses):
    np.testing.assert_allclose(poses[:,2,:3],np.tile([0.,0.,1.],(len(poses),1)),atol=1.e-6)
    np.testing.assert_allclose(poses[:,2,3],poses[0,2,3],atol=1.e-5)
    np.testing.assert_allclose(np.linalg.det(poses[:,:3,:3]),1.,atol=1.e-6)


def relative(poses,t,ages):
    # All callers start with the current sample. Avoid rounding at lag zero.
    assert ages[0]==0 and np.all((0<=ages)&(ages<=t))
    out = np.linalg.inv(poses[t])@poses[t-ages]
    out[0] = np.eye(4)
    return out


@njit(cache=True,inline='always')
def rotate(m,x,y):
    return m[0,0]*x+m[0,1]*y,m[1,0]*x+m[1,1]*y


@njit(cache=True,inline='always')
def source_xy(m,x,y):
    x,y = x-m[0,3],y-m[1,3]
    return m[0,0]*x+m[1,0]*y,m[0,1]*x+m[1,1]*y


def bounds_in_current(poses,t,lag,left,right,velocity):
    corners = np.array([[x,y] for x in (left[0],right[0]) for y in (left[1],right[1])])
    world = corners@poses[t-lag,:2,:2].T+poses[t-lag,:2,3]+lag*velocity
    local = (world-poses[t,:2,3])@poses[t,:2,:2]
    return local.min(0),local.max(0)
