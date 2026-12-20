"""Geometry used by the synthetic four-camera occlusion diagnostic."""
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/'runs'/os.environ.get('RV_PAIRED_RAW','paired_02')
OUT = ROOT/'runs'/os.environ.get('RV_PAIRED_OUT','paired_study')
assert all(p.resolve().parent == ROOT/'runs' for p in (RAW,OUT))
sys.path[:0] = [str(ROOT/'upstream/driverender_161'),str(ROOT/'upstream/pi3x_control')]
RIG = ('front','rear','left','right')
FACES = ('forward','left','right','sky','ground')
N = 101
SIZE, HALF = 768, 95
FC = SIZE/2/np.deg2rad(HALF)
UE_TO_FLU = np.diag([1.,-1.,1.,1.])
CV_TO_UE = np.array([[0.,0.,1.,0.],[1.,0.,0.,0.],[0.,-1.,0.,0.],[0.,0.,0.,1.]])
cv2.setNumThreads(2)


def meta(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,d):
    with p.open('x') as f:
        json.dump(d,f,indent=2,allow_nan=False)
        f.write('\n')


def k_matrix(w,h,fov):
    f = w/2/np.tan(np.deg2rad(fov/2))
    return np.array([[f,0,w/2-.5],[0,f,h/2-.5],[0,0,1.]],np.float32)


def pose(sensor):
    mat = UE_TO_FLU @ sensor['local'] @ CV_TO_UE
    assert abs(np.linalg.det(mat)-1)<1e-5
    return mat.astype('f')


def rays(size=SIZE):
    y,x = np.mgrid[:size,:size].astype('f') - (size-1)/2
    r = np.hypot(x,y)
    theta = r*(SIZE/size)/FC
    scale = np.sin(theta)/np.maximum(r,1e-7)
    return np.stack((x*scale,y*scale,np.cos(theta)),axis=-1).astype('f'), r<size/2


def pixels(ray):
    x,y,z = np.moveaxis(ray,-1,0)
    r = np.hypot(x,y)
    scale = FC*np.arctan2(r,z)/np.maximum(r,1e-7)
    return (np.stack((x*scale,y*scale),-1)+(SIZE-1)/2).astype('f')


def decode_z(bgr):
    return ((bgr[:,:,0].astype('f')*256+bgr[:,:,1])*256+bgr[:,:,2])*(1000./16777215)


def decode_id(bgr):
    return bgr[:,:,0].astype('uint16')*256 + bgr[:,:,1],bgr[:,:,2]


class Video:
    def __init__(self,path,w,h):
        self.path = path
        self.wh = w,h
        self.n = 0
        self.proc = subprocess.Popen(['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-s',f'{w}x{h}',
             '-r','10','-pix_fmt','bgr24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','14',
             '-preset','veryfast','-threads','5','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)

    def write(self,frame):
        assert frame.shape==(self.wh[1],self.wh[0],3) and frame.dtype==np.uint8
        self.proc.stdin.write(frame.tobytes())
        self.n += 1

    def finish(self):
        self.proc.stdin.close()
        assert self.proc.wait()==0 and self.n==N
        return verify_video(self.path)


def verify_video(path):
    r = subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                        'frame=best_effort_timestamp_time','-of','json',str(path)],capture_output=True,check=True)
    assert not r.stderr
    np.testing.assert_allclose([float(i['best_effort_timestamp_time']) for i in json.loads(r.stdout)['frames']],
                               np.arange(N)/10)
    return digest(path)
