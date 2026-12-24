"""Rear optical supervision only. 6 m witness, 640x320, 55 degree horizontal FOV.
Left brake/indicator ROI in the cropped witness, mirrored for the right side.
Rear surface distances estimated from the two witness scales (calibrate23).
"""
import numpy as np

METERS={
    'audi.tt':((31,41,3,12),(19,44,11,6),1.78),
    'dodge.charger_2020':((21,36,23,2),(23,29,17,5),2.20),
    'lincoln.mkz_2020':((56,29,24,4),(29,30,20,7),2.16),
}

def scores(crop,name):
    def readout(rect,ch):
        x,y,w,h=rect
        result=[]
        for u in [x,280-x-w]:
            rgb=crop[y:y+h,u:u+w].mean((0,1))
            result.append(float(rgb[ch]-rgb[2]))
        return result
    brake,indicator,_=METERS[name]
    return [min(readout(brake,0)),*readout(indicator,1)]

def rear(fleet):
    brake,indicator,plane=METERS[fleet['model']]
    scale=(6-plane)*np.tan(np.radians(27.5))/320
    result=[]
    for side,direction in [(-1,'L'),(1,'R')]:
        for channel,label,rect in [('B','brake',brake),(direction,'rear',indicator)]:
            x,y,w,h=rect
            center=np.array([-plane,side*(140-x-w/2)*scale,1+(20-y-h/2)*scale])
            grid=np.array([center+[0,u,v] for u in np.linspace(-w/2,w/2,7)*scale
                           for v in np.linspace(-h/2,h/2,5)*scale])
            result.append((channel,label+direction,np.array([-1,0,0]),grid))
    return result
