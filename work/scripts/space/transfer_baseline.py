"""Execute only the original 8 m branch, with the new static source calibration."""
import sys
from common import CAM,BASE,isolate,meta,digest
import roadview
import road_rays
import road_sight
import environment

isolate()
assert not (BASE/'raw').exists() and not (BASE/'review').exists()
roadview.VIEWS = road_sight.VIEWS = road_rays.VIEWS = (8,)
environment.EXPOSURE = road_rays.EXPOSURE = CAM
assert digest(CAM/'rgb/sensors.json') == meta(CAM/'streams.json')['sources']
roadview.run()
for opt in ([],['roof'],['valid']):
    sys.argv[1:] = opt
    road_sight.run()
road_rays.pack()
road_rays.apply()
environment.pack()
