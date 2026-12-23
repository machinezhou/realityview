"""Map-only inventory. No camera sensors or scene images."""
from capture import c, xyz, out, os, launch, Path, save

def run():
    client=c.Client('127.0.0.1',2200)
    client.set_timeout(90)
    w=client.load_world('Town02')
    rows=[]
    for obj in w.get_environment_objects(c.CityObjectLabel.Any):
        box=obj.bounding_box
        rows.append(dict(id=str(obj.id),name=obj.name,label=str(obj.type),
            pose=obj.transform.get_matrix(),center=xyz(box.location).tolist(),
            half=xyz(box.extent).tolist(),axes=c.Transform(rotation=box.rotation).get_matrix()))
    lamps=w.get_lightmanager().get_all_lights()
    save(out/'inventory.json',dict(map=w.get_map().name,version=client.get_server_version(),
        objects=rows,lamps=[[l.id,xyz(l.location).tolist()] for l in lamps]))

if __name__=='__main__':
    if os.getenv('WHITE_CHILD'):run()
    else:
        out.mkdir()
        os.environ['WHITE_CHILD']='1'
        launch(out,Path(__file__).resolve(),2*10**9)
