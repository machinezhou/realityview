"""Numerical summary and evidence from a completed projection28 replay. No model use."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collect24 import digest, read, write

NAVY="#0c1421"
TEXT="#edf4fa"
MUTED="#a0b2c9"
MINT="#45e0bf"
GOLD="#ffd166"


def ray_distances(z,u,v,vertices):
    """Distance to the wall and nearest positive two-sided triangle crossing."""
    f=640/np.tan(np.deg2rad(55))
    angle=np.deg2rad(21)
    down=(v+.5-360)/f
    xyz=np.array([np.cos(angle)-down*np.sin(angle),(640-u-.5)/f,
                  -np.sin(angle)-down*np.cos(angle)])*z+[-8,0,6]
    origin=np.array([.65,-1.14,1.15])
    direction=xyz-origin
    wall=np.linalg.norm(direction)
    direction/=wall
    a,b,c=vertices.reshape(-1,3,3).transpose(1,0,2)
    e1,e2=b-a,c-a
    t=origin-a
    p=np.cross(direction,e2)
    q=np.cross(t,e1)
    det=(p*e1).sum(1)
    with np.errstate(divide="ignore",invalid="ignore"):
        x=(t*p).sum(1)/det
        y=(q@direction)/det
        d=(e2*q).sum(1)/det
    ok=(np.abs(det)>1e-10)&(x>=0)&(y>=0)&(x+y<=1)&(d>0)
    return float(wall),float(d[ok].min())


def summary(root,d):
    log=read(root/"audit.json")
    assert digest(root/"mesh.npy")==log["mesh"]
    rows=log["frames"]
    assert [r["t"] for r in rows]==list(range(100))
    ratios={a:sum(r[a] for r in rows)/sum(r[b] for r in rows) for a,b in (
        ("matched","wall"),("right_match","right_union"),("C2","C1"),("C3_slot0","C1"),
        ("C4_any","C1"),("C5_car_top","C1"),("C6_car_mass","C1"),("D3","D2"),("D4","D2"),
        ("D5_mass","D2"),("D5_over_half","D2"),("G2_gate_sum","D4"))}
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k.endswith(("_wall","_right","_other"))}
    counts={k:sum(r[k] for r in rows) for k in ("wall","matched","wall_as_car","C1","C2","C5_car_top",
                                                  "D2","D3","D4","D5_over_half")}
    # One coarse site, and the lower right of its four corresponding fine sites.
    u,v=1164,388
    assert d["wall"][v,u] and d["wall"][v+2,u+2]
    actor=read(Path("runs/s27matchqueueAR0A1/e27blind14b0a1/input/049.json"))["actors"][2]
    vertices=np.load(root/"mesh.npy").astype(float)@np.array(actor["rotation"]).T+actor["bottom"]
    wall,car=ray_distances(d["z"][v,u],u,v,vertices)
    assert 0<car<wall
    row=dict(target=[u,v],C2=d["initial"][v//8,u//8].tolist(),C3=d["shifted"][v//8,u//8].tolist(),
             fine_target=[u+2,v+2],D3=d["fine_uv"][v//4,u//4].tolist(),
             D5=float(d["mass"][v//4,u//4]),G2=float(d["gate"][v//4,u//4]),wall_m=wall,car_m=car)
    return dict(ratios=ratios,means=means,counts=counts,t49=row,
                max_geom_px=max(r["C2_max_error_px"] for r in rows),
                gate_valid_fraction=counts["D4"]/counts["D3"],
                activated_frames=sum(r["window_wall"]>r["window_other"] for r in rows))


def font(size,bold=False):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-"+
                              ("Bold" if bold else "Regular")+".ttc",size,index=2)


def diagram(d,metrics,out):
    im=Image.new("RGB",(1488,1032),NAVY)
    draw=ImageDraw.Draw(im)

    def text(x,y,t,size=20,color=TEXT,bold=False):
        draw.text((x,y),t,font=font(size,bold),fill=color,anchor="lt")

    text(38,28,"REALITYVIEW     /     M  ·  96K     /     TOWN 04                                   04.9 s      ·      049 / 099",19,MINT,True)
    text(36,73,"为什么车窗出现在墙上？",39,TEXT,True)
    text(36,137,"同一面墙，跟车机位看得见，右鱼眼的视线却先碰到车。圆圈标出同一条回采射线。",23,MUTED)
    target=metrics["t49"]
    panel_w,panel_h=456,258

    def panel(index,title,photo,xy,start,caption,explain,color):
        x=36+480*(index%3)
        y=194+387*(index//3)
        text(x,y,title,21,color,True)
        x0,y0,w,h=start
        a=Image.fromarray(photo).crop((x0,y0,x0+w,y0+h)).resize((panel_w,panel_h),Image.Resampling.LANCZOS)
        im.paste(a,(x,y+36))
        if xy:
            cx=x+(xy[0]-x0+.5)*panel_w/w
            cy=y+36+(xy[1]-y0+.5)*panel_h/h
            for radius,c,width in [(13,"#0c1421",4),(12,color,2)]:
                draw.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),outline=c,width=width)
        text(x,y+308,caption,19,TEXT,True)
        text(x,y+341,explain,17,MUTED)

    target_crop=(976,310,304,172)
    pt=target["target"]
    panel(0,"01     第三人称参考  ·  仅核验",d["gt"],pt,target_crop,
          "墙上的目标格  (1164, 388)","参考画面没有窗框，白模也标为墙。",MINT)
    panel(1,"02     A1  右鱼眼实收画面",d["fish"],target["C2"],(103,184,456,258),
          f"视线先碰到白模车体  {target['car_m']:.2f} m",
          f"沿同一条射线，白模墙面在 {target['wall_m']:.2f} m 处。",GOLD)
    panel(2,"03     C2 → C4  右鱼眼局部",d["fish"],target["C3"],(230,269,152,86),
          "修正后的落点仍在右车侧窗","坐标可投影，采样时缺少源视角的遮挡判断。",GOLD)
    panel(3,"04     H2  修复前的 M 原始输出",d["rgb"],pt,target_crop,
          "右墙出现与车窗相似的结构","未经过视频压缩，也未接入写实化模型。",GOLD)
    for i,k,title in [(4,"coarse","05     只替换粗路  E1"),(5,"fine","06     只替换细路  D6")]:
        diff=np.abs(d[k].astype(float)-d["rgb"]).mean(2)
        vis=np.minimum(1,diff/32)[:,:,None]
        heat=np.rint((1-vis)*[12,22,38]+vis*[255,200,94]).astype("u1")
        panel(i,title,heat,None,target_crop,
              f"该帧右墙平均变化  {metrics['current'][k+'_wall']:.2f} / 255",
              "同色标显示绝对变化，亮色表示变化大。",MINT)
    text(36,980,"下排两张差值图只用于追踪路径。把右鱼眼侧窗小块增亮 40，再单独传递指定分支，其余输入保持原值。",18,MUTED)
    im.save(out/"projection.png")


if __name__=="__main__":
    root=Path(sys.argv[1])
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=False)
    with np.load(root/"tap49.npz") as d:
        result=summary(root,d)
        result["current"]=read(root/"audit.json")["frames"][49]
        write(out/"summary.json",result)
        diagram(d,result,out)
