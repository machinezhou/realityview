"""Evaluation of the final abstention layer, after the source-only outputs freeze."""
import os
from night_media import (BASE,PAIR,SINGLE,PRIOR,TURN,Review,grid_for,setup_view,camera,
        digest,verify,require,np,N,frame,file_at,temporal,target,source_class,rebuild,row,cv,PIX)
from paired_common import decode_id,decode_z
from night_data import RAW
from common import meta


def legacy_event(t,delta):
    # Re-evaluate exactly the original last-layer events on the turn,
    # independently of any new errors elsewhere in the same car silhouette.
    with np.load(file_at(PRIOR/'study/recovery_result8',t)) as a, \
         np.load(file_at(RAW/'instance_segmentation',t+100)) as b, \
         np.load(file_at(RAW/'depth',t+100)) as c:
        ids = [i for i in meta(PRIOR/'review/audit.json')['actors'][1:] if i is not None]
        f = a['flat']
        obj,tag = decode_id(b['mid'])
        z = decode_z(c['mid']).flat[f]
        bad = f[np.isin(obj.flat[f],ids)&np.isin(tag.flat[f],[14,15])&(a['z']>z+.15+.01*z)]
        return len(bad),np.isin(bad,delta['removed']).sum(),np.isin(bad,delta['added']).sum()


def run():
    mode = int(os.environ.get('NIGHT_COMPACT',0))
    layer = ('front','extent','lateral')[mode]
    product = PAIR/layer
    control = BASE/(layer+'_reference')
    report = Review(BASE/('screen','release','result')[mode])
    rig = camera()
    view = setup_view(rig,8)
    grid = grid_for(rig).reshape(-1,3)
    intr = view[:3,:3]@rig['mid_k'].T
    raw = np.stack([frame(t).reshape(-1,3) for t in range(N)])
    poses = np.load(PRIOR/'study/native5/pose.npy')
    labels = np.zeros((N,4*PIX),'B')
    deps,tables = {},{}
    for path in (SINGLE,PAIR,PRIOR):
        deps[path.name] = require(path)
        tables[path.name] = np.load(path/'study/env_cal/lut.npz')['vec']
    for current,before in [(product,PAIR/'clean'),(control,BASE/'checked')]:
        assert verify(current)['prior']==digest(before/'frozen.json')
        verify(before)
        deps[current.name]=digest(current/'frozen.json')
    last = None
    event = np.zeros(3,'int64')
    for t in range(N):
        truth = target(t)
        labels[t] = source_class(t).ravel()
        report.frames.append({})
        links = temporal(t,grid,view[:3,3],poses,intr,last,truth) if t else None
        last = truth
        def load(root,delta):
            return rebuild(root,t,rig,view,tables[root.name],raw,delta)
        a,_ = load(SINGLE,None)
        with np.load(file_at(product,t)) as f,np.load(file_at(control,t)) as g, \
             np.load(file_at(PAIR/'clean',t)) as previous:
            j,v = load(PAIR,f)
            old,ref = load(PRIOR,g)
            _,pre = load(PAIR,previous)
            assert np.array_equal(np.flatnonzero((v[2]<0)&(pre[2]>=0)),f['blocked'])
            assert np.array_equal(v[0][v[2]>=0],pre[0][v[2]>=0])
            assert np.all((v[2]<0)|(pre[2]>=0))
            if TURN:
                event += legacy_event(t,g)
            report.measure(t,'visual',v,truth,labels,links,f)
            report.measure(t,'ideal',ref,truth,labels,links,g)
            report.emit(t,'visual',row(t,a[0],v[0],'四路 RGB   /   单时刻估深 + 上一版 8 米投影',
                                        '四路 RGB   /   双时刻估深 + 扩展视场 + 遮挡复核'))
            report.emit(t,'ideal',row(t,old[0],ref[0],'上一版  /  模拟器源距离与位姿',
                                       '遮挡复核与历史重查  /  同一源距离与位姿'))
            report.emit(t,'direct',row(t,j[0],v[0],'双时刻估深 + 上一版投影','同一深度 + 占据与历史复核'))
            report.emit(t,'follow',v[0])
            report.emit(t,'research',ref[0])
            report.emit(t,'reference',row(t,v[0],truth[0],'四路 RGB   /   8 米重建','同机位 CARLA 原片   /   仅评估'))
            report.emit(t,'ideal_ref',row(t,ref[0],truth[0],'模拟器源距离与位姿   /   8 米重建','同机位 CARLA 原片   /   仅评估'))
            heat = cv.cvtColor(cv.cvtColor(j[0],cv.COLOR_BGR2GRAY)//2,cv.COLOR_GRAY2BGR)
            heat[j[2]<0] = [28,18,10]
            for k,col in enumerate([(45,65,239),(45,35,26),(60,137,252),(150,238,59),(238,179,51),
                                     (160,210,240),(80,44,174),(119,200,86),(30,115,249)],1):
                heat[f['status']==k] = col
            src = np.array([[176,226,81],[16,166,242],[224,135,53],[190,83,220]],'B')[v[2]//PIX]
            src[v[2]<0] = 0
            src[v[3]>0] //= 2
            now = f['current']
            same = raw[t,now]
            same[now<0] = 0
            report.emit(t,'audit',np.vstack([row(t,same,v[0],'仅当前点与面  /  遮挡复核前','8 米最终重建  /  当前与过去 5 秒'),
                row(t,src,heat,'前绿 后橙 左蓝 右紫   /   暗色为历史','绿当前  蓝历史  黄远景方向  红撤回  橙保留空缺')]))
    if TURN:
        assert event[0]==547
        deps['old_event_total_retracted_replaced'] = event.tolist()
        print('original event, withheld, replaced',event)
    report.finish(deps)


if __name__=='__main__':
    run()
