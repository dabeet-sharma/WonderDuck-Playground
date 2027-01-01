"""Least gap between the seated WonderDuck and the dock, by surface sampling.

Usage: python fit.py <scene_visual.xml> parts   (needs mujoco, numpy, trimesh, rtree)"""
import trimesh,numpy as np,mujoco,sys
S=sys.argv[2]; parts={k:trimesh.load(f'{S}/{k}.stl') for k in ('body','lid','sign','mount','tail')}
for k,p in parts.items(): print(k,'watertight',p.is_watertight,p.bounds.round(1).tolist())
m=mujoco.MjModel.from_xml_path(sys.argv[1]); d=mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m,d,0); home=d.qpos.copy()
J={mujoco.mj_id2name(m,3,i):m.jnt_qposadr[i] for i in range(m.njnt)}
G=[]
rng=np.random.default_rng(0)
for g in range(m.ngeom):
    if m.geom_group[g]!=2 or m.geom_type[g]!=7: continue
    k=m.geom_dataid[g];a=m.mesh_vertadr[k];v=m.mesh_vert[a:a+m.mesh_vertnum[k]];fa=m.mesh_faceadr[k];f=m.mesh_face[fa:fa+m.mesh_facenum[k]]
    s=np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(v,f,process=False),2500,seed=1)[0])
    if len(v)>2500: v=v[rng.choice(len(v),2500,False)]
    G.append((mujoco.mj_id2name(m,5,g),g,np.vstack([v,s])))
def pts(back=0.,z=62.7,seat=True,**q):
    d.qpos[:]=home
    if seat:
        for n,x in dict(left_hip_roll=0,left_hip_pitch=-.5585,left_knee=1.2217,left_ankle=.2443,right_hip_roll=0,right_hip_pitch=.5585,right_knee=-1.2217,right_ankle=-.2443).items(): d.qpos[J[n]]=x
    for n,x in q.items(): d.qpos[J[n]]=x
    d.qpos[:3]=[0,0,z/1e3]; mujoco.mj_kinematics(m,d); o=[]
    for n,g,s in G:
        w=(s@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])*1000
        o.append((n,np.c_[w[:,1],-w[:,0]-59.1-back,w[:,2]]))   # duck frame -> dock frame
    return o
def test(lbl,o,names):
    worst=(99,'','')
    for n,w in o:
        for k in names:
            b=parts[k].bounds; near=((w>b[0]-8)&(w<b[1]+8)).all(1)
            if near.any():
                q=w[near]; q=q[::max(1,len(q)//1500)]; sd=-trimesh.proximity.signed_distance(parts[k],q); worst=min(worst,(round(float(sd.min()),1),n,k))
    print(lbl,'least gap (neg = overlap)',worst)
D=('body','lid','sign')
test('seated, docked, vs dock',pts(),D)
test('seated, vs tail+mount',pts(),('mount','tail'))
test('docked, head back and turned',pts(neck_pitch=-.6,head_pitch=-1.2,head_yaw=1.5),D)
test('5 mm deeper than nominal',pts(back=-5),D)
test('16 mm deeper than nominal',pts(back=-16),D)
test('24 mm deeper than nominal',pts(back=-24),D)
