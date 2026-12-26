"""Room for the charging plug beside the left leg, standing, sitting down and in random poses.

Usage: python plug.py <scene_visual.xml>   (needs mujoco, numpy)"""
# how far can a plug stick out of the DC jack (trunk y=30.3) before the left leg meets it?
import mujoco,sys,numpy as np
m=mujoco.MjModel.from_xml_path(sys.argv[1]); d=mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m,d,0); home=d.qpos.copy()
G=[]
for g in range(m.ngeom):
    n=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or ''
    if m.geom_group[g]==2 and n.startswith('visual_p_left') and m.geom_type[g]==7:
        k=m.geom_dataid[g];a=m.mesh_vertadr[k]; v=m.mesh_vert[a:a+m.mesh_vertnum[k]]
        # surface samples: triangle centroids + verts + edge midpoints
        fa=m.mesh_faceadr[k]; f=m.mesh_face[fa:fa+m.mesh_facenum[k]]; t=v[f]
        big=np.linalg.norm(t.max(1)-t.min(1),axis=1)>.003
        w=np.random.default_rng(0).dirichlet([1,1,1],12)
        s=np.concatenate([v,(w[None,:,:,None]*t[big][:,None]).sum(2).reshape(-1,3)])
        if len(s)>12000: s=s[np.random.default_rng(1).choice(len(s),12000,False)]
        G.append((n,g,s))
b=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'trunk_base')
def lim(q,x0,x1,z0,z1):
    d.qpos[:]=home; d.qpos[7:12]=q; mujoco.mj_kinematics(m,d); R=d.xmat[b].reshape(3,3); best=(99,'')
    for n,g,s in G:
        w=((s@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.xpos[b])@R)*1000
        k=(w[:,0]>x0)&(w[:,0]<x1)&(w[:,2]>z0)&(w[:,2]<z1)&(w[:,1]>30.3)
        if k.any(): best=min(best,(w[k,1].min()-30.3,n))
    return best
h=home[7:12]; seat=np.array([h[0],0,-.5585,1.2217,.2443])
boxes={'axis plug d11':(-46.4,-35.4,-3.7,7.3),'plug+cable back':(-60,-35.4,-3.7,7.3),'plug+cable up':(-46.4,-35.4,-3.7,30)}
rng=np.random.default_rng(2)
for bn,bx in boxes.items():
    print(bn,'home',lim(h,*bx),'seat',lim(seat,*bx))
    r=[]
    for a in np.linspace(0,1,9):
        for roll in (-.2,-.1,0,.1,.2):
            for yaw in (-.2,0,.2):
                q=h+(seat-h)*a; q[1]+=roll; q[0]+=yaw; r.append((lim(q,*bx),round(float(a),2),roll,yaw))
    print('  sit path +-0.2 rad roll/yaw, worst',min(r)); print('  roll 0 worst',min(x for x in r if x[2]==0))
    e=[lim(rng.uniform(m.jnt_range[1:6,0],m.jnt_range[1:6,1]),*bx) for _ in range(250)]
    print('  any legal pose worst',min(e), 'share <14mm',np.mean([x[0]<14 for x in e]))
