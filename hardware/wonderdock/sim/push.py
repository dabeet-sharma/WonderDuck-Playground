"""How far off the duck can be and still reach both contacts.

A planar model: a rigid seated duck pushed at a constant force, no legs and no policy.
Usage: python push.py   (needs mujoco, numpy; writes push_results.json)"""
import mujoco,numpy as np,itertools,json,sys
from multiprocessing import Pool
def box(x0,x1,y0,y1,z0=.045,z1=.084): return [(x,y,z) for x in(x0,x1) for y in(y0,y1) for z in(z0,z1)]
def prism(p,z0=45,z1=84): return [(x/1e3,y/1e3,z/1e3) for x,y in p for z in(z0,z1)]
def xml(mu,drop):
    P={}
    for s in(1,-1):
        P[f'ck{s}']=[(15*s,24),(15*s,52),(24*s,52),(24*s,24)]; P[f'fl{s}']=[(15*s,24),(31*s,8),(35*s,8),(35*s,11),(24*s,26)]
    P['rear']=[(-24,52),(24,52),(24,57),(-24,57)]
    T={'t1':[(-13,5.3),(13,5.3),(13,36),(-13,36)],'t2':[(-13,36),(13,36),(5,48.5),(0,50),(-5,48.5)]}
    M=lambda n,p:f'<mesh name="{n}" vertex="{" ".join("%.5f %.5f %.5f"%v for v in prism(p))}"/>'
    c='type="mesh" condim="3" solref="0.004 1"'
    leaf=''.join(f'<body name="l{s}" pos="{s*.0135} .0285 .067"><joint name="l{s}" type="slide" axis="{s} 0 0" range="-0.003 0.005" stiffness="127" springref="-0.003" damping="1"/><geom name="leaf{s}" type="capsule" fromto="0 0 -.004 0 0 .004" size=".0015" mass=".002" contype="2" conaffinity="2" friction="0.25 0 0"/></body>' for s in(1,-1))
    return f'''<mujoco><option timestep="0.001" gravity="0 0 0"/><asset>{"".join(M(n,p) for n,p in {**P,**T}.items())}</asset><worldbody>
    {"".join(f'<geom name="{n}" mesh="{n}" {c} friction="{mu} 0 0"/>' for n in P)}{leaf}
    <body name="duck" pos="0 -.0591 0"><joint name="x" type="slide" axis="1 0 0" damping="60"/><joint name="y" type="slide" axis="0 1 0" damping="60"/><joint name="r" type="hinge" axis="0 0 1" damping=".15"/>
    <inertial pos="0 0 .07" mass=".815" diaginertia=".001 .001 .001"/>
    {"".join(f'<geom name="{n}" mesh="{n}" {c} pos="0 .0591 0" contype="3" conaffinity="3" friction="{mu} 0 0"/>' for n in T)}</body></worldbody></mujoco>'''
def run(a):
    off,yaw,F,mu=a; m=mujoco.MjModel.from_xml_string(xml(mu,0)); d=mujoco.MjData(m)
    d.qpos[2]=d.qpos[3]=0; q=lambda n:m.joint(n).qposadr[0]; v=lambda n:m.joint(n).dofadr[0]
    for s in(1,-1): d.qpos[q(f'l{s}')]=-.003
    d.qpos[q('x')]=off/1e3; d.qpos[q('y')]=-.060; d.qpos[q('r')]=np.radians(yaw)
    for i in range(7000):
        r=d.qpos[q('r')]; d.qfrc_applied[v('x')]=-F*np.sin(r); d.qfrc_applied[v('y')]=F*np.cos(r); mujoco.mj_step(m,d)
    Y,X,r=d.qpos[q('y')]*1e3,d.qpos[q('x')]*1e3,np.degrees(d.qpos[q('r')])
    ok=0;f=[]
    for s in(1,-1):
        g=m.geom(f'leaf{s}').id; t=sum(1 for c in d.contact[:d.ncon] if g in(c.geom1,c.geom2)); p=d.geom_xpos[g]*1e3
        R=np.array([[np.cos(np.radians(r)),np.sin(np.radians(r))],[-np.sin(np.radians(r)),np.cos(np.radians(r))]]); u=R@(p[:2]-[X,Y-59.1])-[0,59.1]
        ok+= t>0 and 12.5<u[1]<35.5; f.append(127*(d.qpos[q(f'l{s}')]+.003))
    return (off,yaw,F,mu,bool(ok==2),*[round(float(z),2) for z in (Y,X,r,min(f))])
if __name__=='__main__':
    offs=range(-30,31,5); yaws=(-15,-10,-5,0,5,10,15)
    jobs=[(o,y,F,mu) for F,mu in((2.5,.3),(1.5,.3),(2.5,.5)) for o in offs for y in yaws]
    with Pool(4) as p: R=p.map(run,jobs,4)
    json.dump(R,open('push_results.json','w'))
    for F,mu in((2.5,.3),(1.5,.3),(2.5,.5)):
        print(f'push {F} N, plastic friction {mu}; rows = sideways miss mm, cols = heading error {yaws}')
        for o in offs: print('%4d '%o,' '.join('ok' if [r for r in R if r[:4]==(o,y,F,mu)][0][4] else '--' for y in yaws))
    g=[r for r in R if r[4]]; print('min spring force when connected N',min(r[8] for r in g),'depth range',min(r[5] for r in g),max(r[5] for r in g)); print([r for r in R if not r[4]][:8])
