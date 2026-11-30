"""Exact rational tangent-fiber transport and gauge-covariant coupling."""
from fractions import Fraction as F
import random,json,math
import numpy as np
from interval_upstream import initial,candidate,event,dot,scale,sub
import interval_upstream as iv
iv.BITS=112

def add(a,b):return tuple(x+y for x,y in zip(a,b))
def mul(a,s):return tuple(x*s for x in a)
def inner(a,b):return sum(x*y for x,y in zip(a,b))
def frame(u,v,south=False):
    n=1+u*u+v*v
    d=(2*u/n,2*v/n,(1-u*u-v*v)/n)
    a=(1-2*u*u/n,-2*u*v/n,-2*u/n);b=(-2*u*v/n,1-2*v*v/n,-2*v/n)
    if south:d,a,b=[(x,-y,-z) for x,y,z in (d,a,b)]
    return d,(a,b)
def lift(E,v):return add(mul(E[0],v[0]),mul(E[1],v[1]))
def coord(E,b):return tuple(inner(e,b) for e in E)
def parallel(d,e,b):
    den=1+inner(d,e)
    if not den:raise ValueError('antipodal: path not unique')
    assert inner(d,b)==0
    return add(b,mul(add(d,e),-inner(b,e)/den))
def gauge(E,t):
    c=(1-t*t)/(1+t*t);s=2*t/(1+t*t)
    return (lift(E,(c,s)),lift(E,(-s,c)))
def couple(d,E,neighbors):
    v=(F(0),F(0))
    for e,G,b,w in neighbors:v=add(v,mul(coord(E,parallel(e,d,lift(G,b))),w))
    return v

def spinor(d):
    x,y,z=map(float,d)
    if z>=0:a=1;b=complex(x,y)/(1+z)
    else:a=complex(x,-y)/(1-z);b=1
    v=np.array([a,b],complex);return v/np.linalg.norm(v)
def phase(ds,scales=None):
    z=[spinor(d) for d in ds]
    if scales is not None:z=[v*c for v,c in zip(z,scales)]
    links=[np.vdot(a,b) for a,b in zip(z,z[1:]+z[:1])]
    if any(abs(a)==0 for a in links):raise ValueError('zero link')
    return np.angle(np.prod([a/abs(a) for a in links]))

def main():
    rng=random.Random(513); checks={};maxphase=0;maxhol=0;naive=0
    def check(k,v):
        assert v,k;checks[k]=checks.get(k,0)+1
    def q():return F(rng.randint(-15,15),16)
    for _ in range(256):
        u,v=q(),q()
        if u==v==0:u=F(1,16)
        d,E=frame(u,v);ds,G=frame(u/(u*u+v*v),-v/(u*u+v*v),True)
        check('chart_direction',d==ds)
        for H in (E,G):check('frame_orthonormal',inner(H[0],H[0])==inner(H[1],H[1])==1 and inner(H[0],H[1])==inner(H[0],d)==inner(H[1],d)==0)
        b=(q(),q());world=lift(E,b);check('chart_fiber_reconstruction',lift(G,coord(G,world))==world)
        e,H=frame(q(),q());w=parallel(d,e,world)
        check('transport_tangent_norm',inner(w,e)==0 and inner(w,w)==inner(world,world))
        check('transport_inverse',parallel(e,d,w)==world)
        neigh=[];gauged=[];worldsum=(F(0),)*3
        for k in range(3):
            f,J=frame(q(),q());c=(q(),q());weight=F(k+1,6);K=gauge(J,q())
            neigh.append((f,J,c,weight));gauged.append((f,K,coord(K,lift(J,c)),weight));worldsum=add(worldsum,mul(parallel(f,d,lift(J,c)),weight))
        E2=gauge(E,q());a=couple(d,E,neigh);b2=couple(d,E2,gauged)
        check('coupling_world_oracle',lift(E,a)==worldsum);check('coupling_gauge_covariance',lift(E2,b2)==worldsum)
        plain=sum((np.array([float(x) for x in c])*float(w) for _,_,c,w in neigh),np.zeros(2));plain2=sum((np.array([float(x) for x in c])*float(w) for _,_,c,w in gauged),np.zeros(2))
        naive+=not np.allclose(plain,plain2,rtol=0,atol=1e-12)
        # non-antipodal triangle on northern hemisphere, spherical excess via independent determinant formula
        f,_=frame(q(),q());pts=[d,e,f];p=phase(pts);p2=phase(pts,[complex(rng.random()+.5,rng.random()) for _ in pts]);maxphase=max(maxphase,abs(np.angle(np.exp(1j*(p-p2)))))
        a0=np.array(d,float);a1=np.array(e,float);a2=np.array(f,float);omega=2*math.atan2(np.linalg.det(np.stack([a0,a1,a2])),1+a0@a1+a1@a2+a2@a0)
        maxhol=max(maxhol,abs(np.angle(np.exp(1j*(2*p-omega)))))
        b0=E[0];b1=parallel(d,e,b0);b2=parallel(e,f,b1);b3=parallel(f,d,b2);c,s=map(float,coord(E,b3));ang=math.atan2(s,c);check('loop_solid_angle',abs(np.angle(np.exp(1j*(ang-omega))))<1e-12)
    # Axial sphere actual nonlinear event, express outgoing ray offset b=p-(p.d)d.
    box=[(F(0),F(0))]*4;p,d=initial(box);c=[F(5,2),F(0),F(0)];t=candidate(p,d,c,F(1));h,out=event(p,d,c,F(1),t);offset=sub(h,scale(out,dot(h,out)))
    # input chart u,v has d_y=2u,d_z=2v. Divide corresponding columns by 2 for unit direction coordinates.
    expected=[[4,0,F(15,2),0],[0,4,0,F(15,2)],[2,0,4,0],[0,2,0,4]];matrix=[]
    for i,x in enumerate([offset[1],offset[2],out[1],out[2]]):
        row=[]
        for j,g in enumerate(x.g):
            a,b=F(g.l,1<<iv.BITS),F(g.h,1<<iv.BITS);a/=2 if j>=2 else 1;b/=2 if j>=2 else 1
            check('axial_reflection_block',a==b==expected[i][j]);row.append(str(a))
        matrix.append(row)
    check('axial_reflection_symplectic',F(4)*4-F(15,2)*2==1)
    try:parallel((0,0,1),(0,0,-1),(1,0,0));raise AssertionError('missing antipode reject')
    except ValueError:check('antipodal_rejection',True)
    assert maxphase<1e-12 and maxhol<1e-12
    out={'checks':checks,'total':sum(checks.values()),'naive_coordinate_average_changes':int(naive),'triangles':256,'max_spinor_gauge_phase_error_rad':maxphase,'max_double_spinor_phase_vs_solid_angle_error_rad':maxhol,'axial_reflection_matrix':matrix,'scope':'Exact rational frame/parallel transport/coupling, floating phase and solid angle comparison; no coherent optical field or actual interactions between independent rays.'}
    print(json.dumps(out,indent=2));open('BUNDLE_RESULTS.json','w').write(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
