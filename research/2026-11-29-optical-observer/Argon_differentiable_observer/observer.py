"""Standalone perspective sphere observer: analytic arc integrals, piecewise shape derivatives.
No production imports. Camera update is an SE(3) left retraction, represented by scipy's SU(2) quaternion rotations.
Binary64 conic intersections are NOT certified predicates. Disjoint camera-depth slabs required.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from dataclasses import dataclass
from time import perf_counter
from math import pi
TAU=2*pi
W,H=48,40
X=np.linspace(-.65,.65,W+1);Y=np.linspace(-.55,.55,H+1)
DX=X[1]-X[0];DY=Y[1]-Y[0]
CENTERS=np.array([[-.63,-.33,3.0],[.18,-.32,4.7],[1.15,.18,6.6],[-1.13,1.38,8.6],[2.62,2.15,10.9]])
RADII=np.array([.57,.68,.92,.90,1.08])
COLORS=np.array([[.85,.18,.12],[.13,.72,.85],[.8,.71,.16],[.18,.84,.3],[.65,.22,.76],[.07,.09,.13]])
@dataclass
class Pose:
    rot: Rotation
    t: np.ndarray
    def update(self,delta):
        r=Rotation.from_rotvec(delta[3:]);return Pose(r*self.rot,r.apply(self.t)+delta[:3])
    def points(self,pts=CENTERS):return self.rot.apply(pts)+self.t

def skew(c):
    x,y,z=c;return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
@dataclass
class Ellipse:
    c:np.ndarray
    m:np.ndarray
    L:np.ndarray
    inv:np.ndarray
    M:np.ndarray
    K:float
    R:float
    def point(self,t):return self.m+self.L@np.array([np.cos(t),np.sin(t)])
    def inside(self,p):
        q=self.inv@(p-self.m);return q@q<1

def ellipses(pose):
    cs=pose.points()
    if np.any(cs[:,2]-RADII<=0) or np.any(cs[:-1,2]+RADII[:-1]>=cs[1:,2]-RADII[1:]):raise ValueError('unsupported depth ordering')
    out=[]
    for C,R in zip(cs,RADII):
        c=C[:2];z=C[2];k=z*z-R*R;n=C@C-R*R
        m=z*c/k;Q=(R*R/k)*(np.eye(2)+np.outer(c,c)/k);L=np.linalg.cholesky(Q);M=n*np.eye(2)-np.outer(c,c);K=R*R*n/k
        out.append(Ellipse(C,m,L,np.linalg.inv(L),M,K,R))
    return out

def grid_angles(e,axis,grid):
    a,b=e.L[axis];r=np.hypot(a,b);phi=np.arctan2(b,a);q=(grid-e.m[axis])/r;q=q[np.abs(q)<1];t=np.arccos(q)
    return np.r_[np.mod(phi+t,TAU),np.mod(phi-t,TAU)]

def pair_angles(a,b):
    # tan(t/2) polynomial: (p0+p1 cos t+p2 sin t)^2 = 1.
    v=b.inv@(a.m-b.m);U=b.inv@a.L
    P=np.stack([v+U[:,0],2*U[:,1],v-U[:,0]],axis=1)
    co=sum(np.convolve(p,p) for p in P)-np.array([1,0,2,0,1])
    roots=np.polynomial.polynomial.polyroots(co)
    ts=[float((2*np.arctan(r.real))%TAU) for r in roots if abs(r.imag)<1e-8*(1+abs(r.real))]
    return ts

def arc_int(e,a,b,x0):
    # Integral of (x-x0)dy for a CCW ellipse arc.
    x=e.m[0]-x0;A,B=e.L[0];C,D=e.L[1];dt=b-a;ss=np.sin(b)**2-np.sin(a)**2;s2=np.sin(2*b)-np.sin(2*a)
    return x*(C*(np.cos(b)-np.cos(a))+D*(np.sin(b)-np.sin(a))) +(-A*C+B*D)*ss/2 + A*D*(dt/2+s2/4)+B*C*(-dt/2+s2/4)

def arc_gradient(e,a,b):
    # Exact trigonometric moments of r r^T, r=(u,v,1). Shape derivative integral D_q/|grad D| ds.
    dt=b-a;ci=np.sin(b)-np.sin(a);si=np.cos(a)-np.cos(b);d2=(np.sin(2*b)-np.sin(2*a))/4;cs=(np.sin(b)**2-np.sin(a)**2)/2
    G=np.array([[dt,ci,si],[ci,dt/2+d2,cs],[si,cs,dt/2-d2]])
    B=np.array([[e.m[0],*e.L[0]],[e.m[1],*e.L[1]],[1,0,0]])
    T=B@G@B.T
    dC=(np.linalg.det(e.L)/e.K)*(T@e.c-e.c*np.trace(T))
    return dC@np.c_[np.eye(3),-skew(e.c)]

def front(es,p,start=0):
    for j in range(start,len(es)):
        if es[j].inside(p):return j
    return len(es)

def render(pose,grad=True,stats=False):
    es=ellipses(pose);n=len(es);area=np.zeros((H,W,n+1));J=np.zeros((H,W,3,6));arcs=visible=0
    # Pixel right edge contribution (x-xleft)=DX. Left edge zero.
    for ix,x in enumerate(X[1:]):
        cuts=list(Y)
        for e in es:
            q=(x-e.m[0])/e.L[0,0]
            if abs(q)<1:
                v=e.m[1]+e.L[1,0]*q;rr=e.L[1,1]*np.sqrt(1-q*q)
                cuts.extend(t for t in (v-rr,v+rr) if Y[0]<t<Y[-1])
        cuts=sorted(set(cuts))
        for a,b in zip(cuts,cuts[1:]):
            y=(a+b)/2;iy=np.searchsorted(Y,y)-1
            if 0<=iy<H:area[iy,ix,front(es,np.array([x,y]))]+=(b-a)*DX
    # Visible oriented silhouette boundaries; nearest material on the opposite side.
    for i,e in enumerate(es):
        cuts=[0.,TAU,*grid_angles(e,0,X),*grid_angles(e,1,Y)]
        for j,other in enumerate(es):
            if i!=j:cuts.extend(pair_angles(e,other))
        cuts=sorted(set(cuts));arcs+=len(cuts)-1
        for a,b in zip(cuts,cuts[1:]):
            if b-a<1e-13:continue
            p=e.point((a+b)/2);ix=np.searchsorted(X,p[0])-1;iy=np.searchsorted(Y,p[1])-1
            if not(0<=ix<W and 0<=iy<H) or any(o.inside(p) for o in es[:i]):continue
            j=front(es,p,i+1);visible+=1
            s=arc_int(e,a,b,X[ix]);area[iy,ix,i]+=s;area[iy,ix,j]-=s
            if grad:J[iy,ix]+=np.outer(COLORS[i]-COLORS[j],arc_gradient(e,a,b))
    area/=DX*DY;J/=DX*DY
    if np.max(abs(area.sum(axis=-1)-1))>1e-9 or np.min(area)<-1e-9 or np.max(area)>1+1e-9:raise ArithmeticError('area closure')
    img=area@COLORS
    return img,J,area,{'arcs':arcs,'visible_arcs':visible,'mixed_pixels':int(np.sum((area>1e-9).sum(axis=-1)>1)),'multi_branch_pixels':int(np.sum((area>1e-9).sum(axis=-1)>2))}

def dense(pose,ss):
    """Independent ray-sphere quadratic nearest positive root, uniform midpoint sampling."""
    C=pose.points();im=np.empty((H,W,3));area=np.empty((H,W,len(C)+1))
    u=(np.arange(W*ss)+.5)*DX/ss+X[0]
    for i in range(H):
        v=(np.arange(ss)+.5)*DY/ss+Y[i];uu,vv=np.meshgrid(u,v);a=uu*uu+vv*vv+1;dist=np.full_like(a,np.inf);which=np.full(a.shape,len(C),int)
        for k,(c,r) in enumerate(zip(C,RADII)):
            b=c[0]*uu+c[1]*vv+c[2];D=b*b-a*(c@c-r*r);t=(b-np.sqrt(np.maximum(D,0)))/a;hit=(D>=0)&(t>0)&(t<dist);dist=np.where(hit,t,dist);which=np.where(hit,k,which)
        for j in range(len(C)+1):area[i,:,j]=(which==j).reshape(ss,W,ss).mean(axis=(0,2))
    return area@COLORS,area

def solve(target,init,maxiter=40,noise=0.):
    p=init;history=[];lam=1e-3
    for i in range(maxiter):
        im,J,_,st=render(p);r=(im-target).ravel();A=J.reshape(-1,6);cost=np.mean(r*r);Hn=A.T@A;g=A.T@r;sv=np.linalg.svd(A,compute_uv=False);history.append({'iteration':i,'mse':float(cost),'singular_values':sv.tolist(),'lambda':lam,'translation':p.t.tolist(),'quaternion_xyzw':p.rot.as_quat().tolist()})
        if np.linalg.norm(g,np.inf)<1e-11:break
        accepted=False
        for _ in range(12):
            delta=np.linalg.solve(Hn+lam*np.diag(np.maximum(np.diag(Hn),1e-10)),-g)
            try:
                q=p.update(delta);new=render(q,False)[0];newcost=np.mean((new-target)**2)
            except (ValueError,ArithmeticError):newcost=np.inf
            if newcost<cost:
                p=q;lam=max(lam/3,1e-12);accepted=True;break
            lam*=10
        if not accepted or np.linalg.norm(delta)<1e-11:break
    return p,history
