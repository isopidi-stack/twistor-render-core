"""Exploratory scanline shape derivative observer. Same Robinson launch and spheres as prior observer.
Binary64; sampled event discovery, numerical quadrature, not interval certified.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from numpy.polynomial.legendre import leggauss
import time
C=np.array([[-3/8,-1/5,-3/4],[9/20,1/5,-1],[0,7/10,-9/5]])
RAD=np.array([9/20,2/5,9/20]); COAT=np.array([[3/25,7/20,13/25],[13/20,9/25,1/10],[9/10,7/40,3/25]]); REF=np.array([17/20,4/5,0.])
E=np.eye(3); CAP=4

def launch(x,y,R,t,ad):
    r=x*x+y*y+1/16-1; h=np.hypot(r,.5); a=-np.sqrt((h+r)/2); b=.25/a; den=1+a*a
    p0=np.stack((x,y,np.full_like(x,.25)),axis=1); d0=np.stack(((a*x+y)/den,(a*y-x)/den,b),axis=1)
    p=p0@R.T+t; d=d0@R.T
    if not ad:return p,d,None,None
    # Seven derivative columns: left world-frame pose perturbation (v,omega), then u.
    da=a*x/h; db=-b*da/a; dd0=np.stack(((da*x+a-2*a*da*d0[:,0])/den,(da*y-1-2*a*da*d0[:,1])/den,db),axis=1)
    P=np.zeros((len(x),3,7)); K=P.copy(); P[:,:,:3]=E
    P[:,:,3:6]=np.cross(E[None,:,:],p[:,None,:]).transpose(0,2,1)
    K[:,:,3:6]=np.cross(E[None,:,:],d[:,None,:]).transpose(0,2,1)
    P[:,:,6]=R[:,0]; K[:,:,6]=dd0@R.T
    return p,d,P,K

def dot(a,b):return np.sum(a*b,axis=-1)
def dotj(a,b):return np.einsum('ni,nij->nj',a,b)
def trace(x,y,R,t,ad=False,events=False):
    x=np.asarray(x);y=np.asarray(y); N=len(x);p,d,P,K=launch(x,y,R,t,ad)
    col=np.zeros((N,3)); J=np.zeros((N,3,7)) if ad else None; weight=np.ones(N);last=np.full(N,-1);active=np.ones(N,bool);path=np.full((N,CAP+1),-1,np.int8)
    ev=np.full((N,CAP+1,3,8),np.nan) if events else None
    for step in range(CAP+1):
        ids=np.flatnonzero(active)
        if not len(ids):break
        pp=p[ids];dd=d[ids];q=pp[:,None,:]-C;B=np.einsum('nki,ni->nk',q,dd); L=np.cross(q,dd[:,None,:]); D=RAD**2-np.sum(L*L,axis=-1)
        ts=-B-np.sqrt(np.maximum(D,0)); ts=np.where((D>0)&(ts>0)&(last[ids,None]!=np.arange(3)),ts,np.inf)
        if events:
            # D gradient: equivalent to B^2-|q|^2+R^2 on unit directions.
            dB=np.einsum('nki,nij->nkj',q,K[ids])+np.einsum('ni,nij->nj',dd,P[ids])[:,None,:]
            dD=2*B[:,:,None]*dB-2*np.einsum('nki,nij->nkj',q,P[ids]); ev[ids,step,:,0]=D;ev[ids,step,:,1:]=dD
        hit=np.argmin(ts,axis=1); near=ts[np.arange(len(ids)),hit]; miss=~np.isfinite(near)
        ii=ids[miss]; dx,dy,dz=d[ii].T
        col[ii]+=weight[ii,None]*np.stack((.1+.45*(1+dz)/2+.25*dx*dx,.1+.55*(1+dz)/2+.2*dy*dy,.2+.7*(1+dz)/2),axis=1)
        if ad:
            J[ii,0]=weight[ii,None]*(.225*K[ii,2]+.5*dx[:,None]*K[ii,0]);J[ii,1]=weight[ii,None]*(.275*K[ii,2]+.4*dy[:,None]*K[ii,1]);J[ii,2]=weight[ii,None]*.35*K[ii,2]
        active[ii]=False;ii=ids[~miss]; jj=hit[~miss];tt=near[~miss];path[ii,step]=jj
        if step==CAP:
            col[ii]+=weight[ii,None]*.5;active[ii]=False;break
        p[ii]+=tt[:,None]*d[ii];n=(p[ii]-C[jj])/RAD[jj,None]
        if ad:
            X=P[ii]+tt[:,None,None]*K[ii]; dt=-dotj(n,X)/dot(n,d[ii])[:,None];P[ii]=X+d[ii,:,None]*dt[:,None,:];dn=P[ii]/RAD[jj,None,None]
            g=dot(n,d[ii]);dg=dotj(n,K[ii])+dotj(d[ii],dn);K[ii]-=2*(g[:,None,None]*dn+n[:,:,None]*dg[:,None,:])
        d[ii]-=2*dot(n,d[ii])[:,None]*n
        col[ii]+=weight[ii,None]*(1-REF[jj,None])*COAT[jj];weight[ii]*=REF[jj];last[ii]=jj;active[ii[REF[jj]==0]]=False
    code=np.sum((path.astype(np.int64)+1)*4**np.arange(CAP+1),axis=1)
    return col,J,code,path,ev

def update(R,t,delta):
    Q=Rotation.from_rotvec(delta[3:]).as_matrix();return Q@R,Q@t+delta[:3]

def image(R,t,w=32,h=24,vertical=8,scan=8,quad=8,ad=True):
    # Scanline root discovery; no guarantee of completeness. Each interval is integrated
    # with endpoint-regularized Gaussian quadrature. Vertical quadrature remains sampled.
    vg,vw=leggauss(vertical); ug,uw=leggauss(quad); z=(ug+1)/2; qz=(1-np.cos(np.pi*z))/2; qw=uw/2*np.pi/2*np.sin(np.pi*z)
    ys=-.9+(np.arange(h)[:,None]+(vg+1)/2)*1.8/h; ys=ys.ravel();ny=len(ys); row=np.arange(ny)//vertical; weights=np.tile(vw/2,h)
    edges=np.linspace(-1.2,1.2,w*scan+1); x=np.tile(edges,ny);y=np.repeat(ys,len(edges)); codes=trace(x,y,R,t)[2].reshape(ny,-1)
    rr,ss=np.where(codes[:,:-1]!=codes[:,1:]); lo=edges[ss].copy();hi=edges[ss+1].copy();left=codes[rr,ss];right=codes[rr,ss+1]; discovered=0
    for _ in range(32):
        mid=(lo+hi)/2; cc=trace(mid,ys[rr],R,t)[2]; L=cc!=left; H=cc!=right;discovered+=int(np.sum(L&H))
        lo,hi,left,right,rr,ss=(np.r_[lo[L],mid[H]],np.r_[mid[L],hi[H]],np.r_[left[L],cc[H]],np.r_[cc[L],right[H]],np.r_[rr[L],rr[H]],np.r_[ss[L],ss[H]])
    root=(lo+hi)/2; yy=ys[rr];rlo=trace(lo,yy,R,t,ad,ad);rhi=trace(hi,yy,R,t,False,False); changed=int(np.sum((rhi[2]!=right)|(rlo[2]!=left))); pix=np.clip(ss//scan,0,w-1); flat=row[rr]*w+pix
    # Integrate boundary term (C_left-C_right) * du_boundary/dpose.
    B=np.zeros((w*h,3,6)); event_hist={};invalid=0
    if ad and len(root):
        pathL=rlo[3];pathR=rhi[3]; k=np.argmax(pathL!=pathR,axis=1); li=pathL[np.arange(len(k)),k];ri=pathR[np.arange(len(k)),k]; dv=rlo[4][np.arange(len(k)),k];allowed=(np.arange(3)[None,:]==li[:,None])|(np.arange(3)[None,:]==ri[:,None]); jj=np.argmin(np.where(allowed,np.abs(dv[:,:,0]),np.inf),axis=1);g=dv[np.arange(len(k)),jj]; ok=np.all(np.isfinite(g),axis=1)&(np.abs(g[:,7])>1e-12)&(np.abs(g[:,0])<1e-6)
        invalid=int(np.sum(~ok)); db=np.zeros((len(k),6));db[ok]=-g[ok,1:7]/g[ok,7,None]
        jump=rlo[0]-rhi[0];np.add.at(B,flat,jump[:,:,None]*db[:,None,:]*weights[rr,None,None]/(2.4/w)); event_hist={str(i):int(np.sum(k==i)) for i in range(CAP+1)}
    # Segment construction by pixel and vertical row; root order follows scan order.
    # merge all pixel endpoints and internal roots sorted by (row,u).
    endpoints=np.linspace(-1.2,1.2,w+1); allrow=np.r_[np.repeat(np.arange(ny),w+1),rr]; allx=np.r_[np.tile(endpoints,ny),root]; order=np.lexsort((allx,allrow));allrow=allrow[order];allx=allx[order];m=allrow[1:]==allrow[:-1];a=allx[:-1][m];b=allx[1:][m];r=allrow[:-1][m]; good=b>a;a=a[good];b=b[good];r=r[good]
    pidx=np.clip(np.floor(((a+b)/2+1.2)*w/2.4).astype(int),0,w-1);idx=row[r]*w+pidx
    xs=(a[:,None]+(b-a)[:,None]*qz).ravel();ys2=np.repeat(ys[r],quad);c,j,code,path,_=trace(xs,ys2,R,t,ad)
    wc=(b-a)[:,None]*qw*weights[r,None]/(2.4/w);I=np.zeros((w*h,3));np.add.at(I,idx,np.sum(c.reshape(-1,quad,3)*wc[:,:,None],axis=1));S=np.zeros_like(B)
    if ad:np.add.at(S,idx,np.sum(j[:,:,:6].reshape(-1,quad,3,6)*wc[:,:,None,None],axis=1))
    mismatch=int(np.sum(np.any(code.reshape(-1,quad)!=code.reshape(-1,quad)[:,:1],axis=1)))
    stats=dict(events=len(root),event_depth=event_hist,invalid_events=invalid,bracket_third_path=changed,additional_transitions=discovered,mixed_quadrature_segments=mismatch,segments=len(a),quadrature_rays=len(xs),multi_bounce_quadrature_rays=int(np.sum(np.sum(path>=0,axis=1)>=2)))
    return I.reshape(h,w,3),(S+B).reshape(h,w,3,6),S.reshape(h,w,3,6),stats

def dense(R,t,w,h,n):
    out=np.empty((h,w,3));paths={};
    x=-1.2+(np.arange(w*n)+.5)*2.4/(w*n)
    for i in range(h):
        y=-.9+(i*n+np.arange(n)+.5)*1.8/(h*n);xx,yy=np.meshgrid(x,y);c,_,code,path,_=trace(xx.ravel(),yy.ravel(),R,t)
        out[i]=c.reshape(n,w,n,3).mean(axis=(0,2));
        for a,b in zip(*np.unique(np.sum(path>=0,axis=1),return_counts=True)):paths[int(a)]=paths.get(int(a),0)+int(b)
    return out,paths
