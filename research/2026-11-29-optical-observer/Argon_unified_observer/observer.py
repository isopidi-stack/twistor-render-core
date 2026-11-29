"""Standalone bounded RGB observer: Robinson launch, disjoint spheres, specular paths.
No production imports. Fixed-point interval arithmetic; all scene constants rational.
"""
import math, json, time, argparse, collections, random
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from interval_reference import I, Uncertain
Q=1<<80
cv=lambda v:I.rational(v,Q)
box=lambda a,b:I(cv(a).lo,cv(b).hi,Q)
Z=F(1,4)
# (center, radius, coating RGB, scalar reflectivity). Zero = opaque constant radiance.
SCENE=[((F(-3,8),F(-1,5),F(-3,4)),F(9,20),(F(3,25),F(7,20),F(13,25)),F(17,20)),
       ((F(9,20),F(1,5),F(-1,1)),F(2,5),(F(13,20),F(9,25),F(1,10)),F(4,5)),
       ((F(0),F(7,10),F(-9,5)),F(9,20),(F(9,10),F(7,40),F(3,25)),F(0))]
for i,(c,r,_,_) in enumerate(SCENE):
 assert c[2]+r<Z
 for d,s,_,_ in SCENE[:i]:assert sum((a-b)**2 for a,b in zip(c,d))>(r+s)**2

def val(x):return x.v if isinstance(x,AD) else x
class AD:
 __slots__=('v','g')
 def __init__(self,v,g=None):self.v=v if isinstance(v,I) else cv(v);self.g=g if g is not None else (cv(0),cv(0))
 def cast(self,b):return b if isinstance(b,AD) else AD(b)
 def __add__(self,b):
  b=self.cast(b);return AD(self.v+b.v,tuple(x+y for x,y in zip(self.g,b.g)))
 __radd__=__add__
 def __neg__(self):return AD(-self.v,tuple(-x for x in self.g))
 def __sub__(self,b):return self+-self.cast(b)
 def __rsub__(self,b):return self.cast(b)+-self
 def __mul__(self,b):
  b=self.cast(b);return AD(self.v*b.v,tuple(x*b.v+self.v*y for x,y in zip(self.g,b.g)))
 __rmul__=__mul__
 def __truediv__(self,b):
  b=self.cast(b);return AD(self.v/b.v,tuple((x*b.v-self.v*y)/b.v.sq() for x,y in zip(self.g,b.g)))
 def __rtruediv__(self,b):return self.cast(b)/self
 def sq(self):return AD(self.v.sq(),tuple(2*self.v*x for x in self.g))
 def sqrt(self):
  v=self.v.sqrt();return AD(v,tuple(x/(2*v) for x in self.g))

def dot(a,b):return sum(x*y for x,y in zip(a,b))
def norm2(a):return sum(x.sq() for x in a)
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def clip(x):return I(max(0,x.lo),min(Q,x.hi),Q)
def maxabs(x):return max(abs(x.lo),abs(x.hi))/Q

def launch(x,y):
 r=x.sq()+y.sq()+Z*Z-1;rv=val(r)
 def endpoint(k):
  v=I(k,k,Q);return -(((v.sq()+F(1,4)).sqrt()+v)/2).sqrt()
 av=I(endpoint(rv.hi).lo,endpoint(rv.lo).hi,Q)
 if isinstance(r,AD):
  h=(rv.sq()+F(1,4)).sqrt();a=AD(av,tuple(av*g/(2*h) for g in r.g))
 else:a=av
 b=F(1,4)/a if isinstance(a,AD) else cv(F(1,4))/a
 den=1+a.sq();return (x,y,x*0+Z),((a*x+y)/den,(a*y-x)/den,b),a,b

def env(d):
 x,y,z=d
 # bounded smooth procedural environment (not physical radiometry)
 return (F(1,10)+F(9,20)*(1+z)/2+F(1,4)*x.sq(),
         F(1,10)+F(11,20)*(1+z)/2+F(1,5)*y.sq(),
         F(1,5)+F(7,10)*(1+z)/2)

def trace(bounds,ad=False,cap=4):
 a,b,c,e=bounds;x=box(a,b);y=box(c,e)
 if ad:x=AD(x,(cv(1),cv(0)));y=AD(y,(cv(0),cv(1)))
 st=[];first=None;stability=[]
 try:
  p,d,w0,beta=launch(x,y);last=-1;prevL=None;prevS=None;col=tuple(x*0 for _ in range(3));weight=F(1)
  for step in range(cap+1):
   candidates=[]
   for i,(center,R,_,_) in enumerate(SCENE):
    if i==last:continue # disjoint spheres, previous convex surface strictly outward
    if last<0:
     q=tuple(v-c for v,c in zip(p,center));B=dot(q,d);L=cross(q,d)
    else:
     shift=tuple(v-c for v,c in zip(SCENE[last][0],center));B=prevS+dot(d,shift);L=tuple(v+u for v,u in zip(prevL,cross(shift,d)))
    if val(B).lo>=0:continue
    D=R*R-norm2(L);dv=val(D)
    if dv.hi<0:continue
    if dv.lo<=0 or val(B).hi>=0:raise Uncertain('hit_or_miss')
    S=D.sqrt();t=-B-S
    if val(t).hi<=0:continue
    if val(t).lo<=0:raise Uncertain('forward')
    candidates.append((t,i,L,S))
   if not candidates:
    rgb=tuple(u+weight*v for u,v in zip(col,env(d)))
    return 'resolved',st,rgb,first,stability,None
   t,i,L,S=min(candidates,key=lambda k:val(k[0]).lo)
   if any(val(t).hi>=val(u).lo for u,j,_,_ in candidates if j!=i):raise Uncertain('nearest')
   if step==cap:raise Uncertain('bounce_cap')
   center,R,coat,ref=SCENE[i];st.append(i)
   if first is None:first=(w0+t,beta) # persistent initial algebraic root translated, no reconstruction
   col=tuple(u+weight*(1-ref)*v for u,v in zip(col,coat));weight*=ref
   if not ref:return 'resolved',st,col,first,stability,None
   A=2*norm2(L)/(R*R)-1;C=2*S/(R*R)
   d=tuple(A*v+C*u for v,u in zip(d,cross(d,L)))
   # The exact outward dot product is S/R>0; L is unchanged by reflection.
   prevL,prevS=L,S
   if ad:stability.append(max(sum(maxabs(z) for z in u.g) for u in d))
   last=i
 except Uncertain as exc:return 'uncertain',st,None,first,stability,str(exc)
 raise AssertionError('unreachable')

def width(rgb):return max(v.hi-v.lo for v in rgb)
def avg_bound(bounds,rgb):
 # For a rectangular footprint, integrate the affine term exactly: its mean is zero.
 # Choose each slope as midpoint of the interval Jacobian component. Bound the
 # remainder using the derivative radius times E|coordinate-center|=halfwidth/2.
 a,b,c,d=bounds;mid=((a+b)/2,(a+b)/2,(c+d)/2,(c+d)/2)
 s,_,center,_,_,_=trace(mid)
 if s!='resolved':return None
 out=[]
 for r,v in zip(rgb,center):
  err=sum(F(g.hi-g.lo,2)*h/4 for g,h in zip(r.g,(b-a,d-c))) # units Q: radius * width/4
  E=-((-err.numerator)//err.denominator)
  low=max(r.v.lo,v.lo-E,0);high=min(r.v.hi,v.hi+E,Q)
  assert low<=high
  out.append(I(low,high,Q))
 return out

def render(w,h,depth,tol,derivative):
 hist=collections.Counter();reasons=collections.Counter();counts=np.zeros((h,w),np.int32);unknown=np.zeros((h,w),np.int32);max_stability=np.zeros((h,w));lo=np.zeros((h,w,3));hi=lo.copy();ids=np.zeros((h,w),np.int16);n=4**depth;exact=[];certs=[];start=time.perf_counter()
 for iy in range(h):
  for ix in range(w):
   x0=F(-6,5)+F(12,5)*ix/w;x1=x0+F(12,5)/w;y0=F(-9,10)+F(9,5)*iy/h;y1=y0+F(9,5)/h
   L=[0]*3;H=[0]*3;area_unknown=0;paths=collections.Counter()
   def walk(b,d):
    nonlocal area_unknown
    hist['nodes']+=1;counts[iy,ix]+=1;area=4**(depth-d);s,st,rgb,root,_,reason=trace(b)
    if s=='resolved':
     R=[clip(v) for v in rgb];hist['resolved_value_calls']+=1
     if width(R)>tol*Q and derivative:
      hist['derivative_calls']+=1;ss,tt,rr,_,stab,_=trace(b,True)
      if ss=='resolved' and tt==st:
       max_stability[iy,ix]=max(max_stability[iy,ix],*stab,0)
       hist['center_calls']+=1;T=avg_bound(b,rr)
       if T is not None:
        old=width(R);R=[I(max(u.lo,v.lo),min(u.hi,v.hi),Q) for u,v in zip(R,T)];assert all(v.lo<=v.hi for v in R)
        if width(R)<old:hist['derivative_tightened']+=1
        if old>tol*Q and width(R)<=tol*Q:hist['derivative_accepted']+=1
     if width(R)<=tol*Q or d==depth:
      hist['resolved_leaves']+=1;hist['resolved_area_units']+=area;paths[tuple(st)]+=area
      if width(R)>tol*Q:hist['wide_resolved_leaves']+=1
      for j,v in enumerate(R):L[j]+=area*v.lo;H[j]+=area*v.hi
      if len(st)>=2:hist['multi_hit_area_units']+=area
      if st:hist['hit_area_units']+=area
      certs.append((b,tuple(st),[(v.lo,v.hi) for v in R],width(R)<=tol*Q))
      return
    elif d==depth:
     hist['uncertain_leaves']+=1;area_unknown+=area;reasons[reason]+=1
     for j in range(3):H[j]+=area*Q
     return
    a,b1,c,d1=b;m=(a+b1)/2;k=(c+d1)/2
    for l,r in ((a,m),(m,b1)):
     for u,v in ((c,k),(k,d1)):walk((l,r,u,v),d+1)
   walk((x0,x1,y0,y1),0);unknown[iy,ix]=area_unknown
   assert sum(paths.values())+area_unknown==n
   if paths:ids[iy,ix]=max(paths,key=paths.get)[0]+1 if max(paths,key=paths.get) else 0
   for j in range(3):
    assert 0<=L[j]<=H[j]<=n*Q;lo[iy,ix,j]=L[j]/(n*Q);hi[iy,ix,j]=H[j]/(n*Q)
   exact.append([L,H,area_unknown])
  if iy%8==7:print('row',iy+1,'of',h,'derivative',derivative,'nodes',hist['nodes'],'seconds',round(time.perf_counter()-start,2),flush=True)
 elapsed=time.perf_counter()-start;hist=dict(hist);hist.update({'seconds':elapsed,'unresolved_area_fraction':float(unknown.sum()/(w*h*n)),'mean_channel_width':float((hi-lo).mean()),'max_channel_width':float((hi-lo).max()),'pixels_all_width_le_tol':int(np.all(hi-lo<=float(tol),axis=2).sum()),'max_stability_upper':float(max_stability.max()),'reason_counts':dict(reasons),'certified_leaves':len(certs)})
 return dict(lo=lo,hi=hi,counts=counts,unknown=unknown,stability=max_stability,ids=ids,exact=exact,stats=dict(hist),certs=certs)

# independent vectorized binary64 reference: quadratic discriminant and direct Cartesian reflection.
def dense(w,h,n,cap=4):
 out=np.empty((h,w,3));multi=0;paths=collections.Counter();unresolved=0;start=time.perf_counter()
 xx=-1.2+2.4*(np.arange(w*n)+.5)/(w*n)
 for iy in range(h):
  yy=-.9+1.8*(iy*n+np.arange(n)+.5)/(h*n);x,y=np.meshgrid(xx,yy);x=x.ravel();y=y.ravel();m=x.size
  p=np.column_stack([x,y,np.full(m,.25)]);root=-np.sqrt((.25+1j)**2+x*x+y*y);a=root.real;den=1+a*a;d=np.column_stack([(a*x+y)/den,(a*y-x)/den,root.imag]);rgb=np.zeros((m,3));weight=np.ones(m);last=np.full(m,-1);active=np.ones(m,bool);bounce=np.zeros(m,int)
  for step in range(cap+1):
   ts=[]
   for i,(c,R,_,_) in enumerate(SCENE):
    q=p-np.array(c,float);A=np.sum(d*d,axis=1);B=np.sum(q*d,axis=1);D=B*B-A*(np.sum(q*q,axis=1)-float(R)**2);t=(-B-np.sqrt(np.maximum(0,D)))/A;ts.append(np.where((D>0)&(t>0)&(last!=i)&active,t,np.inf))
   ts=np.array(ts);hit=np.argmin(ts,axis=0);t=np.min(ts,axis=0);miss=active&~np.isfinite(t);dx,dy,dz=d[miss].T
   sky=np.column_stack([.1+.45*(1+dz)/2+.25*dx*dx,.1+.55*(1+dz)/2+.2*dy*dy,.2+.7*(1+dz)/2]);rgb[miss]+=weight[miss,None]*sky;active[miss]=False
   if step==cap:unresolved+=int(active.sum());rgb[active]+=weight[active,None]*.5;break
   for i,(c,R,col,r) in enumerate(SCENE):
    ix=active&(hit==i);bounce[ix]+=1;p[ix]+=t[ix,None]*d[ix];rgb[ix]+=weight[ix,None]*(1-float(r))*np.array(col,float);weight[ix]*=float(r);last[ix]=i
    if not r:active[ix]=False;continue
    normal=(p[ix]-np.array(c,float))/float(R);d[ix]-=2*np.sum(d[ix]*normal,axis=1)[:,None]*normal
  multi+=int((bounce>=2).sum());paths.update(bounce.tolist());grid=rgb.reshape(n,w,n,3).transpose(1,0,2,3).reshape(w,n*n,3)
  out[iy]=[[math.fsum(grid[k,:,j])/(n*n) for j in range(3)] for k in range(w)]
 return out,dict(seconds=time.perf_counter()-start,samples=w*h*n*n,multi_hit_samples=multi,bounce_histogram=dict(paths),cap_samples=unresolved)

def main():
 p=argparse.ArgumentParser();p.add_argument('--w',type=int,default=64);p.add_argument('--h',type=int,default=48);p.add_argument('--depth',type=int,default=3);p.add_argument('--tol',default='1/25');p.add_argument('--spp-side',type=int,default=32);p.add_argument('--name',default='final');p.add_argument('--both',action='store_true');a=p.parse_args();w,h,D=a.w,a.h,a.depth;tol=F(a.tol)
 configs=[True,False] if a.both else [True];results={};arrays={};allcerts=None
 for use in configs:
  name='jacobian' if use else 'natural';r=render(w,h,D,tol,use);results[name]=r['stats'];print(name,r['stats'],flush=True)
  for k in ['lo','hi','counts','unknown','stability','ids']:arrays[name+'_'+k]=r[k]
  Path(a.name+'_'+name+'_exact.json').write_text(json.dumps(r['exact']))
  if use:allcerts=r['certs']
 ref,stats=dense(w,h,a.spp_side);arrays['dense']=ref;results['dense']=stats
 for name in ['jacobian','natural'] if a.both else ['jacobian']:
  lo=arrays[name+'_lo'];hi=arrays[name+'_hi'];mid=(lo+hi)/2;err=abs(mid-ref);results[name].update(dense_components_inside=int(((ref>=lo-1e-14)&(ref<=hi+1e-14)).sum()),dense_components=int(ref.size),mean_abs_rgb_difference=float(err.mean()),max_abs_rgb_difference=float(err.max()),mean_midpoint_bound=float((hi-lo).mean()/2),max_midpoint_bound=float((hi-lo).max()/2))
 np.savez_compressed(a.name+'.npz',**arrays)
 # Keep reproducible selected leaf records, including multi-bounce ones.
 rng=random.Random(529);multi=[c for c in allcerts if len(c[1])>=2];picked=rng.sample(allcerts,min(160,len(allcerts)))+rng.sample(multi,min(80,len(multi)))
 Path(a.name+'_leaf_samples.json').write_text(json.dumps([[[str(x) for x in b],list(st),v,ok] for b,st,v,ok in picked]))
 results.update(width=w,height=h,depth=D,tolerance=str(tol),interval_bits=80,scene=[[[str(x) for x in c],str(r),[str(x) for x in col],str(t)] for c,r,col,t in SCENE]);Path(a.name+'_results.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
