"""PAOHA v0.8: shared-prefix correction + observation-driven refinement."""
from observer import *
import observer as O

def decode(a):return P.P({int(k):v for k,v in a['coefficients'].items()},a['error'])
class Enhanced(Model):
    def __init__(self,c):
        super().__init__(c);self.before=self.obs.copy()
        if self.label!=1:
            ri=iv.I(c.r0,c.r1);ti=iv.I(c.t0,c.t1);y,z=B.xy(c.w,ri,ti)
            di,L,l2,D=geom(y,z,True);D=iv.I(max(0,D.l),min(iv.I(R*R).h,max(0,D.h)),True)
            assert D.l<=D.h
            # d2-d1 = -2D/R² d1 + 2 sqrt(D)/R² (d1 x L), tends to zero at grazing.
            delta=(-2*D*di[1]+2*D.sqrt()*P.cross(di,L)[1])/(R*R)
            de=inter(ends(delta),(-2,2));self.delta=de
            v1=self.bound1;v2=self.bound2;yi=ends(2*y)
            base=[mul((self.mass,self.mass),v) for v in v1+[mul(v1[0],yi)]]
            if 'prefix_d' in self.models:
                rr=P.var(0,(c.r0+c.r1)/2,(c.r1-c.r0)/2);tt=P.var(1,(c.t0+c.t1)/2,(c.t1-c.t0)/2);yp,_=B.xy(c.w,rr,tt)
                d=[decode(a) for a in self.models['prefix_d']];v=values(d,1)
                base=[inter(x,integral(p,c)) for x,p in zip(base,v+[v[0]*2*yp])]
            delta2=mul(de,plus(v1[1],v2[1]));deltaC=plus((F(2,5),F(2,5)),mul(de,(F(1,8),F(1,8))))
            for i,cor in enumerate([deltaC,de,delta2,mul(deltaC,yi)],1):
                self.obs[i]=inter(self.obs[i],plus(base[i-1],mul(self.hit,cor)))
        # Exact relation holds across every branch and every cell.
        color=plus((F(3,10)*self.mass,)*2,plus(mul(self.hit,(F(2,5),)*2),mul(self.obs[2],(F(1,8),)*2)))
        self.obs[1]=inter(self.obs[1],color)
class ECache(Cache):
    def get(self,c):
        if c not in self.models:self.models[c]=Enhanced(c)
        return self.models[c]

def snap(a):
    r=a.snapshot();r['before_correction_widths']=[float(sum(width(m.before[i]) for m in a.leaves.values())) for i in range(len(NAMES))];return r

def run():
    t=time.perf_counter();out={'names':NAMES,'uniform':[],'adaptive':{},'persistent':[]}
    cache=ECache();u=Observer(cache)
    for depth in range(1,5):
        st=time.perf_counter();u.uniform();r=snap(u);r['seconds']=time.perf_counter()-st;out['uniform'].append(r);print('uniform',depth,r['leaves'],r['widths'],r['seconds'],flush=True)
    for i in (0,1,3,4):
        a=Observer(cache);out['adaptive'][NAMES[i]]=[]
        for budget in (256,1024):
            st=time.perf_counter();a.refine(i,budget);r=snap(a);r['seconds']=time.perf_counter()-st;out['adaptive'][NAMES[i]].append(r);print('adaptive',NAMES[i],budget,r['widths'],r['seconds'],flush=True)
    # Fresh model cache, root bracket cache reused from previous experiments.
    a=Observer(ECache())
    for i,b in ((0,256),(1,512),(3,768),(4,1024)):
        st=time.perf_counter();before=len(a.cache.models);a.refine(i,b);r=snap(a);r.update({'target':NAMES[i],'seconds':time.perf_counter()-st,'new_models':len(a.cache.models)-before});out['persistent'].append(r);print('persistent',r['target'],b,r['widths'],r['new_models'],flush=True)
    rows=[]
    for c,m in a.leaves.items():rows.append({'cell':vars(c),'label':m.label,'area':m.mass,'hit_mass':m.hit,'models':m.models,'observations':m.obs,'range1':m.bound1,'range2':m.bound2,'delta':getattr(m,'delta',None)})
    out['elapsed']=time.perf_counter()-t;out['total_cached_models']=len(cache.models);out['persistent_cached_models']=len(a.cache.models);out['root_cache']=str(root.cache_info());json.dump(pack(out),open('RESULTS.json','w'),indent=2);json.dump(pack(rows),open('PERSISTENT_GENERATOR.json','w'),separators=(',',':'))
if __name__=='__main__':run()
