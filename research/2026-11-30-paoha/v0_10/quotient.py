"""Research-only exact observational quotient / future observer closure."""
from fractions import Fraction as F
from collections import Counter
import random,json,itertools
import sympy as S
from pathlib import Path
N=16

def dot(a,b):return sum(x*y for x,y in zip(a,b))
def pull(row,op):
    dest,w=op
    return tuple(row[j]*v for j,v in zip(dest,w))
class Basis:
    def __init__(self):self.rows={}
    def add(self,r):
        r=list(map(F,r))
        for k,b in sorted(self.rows.items()):
            if r[k]:r=[x-r[k]*y for x,y in zip(r,b)]
        k=next((i for i,x in enumerate(r) if x),None)
        if k is None:return False
        self.rows[k]=tuple(x/r[k] for x in r);return True
    def contains(self,r):
        r=list(map(F,r))
        for k,b in sorted(self.rows.items()):
            if r[k]:r=[x-r[k]*y for x,y in zip(r,b)]
        return not any(r)

def closure(gs,ops):
    B=Basis();front=[];rank=[]
    for g in gs:
        if B.add(g):front.append(g)
    rank.append(len(B.rows))
    while front:
        nxt=[]
        for g in front:
            for op in ops:
                v=pull(g,op)
                if B.add(v):nxt.append(v)
        if not nxt:break
        rank.append(len(B.rows));front=nxt
    return B,rank

def rational_spinor(a,b):
    # Gaussian integer pairs, no complex float operations.
    x,y=a;u,v=b;n=x*x+y*y+u*u+v*v;assert n
    return (F(2*(x*u+y*v),n),F(2*(x*v-y*u),n),F(x*x+y*y-u*u-v*v,n))
def mul(a,b):return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
def proj(p,d):return tuple(x-dot(p,d)*y for x,y in zip(p,d))

def main():
    rng=random.Random(1010);counts=Counter();rows=[]
    ones=(1,)*N;refl0=(tuple(-i%N for i in range(N)),ones);refl3=(tuple((3-i)%N for i in range(N)),ones)
    mask5=(tuple(range(N)),tuple(int(i<5) for i in range(N)))
    maskperiod=(tuple(range(N)),tuple(int(i%4<2) for i in range(N)))
    sector=tuple(int(i<5) for i in range(N))
    cases=[('mass_lossless',[ones],[refl0,refl3]),('mass_periodic_gate',[ones],[refl0,refl3,maskperiod]),('mass_five_bin_gate',[ones],[refl0,refl3,mask5]),('directional_lossless',[sector],[refl0,refl3])]
    for name,gs,ops in cases:
        B,ranks=closure(gs,ops);M=S.Matrix(list(B.rows.values()));rank=len(B.rows);assert M.rank()==rank;counts['rank']=counts['rank']+1
        for b in B.rows.values():
            for op in ops:assert B.contains(pull(b,op));counts['closure']+=1
        ns=M.nullspace();assert len(ns)==N-rank
        # Positive distributions with identical total mass (for tested nonzero nullspaces mass belongs to closure).
        pairs=0;future=0
        for h in ns:
            h=tuple(F(v) for v in h);assert all(dot(b,h)==0 for b in B.rows.values())
            if sum(h)!=0:continue
            eps=F(1,2*N)/max(map(abs,h));p=tuple(F(1,N)+eps*x for x in h);q=tuple(F(1,N)-eps*x for x in h)
            assert min(p+q)>=0 and sum(p)==sum(q)==1;pairs+=1
            for _ in range(32):
                g=rng.choice(gs)
                for k in range(rng.randrange(1,18)):g=pull(g,rng.choice(ops))
                assert dot(g,p)==dot(g,q);counts['future_equivalence']+=1;future+=1
        rows.append({'case':name,'closure_ranks_by_depth':ranks,'rank':rank,'nullity':N-rank,'positive_equivalent_pairs':pairs,'future_word_checks':future})
    # Current mass alone cannot distinguish two admissible distributions; a later physical angular gate can.
    p=tuple(F(int(i==0)) for i in range(N));q=tuple(F(int(i==6)) for i in range(N));assert dot(ones,p)==dot(ones,q)==1
    assert dot(pull(ones,mask5),p)==1 and dot(pull(ones,mask5),q)==0;counts['gate_witness']+=1
    # Exact nonlinear reflection reveals arbitrarily high finite moments.
    x=S.symbols('x');leg=[]
    for k in range(1,9):
        L=S.legendre(2*k,x);g=(x*x/2-1)**k # launch y=x/2, outgoing d_x=2y²-1
        for j in range(2*k):assert S.integrate(S.expand(x**j*L),(x,-1,1))==0;counts['hidden_moments']+=1
        delta=S.integrate(S.expand(g*L),(x,-1,1));assert delta>0
        expected=2**(-k)*S.Rational(2)**(2*k+1)*S.factorial(2*k)**2/S.factorial(4*k+1)
        # exact expected expression, not binary float
        expected=S.Rational(1,2**k)*S.Rational(2)**(2*k+1)*S.factorial(2*k)**2/S.factorial(4*k+1)
        assert delta==expected;counts['revealed_moment']+=1
        leg.append({'k':k,'same_degrees_through':2*k-1,'outgoing_moment_difference':str(delta),'float':float(delta)})
    # Exact true projective gauge and along-line gauge for the oriented-line representation.
    for _ in range(256):
        while True:
            a,b,c=[tuple(rng.randrange(-16,17) for _ in range(2)) for _ in range(3)]
            if a!=(0,0) or b!=(0,0):
                if c!=(0,0):break
        d=rational_spinor(a,b);assert d==rational_spinor(mul(a,c),mul(b,c)) and dot(d,d)==1;counts['projective_gauge']+=1
        p=tuple(F(rng.randrange(-20,21),7) for _ in range(3));t=F(rng.randrange(-20,21),3);p2=tuple(x+t*y for x,y in zip(p,d))
        assert proj(p,d)==proj(p2,d) and dot(proj(p,d),d)==0;counts['line_gauge']+=1
    # Finite Neumann Laplacian: connected grid, exact range = zero-sum subspace.
    n=4;m=n*n;L=S.zeros(m,m)
    for i in range(m):
        for j in range(i+1,m):
            if abs(i//n-j//n)+abs(i%n-j%n)==1:L[i,i]+=1;L[j,j]+=1;L[i,j]-=1;L[j,i]-=1
    assert L.rank()==m-1 and L*S.ones(m,1)==S.zeros(m,1);counts['laplace_rank']+=1
    inv=L[:m-1,:m-1].inv()
    for _ in range(128):
        h=[S.Rational(rng.randrange(-10,11),64) for _ in range(m-1)];h.append(-sum(h));h=S.Matrix(h)
        u=(inv*h[:m-1,0]).col_join(S.zeros(1,1));assert L*u==h and sum(h)==0;counts['neumann_potential']+=1
        f=S.ones(m,1)/2;scale=S.Rational(1,4)/max(abs(z) for z in h) if any(h) else 1
        f2=f+scale*h;assert all(0<=z<=1 for z in f2) and sum(f)==sum(f2);counts['positive_gauge_pair']+=1
    out={'checks':dict(counts),'total':sum(counts.values()),'finite_closure':rows,'reflection_moment_witnesses':leg,'neumann_grid_rank':m-1,'gate_witness':{'before':[1,1],'after':[1,0]}}
    Path('QUOTIENT_RESULTS.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
