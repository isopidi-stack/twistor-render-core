"""Exact CP1 direction-sphere harmonic blocks, fixed planar reflection and angular gate."""
import sympy as S
from pathlib import Path
from collections import Counter
import json,time
x,y,z=S.symbols('x y z');xyz=(x,y,z)
def mons(l):return [(i,j,l-i-j) for i in range(l+1) for j in range(l-i+1)]
def mon(a):return S.prod(t**i for t,i in zip(xyz,a))
def coeff(p,ms):
    p=S.Poly(p,*xyz);return S.Matrix([p.coeff_monomial(mon(m)) for m in ms])
def moment(a):
    if any(i%2 for i in a):return S.Integer(0)
    return S.prod(S.factorial2(i-1) for i in a)/S.factorial2(sum(a)+1)
def main():
    start=time.perf_counter();counts=Counter();rows=[];normals=[(1,0,0),(0,0,1),(1,2,3),(2,-1,4),(-3,2,1)]
    Rs=[S.eye(3)-2*S.Matrix(n)*S.Matrix(n).T/sum(a*a for a in n) for n in normals]
    for R in Rs:assert R.T*R==S.eye(3) and R*R==S.eye(3) and R.det()==-1;counts['reflection_matrix']+=1
    for l in range(5):
        ms=mons(l);lap=S.Matrix.hstack(*(coeff(sum(S.diff(mon(m),a,2) for a in xyz),mons(l-2)) for m in ms)) if l>=2 else S.zeros(0,len(ms))
        B=S.Matrix.hstack(*lap.nullspace());assert B.cols==2*l+1;counts['harmonic_dimension']+=1
        H=[sum(B[i,j]*mon(m) for i,m in enumerate(ms)) for j in range(B.cols)]
        G=S.Matrix(len(ms),len(ms),lambda i,j:moment(tuple(a+b for a,b in zip(ms[i],ms[j]))));G=B.T*G*B
        piv=(B.T).rref()[1];L=B[list(piv),:].inv();blocks=[]
        for R in Rs:
            Rxyz=R*S.Matrix(xyz);sub=dict(zip(xyz,Rxyz));C=S.Matrix.hstack(*(coeff(p.subs(sub,simultaneous=True).expand(),ms) for p in H));M=L*C[list(piv),:]
            assert B*M==C;counts['harmonic_block']+=1
            assert M.T*G*M==G and M*M==S.eye(B.cols);counts['block_isometry_and_involution']+=1
            blocks.append(M)
        # composition with a second reflection, direct pullback order for polynomials
        R=Rs[1]*Rs[2];C=S.Matrix.hstack(*(coeff(p.subs(dict(zip(xyz,R*S.Matrix(xyz))),simultaneous=True).expand(),ms) for p in H));assert B*blocks[2]*blocks[1]==C;counts['ordered_composition']+=1
        rows.append({'degree':l,'dimension':B.cols,'reflection_blocks':len(Rs)})
    # Direction-dependent passive attenuation: normalized spherical measure has z uniform on [-1,1].
    # Repeated gates generate ((1+z)/2)^n; their leading Legendre components are nonzero.
    gates=[]
    for n in range(1,13):
        g=((1+z)/2)**n;pn=S.legendre(n,z);a=S.integrate(S.expand(g*pn),(z,-1,1))/2
        assert a==S.factorial(n)**2/S.factorial(2*n+1) and a>0;counts['new_gate_harmonic']+=1
        gates.append({'gate_count':n,'degree':n,'normalized_overlap':str(a)})
    out={'checks':dict(counts),'total':sum(counts.values()),'blocks':rows,'gating_witnesses':gates,'seconds':time.perf_counter()-start}
    Path('SPHERICAL_RESULTS.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
