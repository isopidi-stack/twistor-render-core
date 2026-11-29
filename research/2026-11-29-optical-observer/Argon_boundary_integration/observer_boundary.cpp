// Standalone research port of the 80-bit rational fixed-point observer.
// GMP exact integer endpoints; no production imports or runtime integration.
#include <gmpxx.h>
#include <array>
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <thread>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <algorithm>
#include <queue>
using Z=mpz_class; using Q=mpq_class;
const int BITS=80; const Z S=Z(1)<<BITS;
Q rat(long n,long d=1){Q q(n,d);q.canonicalize();return q;}
Z fl(const Z& a,const Z& b){Z r;mpz_fdiv_q(r.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());return r;}
Z ce(const Z& a,const Z& b){Z r;mpz_cdiv_q(r.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());return r;}
Z root(const Z& n){Z r;mpz_sqrt(r.get_mpz_t(),n.get_mpz_t());return r;}
struct U{const char* why;};
struct I{
 Z lo,hi;
 I()=default;I(Z l,Z h):lo(std::move(l)),hi(std::move(h)){}
 explicit I(const Q& q):lo(fl(q.get_num()*S,q.get_den())),hi(ce(q.get_num()*S,q.get_den())){}
 I operator-()const{return I(-hi,-lo);}
 I sq()const{Z a=lo*lo,b=hi*hi;return I((lo<=0&&hi>=0)?Z(0):fl(std::min(a,b),S),ce(std::max(a,b),S));}
 I sqrt()const{if(lo<0)throw U{"sqrt"};Z a=root(lo*S),n=hi*S,b=root(n);return I(a,b+(b*b!=n));}
};
I operator+(const I&a,const I&b){return I(a.lo+b.lo,a.hi+b.hi);}
I operator-(const I&a,const I&b){return a+(-b);}
I operator*(const I&a,const I&b){std::array<Z,4> z{a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};auto [l,h]=std::minmax_element(z.begin(),z.end());return I(fl(*l,S),ce(*h,S));}
I operator/(const I&a,const I&b){if(b.lo<=0&&b.hi>=0)throw U{"division"};Z l,h;bool first=true;for(const auto& x:{a.lo,a.hi})for(const auto& y:{b.lo,b.hi}){Z n=x*S,d=y;if(d<0){n=-n;d=-d;}Z f=fl(n,d),c=ce(n,d);if(first){l=f;h=c;first=false;}else{l=std::min(l,f);h=std::max(h,c);}}return I(l,h);}
struct AD{I v;std::array<I,2> g{};AD()=default;explicit AD(const Q&q):v(q){} explicit AD(I x):v(std::move(x)){} AD(I x,std::array<I,2> y):v(std::move(x)),g(std::move(y)){} AD operator-()const{return AD(-v,{-g[0],-g[1]});} AD sq()const{I k=I(rat(2))*v;return AD(v.sq(),{k*g[0],k*g[1]});} AD sqrt()const{I a=v.sqrt(),b=I(rat(2))*a;return AD(a,{g[0]/b,g[1]/b});}};
AD operator+(const AD&a,const AD&b){return AD(a.v+b.v,{a.g[0]+b.g[0],a.g[1]+b.g[1]});}
AD operator-(const AD&a,const AD&b){return a+(-b);}
AD operator*(const AD&a,const AD&b){return AD(a.v*b.v,{a.g[0]*b.v+a.v*b.g[0],a.g[1]*b.v+a.v*b.g[1]});}
AD operator/(const AD&a,const AD&b){I d=b.v.sq();return AD(a.v/b.v,{(a.g[0]*b.v-a.v*b.g[0])/d,(a.g[1]*b.v-a.v*b.g[1])/d});}
const I& val(const I&x){return x;}const I& val(const AD&x){return x.v;}
template<class T>T c(const Q&q){return T(q);}template<class T>T k(long n,long d=1){return c<T>(rat(n,d));}
template<class T>using V=std::array<T,3>;
template<class T>T dot(const V<T>&a,const V<T>&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
template<class T>T n2(const V<T>&a){return a[0].sq()+a[1].sq()+a[2].sq();}
template<class T>V<T> cross(const V<T>&a,const V<T>&b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
template<class T>V<T> add(const V<T>&a,const V<T>&b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
using Box=std::array<Q,4>;
struct Sphere{V<Q> center;Q R;V<Q> coat;Q ref;};
const std::array<Sphere,3> scene{{{{rat(-3,8),rat(-1,5),rat(-3,4)},rat(9,20),{rat(3,25),rat(7,20),rat(13,25)},rat(17,20)},{{rat(9,20),rat(1,5),rat(-1)},rat(2,5),{rat(13,20),rat(9,25),rat(1,10)},rat(4,5)},{{rat(0),rat(7,10),rat(-9,5)},rat(9,20),{rat(9,10),rat(7,40),rat(3,25)},rat(0)}}};
struct Event{int step=-1,i=-1;};
struct Force{Event event;bool hit;};
template<class T>struct Probe{Event event;T D;bool found=false;};
template<class T>struct Result{bool ok=false;std::vector<int> path;V<T> rgb;std::string why;Event event;};
template<class T>Result<T> trace(const Box& b,int cap=4,const Force* force=nullptr,Probe<T>* probe=nullptr){Result<T> out;V<Q> known{};Q remaining=rat(1);try{
 I xi(I(b[0]).lo,I(b[1]).hi),yi(I(b[2]).lo,I(b[3]).hi);T x(xi),y(yi);
 if constexpr(std::is_same_v<T,AD>){x.g={I(rat(1)),I(rat(0))};y.g={I(rat(0)),I(rat(1))};}
 T r=x.sq()+y.sq()+k<T>(1,16)-k<T>(1);auto rv=val(r);
 auto endpoint=[](const Z& n){I v(n,n);return -(((v.sq()+I(rat(1,4))).sqrt()+v)/I(rat(2))).sqrt();};
 I av(endpoint(rv.hi).lo,endpoint(rv.lo).hi);T a(av);
 if constexpr(std::is_same_v<T,AD>){I h=(rv.sq()+I(rat(1,4))).sqrt();a.g={av*r.g[0]/(I(rat(2))*h),av*r.g[1]/(I(rat(2))*h)};}
 T beta=k<T>(1,4)/a,den=k<T>(1)+a.sq();V<T> p{x,y,x*k<T>(0)+k<T>(1,4)},d{(a*x+y)/den,(a*y-x)/den,beta},col{};
 int last=-1;V<T> prevL{};T prevS;Q weight=rat(1);
 for(int step=0;step<=cap;++step){struct Hit{T t;int i;V<T>L;T s;};std::vector<Hit> hits;
 for(int i=0;i<3;++i){if(i==last)continue;const auto& o=scene[i];T B;V<T>L;
 if(last<0){V<T> q;for(int j=0;j<3;++j)q[j]=p[j]-c<T>(o.center[j]);B=dot(q,d);L=cross(q,d);}
 else{V<T> shift;for(int j=0;j<3;++j)shift[j]=c<T>(scene[last].center[j]-o.center[j]);B=prevS+dot(d,shift);L=add(prevL,cross(shift,d));}
 if(val(B).lo>=0)continue;T D=c<T>(o.R*o.R)-n2(L);
 if(probe&&probe->event.step==step&&probe->event.i==i){probe->D=D;probe->found=true;return out;}
 bool forced=force&&force->event.step==step&&force->event.i==i;
 if(forced){if(!force->hit)continue;if constexpr(std::is_same_v<T,I>){if(D.hi<0||val(B).hi>=0)throw U{"forced_invalid"};D.lo=std::max(Z(0),D.lo);}else throw std::logic_error("force only I");}
 else{if(val(D).hi<0)continue;if(val(D).lo<=0||val(B).hi>=0){if(val(B).hi<0)out.event={step,i};throw U{"hit_or_miss"};}}
 T s=D.sqrt(),t=-B-s;if(val(t).hi<=0)continue;if(val(t).lo<=0)throw U{"forward"};hits.push_back({t,i,L,s});}
 if(hits.empty()){auto z=d[2]; V<T> sky{k<T>(1,10)+k<T>(9,20)*(k<T>(1)+z)/k<T>(2)+k<T>(1,4)*d[0].sq(),k<T>(1,10)+k<T>(11,20)*(k<T>(1)+z)/k<T>(2)+k<T>(1,5)*d[1].sq(),k<T>(1,5)+k<T>(7,10)*(k<T>(1)+z)/k<T>(2)};for(int j=0;j<3;++j)out.rgb[j]=col[j]+c<T>(weight)*sky[j];out.ok=true;return out;}
 auto hit=*std::min_element(hits.begin(),hits.end(),[](auto& a,auto& b){return val(a.t).lo<val(b.t).lo;});for(auto& h:hits)if(h.i!=hit.i&&val(hit.t).hi>=val(h.t).lo)throw U{"nearest"};if(step==cap)throw U{"bounce_cap"};int i=hit.i;const auto& o=scene[i];out.path.push_back(i);
 for(int j=0;j<3;++j)col[j]=col[j]+c<T>(weight*(1-o.ref)*o.coat[j]);for(int j=0;j<3;++j)known[j]+=weight*(1-o.ref)*o.coat[j];weight*=o.ref;remaining=weight;if(weight==0){out.rgb=col;out.ok=true;return out;}
 T A=k<T>(2)*n2(hit.L)/c<T>(o.R*o.R)-k<T>(1),C=k<T>(2)*hit.s/c<T>(o.R*o.R);auto cr=cross(d,hit.L);for(int j=0;j<3;++j)d[j]=A*d[j]+C*cr[j];prevL=hit.L;prevS=hit.s;last=i;
 } }catch(U& u){out.why=u.why;for(int j=0;j<3;++j)out.rgb[j]=T(I(I(known[j]).lo,I(known[j]+remaining).hi));return out;}throw std::logic_error("trace");}
Z width(const V<I>& v){Z z=0;for(auto& a:v){Z d=a.hi-a.lo;z=std::max(z,d);}return z;}
// Exact area of [-1,1]^2 on the positive side of c+a*u+b*v.
using P2=std::array<Q,2>;
Q half_area(const Q& a,const Q& b,const Q& c0,bool strict){
 if(a==0&&b==0)return Q(strict?c0>0:c0>=0);
 std::vector<P2> poly{{Q(-1),Q(-1)},{Q(1),Q(-1)},{Q(1),Q(1)},{Q(-1),Q(1)}}, out;
 auto f=[&](const P2& p)->Q{return a*p[0]+b*p[1]+c0;};
 for(int i=0;i<4;++i){auto p=poly[i],q=poly[(i+1)%4];Q fp=f(p),fq=f(q);bool ip=fp>=0,iq=fq>=0;if(ip)out.push_back(p);if(ip!=iq){Q t=fp/(fp-fq);out.push_back({p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])});}}
 Q twice=0;for(size_t i=0;i<out.size();++i){auto& p=out[i];auto& q=out[(i+1)%out.size()];twice+=p[0]*q[1]-p[1]*q[0];}Q result=twice/8;if(result<0||result>1)throw std::logic_error("area");return result;
}
struct Boundary{bool valid=false;Q flo,fhi;V<I> rgb;bool both_resolved=false;};
Boundary integrate_boundary(const Box& b,Event e){Boundary ret; if(e.step<0)return ret;
 Probe<AD> p{e};trace<AD>(b,4,nullptr,&p);if(!p.found)return ret;
 Q x=(b[0]+b[1])/2,y=(b[2]+b[3])/2;Probe<I> mid{e};trace<I>({x,x,y,y},4,nullptr,&mid);if(!mid.found)return ret;
 // Center value and midpoint gradient, with interval-gradient remainder.
 Q hx=(b[1]-b[0])/2,hy=(b[3]-b[2])/2;
 Q a=(Q(p.D.g[0].lo+p.D.g[0].hi)/2)*hx,beta=(Q(p.D.g[1].lo+p.D.g[1].hi)/2)*hy;
 Q err=(Q(p.D.g[0].hi-p.D.g[0].lo)/2)*hx+(Q(p.D.g[1].hi-p.D.g[1].lo)/2)*hy;
 Q flo=half_area(a,beta,Q(mid.D.lo)-err,true),fhi=half_area(a,beta,Q(mid.D.hi)+err,false);
 if(flo>fhi)throw std::logic_error("fraction bounds");
 Force yes{e,true},no{e,false};auto r1=trace<I>(b,4,&yes),r0=trace<I>(b,4,&no);
 for(int j=0;j<3;++j){auto v1=r1.rgb[j],v0=r0.rgb[j];v1.lo=std::max(Z(0),v1.lo);v1.hi=std::min(S,v1.hi);v0.lo=std::max(Z(0),v0.lo);v0.hi=std::min(S,v0.hi);
 if(v1.lo>v1.hi||v0.lo>v0.hi)return ret;
 Q l1=flo*v1.lo+(1-flo)*v0.lo,l2=fhi*v1.lo+(1-fhi)*v0.lo,h1=flo*v1.hi+(1-flo)*v0.hi,h2=fhi*v1.hi+(1-fhi)*v0.hi;
 Q l=std::min(l1,l2),h=std::max(h1,h2);ret.rgb[j]=I(fl(l.get_num(),l.get_den()),ce(h.get_num(),h.get_den()));}
 ret.valid=true;ret.flo=flo;ret.fhi=fhi;ret.both_resolved=r1.ok&&r0.ok;return ret;
}
struct Stats{long boundary_trials=0,boundary_valid=0,boundary_both=0,boundary_tightened=0,boundary_accepted=0;long nodes=0,deriv=0,center=0,accepted=0,tightened=0,resolved=0,unknown=0,wide=0;Stats& operator+=(const Stats&s){boundary_trials+=s.boundary_trials;boundary_valid+=s.boundary_valid;boundary_both+=s.boundary_both;boundary_tightened+=s.boundary_tightened;boundary_accepted+=s.boundary_accepted;nodes+=s.nodes;deriv+=s.deriv;center+=s.center;accepted+=s.accepted;tightened+=s.tightened;resolved+=s.resolved;unknown+=s.unknown;wide+=s.wide;return *this;}};
struct Pixel{V<Z> lo{},hi{};long unknown=0;Stats stat;};
struct Cell{Box b;int d;long area;V<I> rgb;bool ok;Z priority;bool integrated=false;};
const Q tolerance=rat(1,25);const Q threshold=tolerance*S;
Cell evaluate(const Box& b,int d,int depth,bool derivative,Stats& st,bool prefix=false,int boundary=0){++st.nodes;auto r=trace<I>(b);Cell cell{b,d,1L<<(2*(depth-d)),{},r.ok,0};if(!r.ok){for(int j=0;j<3;++j)cell.rgb[j]=prefix?r.rgb[j]:I(0,S);if(boundary&&r.event.step>=0&&(boundary==2||d==depth)){++st.boundary_trials;auto br=integrate_boundary(b,r.event);if(br.valid){++st.boundary_valid;if(br.both_resolved)++st.boundary_both;Z old=width(cell.rgb);for(int j=0;j<3;++j){auto& a=cell.rgb[j];a.lo=std::max(a.lo,br.rgb[j].lo);a.hi=std::min(a.hi,br.rgb[j].hi);if(a.lo>a.hi)throw std::logic_error("boundary integral intersection");}if(width(cell.rgb)<old)++st.boundary_tightened;if(Q(width(cell.rgb))<=threshold){cell.integrated=true;++st.boundary_accepted;}}}cell.priority=width(cell.rgb)*cell.area;return cell;}
 for(int j=0;j<3;++j){cell.rgb[j]=I(std::max(Z(0),r.rgb[j].lo),std::min(S,r.rgb[j].hi));if(cell.rgb[j].lo>cell.rgb[j].hi)throw std::logic_error("clip");}
 Z old=width(cell.rgb);if(derivative&&Q(old)>threshold){++st.deriv;auto dr=trace<AD>(b);if(dr.ok&&dr.path==r.path){++st.center;Q x=(b[0]+b[1])/2,y=(b[2]+b[3])/2;auto mid=trace<I>({x,x,y,y});if(mid.ok){for(int j=0;j<3;++j){auto& a=dr.rgb[j];Q e=Q(a.g[0].hi-a.g[0].lo)*(b[1]-b[0])/8+Q(a.g[1].hi-a.g[1].lo)*(b[3]-b[2])/8;Z E=ce(e.get_num(),e.get_den());auto& rr=cell.rgb[j];Z l=mid.rgb[j].lo-E,h=mid.rgb[j].hi+E;rr.lo=std::max({rr.lo,a.v.lo,l,Z(0)});rr.hi=std::min({rr.hi,a.v.hi,h,S});if(rr.lo>rr.hi)throw std::logic_error("intersection");}Z now=width(cell.rgb);if(now<old)++st.tightened;if(Q(now)<=threshold)++st.accepted;}}}
 cell.priority=width(cell.rgb)*cell.area;return cell;}
std::array<Box,4> split(const Box& b){Q x=(b[0]+b[1])/2,y=(b[2]+b[3])/2;return {{{b[0],x,b[2],y},{b[0],x,y,b[3]},{x,b[1],b[2],y},{x,b[1],y,b[3]}}};}
void accumulate(Pixel& p,const Cell& a,int sign){for(int j=0;j<3;++j){p.lo[j]+=sign*a.area*a.rgb[j].lo;p.hi[j]+=sign*a.area*a.rgb[j].hi;}if(!a.ok)p.unknown+=sign*a.area;}
void leaf(Pixel& p,const Cell& a){accumulate(p,a,1);if(a.ok){++p.stat.resolved;if(Q(width(a.rgb))>threshold)++p.stat.wide;}else ++p.stat.unknown;}
void walk(Pixel& p,const Box& b,int d,int depth,bool deriv,bool prefix=false,int boundary=0){auto a=evaluate(b,d,depth,deriv,p.stat,prefix,boundary);if(d==depth||a.integrated||(a.ok&&Q(width(a.rgb))<=threshold)){leaf(p,a);return;}for(auto& child:split(b))walk(p,child,d+1,depth,deriv,prefix,boundary);}
// Best-first per-pixel refinement, stop only when the weighted RGB interval meets target.
Pixel priority(const Box& b,int depth){Pixel p;auto cmp=[](const Cell& a,const Cell& b){return a.priority<b.priority;};std::priority_queue<Cell,std::vector<Cell>,decltype(cmp)> pq(cmp);long n=1L<<(2*depth);auto first=evaluate(b,0,depth,true,p.stat);accumulate(p,first,1);pq.push(first);auto wide=[&](){for(int j=0;j<3;++j)if(Q(p.hi[j]-p.lo[j])>threshold*n)return true;return false;};std::vector<Cell> terminal;while(wide()&&!pq.empty()){auto a=pq.top();pq.pop();if(a.d==depth){terminal.push_back(a);continue;}accumulate(p,a,-1);for(auto& child:split(a.b)){auto c=evaluate(child,a.d+1,depth,true,p.stat);accumulate(p,c,1);pq.push(std::move(c));}}while(!pq.empty()){terminal.push_back(pq.top());pq.pop();}for(auto& a:terminal){if(a.ok){++p.stat.resolved;if(Q(width(a.rgb))>threshold)++p.stat.wide;}else ++p.stat.unknown;}return p;}
// Two-stage depth refinement: retain valid coarse integral bounds, refine only
// pixels whose weighted color interval is wider than tolerance. Intersect bounds.
Pixel selective(const Box& b,int depth){int coarse=std::max(0,depth-2);Pixel p;walk(p,b,0,coarse,true,true);long n=1L<<(2*coarse),factor=1L<<(2*(depth-coarse));bool wide=false;for(int j=0;j<3;++j)if(Q(p.hi[j]-p.lo[j])>threshold*n)wide=true;for(int j=0;j<3;++j){p.lo[j]*=factor;p.hi[j]*=factor;}p.unknown*=factor;if(!wide)return p;Pixel q;walk(q,b,0,depth,true,true);for(int j=0;j<3;++j){q.lo[j]=std::max(q.lo[j],p.lo[j]);q.hi[j]=std::min(q.hi[j],p.hi[j]);if(q.lo[j]>q.hi[j])throw std::logic_error("selective integral bounds");}q.unknown=std::min(q.unknown,p.unknown);q.stat.nodes+=p.stat.nodes;q.stat.deriv+=p.stat.deriv;q.stat.center+=p.stat.center;q.stat.accepted+=p.stat.accepted;q.stat.tightened+=p.stat.tightened;return q;}
int main(int argc,char**argv){if(argc!=7){std::cerr<<"usage: observer W H depth threads jacobian|natural|priority out.csv\n";return 2;}int w=std::stoi(argv[1]),h=std::stoi(argv[2]),depth=std::stoi(argv[3]),threads=std::stoi(argv[4]);std::string mode=argv[5];if(w<1||h<1||w>4096||h>4096||depth<0||depth>8||threads<1||threads>64||(mode!="jacobian"&&mode!="natural"&&mode!="priority"&&mode!="prefix"&&mode!="selective"&&mode!="boundary"&&mode!="boundary_leaf"))return 2;
 auto start=std::chrono::steady_clock::now();std::vector<Pixel> pixels(w*h);std::atomic<int> next{0};std::vector<std::thread> pool;const int tile=64;
 for(int t=0;t<threads;++t)pool.emplace_back([&](){for(;;){int i=next.fetch_add(tile);if(i>=w*h)break;for(int j=i;j<std::min(i+tile,w*h);++j){int ix=j%w,iy=j/w;Q x=rat(-6,5)+rat(12L*ix,5L*w),y=rat(-9,10)+rat(9L*iy,5L*h);Box b{x,x+rat(12,5L*w),y,y+rat(9,5L*h)};if(mode=="priority")pixels[j]=priority(b,depth);else if(mode=="selective")pixels[j]=selective(b,depth);else walk(pixels[j],b,0,depth,mode!="natural",mode=="prefix"||mode=="boundary"||mode=="boundary_leaf",mode=="boundary"?2:mode=="boundary_leaf"?1:0);}}});for(auto& t:pool)t.join();auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();std::ofstream f(argv[6]);if(!f)throw std::runtime_error("output");Stats stat;long unknown=0;for(auto& p:pixels){for(auto& v:p.lo)f<<v<<',';for(auto& v:p.hi)f<<v<<',';f<<p.unknown<<','<<p.stat.nodes<<'\n';stat+=p.stat;unknown+=p.unknown;}std::cout<<"{\"w\":"<<w<<",\"h\":"<<h<<",\"depth\":"<<depth<<",\"threads\":"<<threads<<",\"mode\":\""<<mode<<"\",\"seconds\":"<<elapsed<<",\"nodes\":"<<stat.nodes<<",\"derivative_calls\":"<<stat.deriv<<",\"center_calls\":"<<stat.center<<",\"derivative_accepted\":"<<stat.accepted<<",\"derivative_tightened\":"<<stat.tightened<<",\"resolved_leaves\":"<<stat.resolved<<",\"uncertain_leaves\":"<<stat.unknown<<",\"wide_leaves\":"<<stat.wide<<",\"boundary_trials\":"<<stat.boundary_trials<<",\"boundary_valid\":"<<stat.boundary_valid<<",\"boundary_both\":"<<stat.boundary_both<<",\"boundary_tightened\":"<<stat.boundary_tightened<<",\"boundary_accepted\":"<<stat.boundary_accepted<<",\"unknown_units\":"<<unknown<<"}\n";
}
