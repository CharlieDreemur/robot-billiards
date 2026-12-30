import cv2,cmath,numpy as np

def detect(rgb):
    mask=cv2.inRange(rgb,(110,0,0),(255,255,255))
    groups=[[],[],[]]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        m=cv2.moments(c)
        if m['m00']<200: continue
        x,y=[m[i]/m['m00'] for i in ('m10','m01')]
        i,j=round(y),round(x)
        _,g,b=rgb[i,j]
        # Refine the silhouette centroid with fractional edge weights.
        a=rgb[i-15:i+16,j-15:j+16,0]
        X,Y=np.ogrid[-15:16,-15:16]
        m=(a.astype(float)-14).clip(0,166)
        m[X*X+Y*Y<115]=166
        center=complex(j,i)+(m*(Y+1j*X)).sum()/m.sum()
        groups[0 if b>140 else 1 if g<110 else 2].append(2*center+.14+.19j)
    return groups[0][0],groups[1][0],groups[2]

def unit(v): return v/abs(v)
def dot(v,u): return (v*u.conjugate()).real
def dist(a,b,c):
    v=b-a
    return abs(c-a-v*min(1,max(0,((c-a)/v).real)))

def banks(a,b):
    for n,h in ((1,25),(1,1975),(1j,25),(1j,975)):
        x,y=dot(a,n)-h,dot(b,n)-h
        if x*y<1: continue
        k=a+(b-a)*(.83*x/(.83*x+y))
        k+=n*(h-dot(k,n))
        t=k.imag if n==1 else k.real
        if t>95 and (t<905 or n==1j and 1080<t<1905):
            yield k

P=[complex(x,y) for x in (27,1000,1973) for y in (27,973)]

def risk(a,v,obs):
    cost=0
    for _ in range(3):
        if abs(v)<1:break
        dx,dy=v.real,v.imag
        tx=((1975 if dx>0 else 25)-a.real)/(dx or 1e-8)
        ty=((975 if dy>0 else 25)-a.imag)/(dy or 1e-8)
        f=min(tx,ty,1)
        b=a+v*f
        if f<=0: break
        if any(dist(a,b,e)<55 for e in obs):cost+=.5
        if any(dist(a,b,e)<70 for e in P):return 2
        if f==1:break
        d=complex(-.83*dx,dy) if tx<ty else complex(dx,-.83*dy)
        v=d*(1-f)*abs(d/v)
        a=b
    return cost

def play(rgb,options=None):
    w,r,Y=detect(rgb)
    best=-1e20
    result=None
    def test(p,b=None,k=None,z=None,offset=0):
        nonlocal best,result
        u=unit((b or p)-r)
        g=r-50*u
        A=[w,g]
        B=[r,p] if b is None else [r,b,p]
        L=abs(B[1]-r)
        v2=.00072*L+.12
        if b: v2+=.00104*abs(b-p)
        F=[A,B]
        obs=Y
        penalty=offset
        if z:
            d=unit(g-z)
            c=dot(d,u)
            if c<.3: return
            q=d-.98*c*u
            penalty+=risk(g,q*abs(q)*v2/(.98*c)**2/.00055,Y)
            v2=v2/(.98*c)**2+.00072*abs(g-z)
            F.append([z,g])
            g=z-50*d
            A[1]=g
            u=d
            obs=[e for e in Y if e!=z]
            penalty+=1.45+abs(F[2][0]-F[2][1])*L/130000
        if not (25<g.real<1975 and 25<g.imag<975):return
        if k:A.insert(1,k)
        a=A[-2]
        d=unit(g-a)
        c=dot(d,u)
        if c<.12:return
        v2=v2/(.98*c)**2+.00072*abs(g-a)
        if k:v2=v2*1.4+.00072*abs(k-w)
        speed=min(v2**.5,2.5)
        for path in F:
            for i,j in zip(path,path[1:]):
                if any(dist(i,j,e)<54 for e in obs):
                    penalty+=8
        if k and dist(w,k,r)<54:penalty+=8
        if z and (dist(w,g,r)<54 or dist(r,p,z)<54):penalty+=8
        # Sideways drift of the cue ball after a cut.
        q=d-.98*c*u
        hit=(v2-.00072*abs(g-a))**.5
        penalty+=risk(g,q*abs(q)*hit**2/.00055,obs)
        if b:
            # Avoid a double kiss when the red ball comes back from a rail.
            meet=g+q*(L+abs(g-b)) / c
            if dist(b,p,meet)<95:penalty+=2
        score=c-.30*v2-abs(w-g)*L/(2e6*c)-penalty
        if b:score-=.9+abs(b-p)*abs(w-g)/1.1e6
        if k:score-=2+abs(g-k)*L/2e5
        if score>best or options is not None:
            mode='翻袋' if b else '解球' if k else '借球' if z else '直击'
            aim=A[1]-w
            if not k: aim+=u*(.54*hit*c)
            shot=cmath.phase(aim),speed,mode,F
            if options is not None: options.append((score,shot))
            if score>best: best,result=score,shot
    for p in P:
        test(p)
        for offs in (-14,14):
            test(p+offs*1j*unit(p-r),offset=.28)
        for b in banks(r,p):test(p,b=b)
        g=r-50*unit(p-r)
        for k in banks(w,g):test(p,k=k)
        for z in Y:test(p,z=z)
    if best<-9:
        return cmath.phase(r-w),1.1,'直击',[[w,r]]
    return result
