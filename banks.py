"""One-cushion banks for the object ball, in image-plane table coordinates."""
from cmath import phase, rect
from math import sqrt, hypot

from policy import dist, dot, unit

# Centers of the playable opening between the rounded jaws.
MOUTHS = (39+39j, 39+961j, 1961+39j, 1961+961j, 1000-10j, 1000+1010j)
# Normal points from cushion to table, h is its signed contact coordinate.
WALLS = ((1,25),(-1,-1975),(1j,25),(-1j,-975))


def _aim(a,b,z,exit_speed):
    """Distances from red and pocket to the rail, and lateral offset (m).

    Solve for incidence and speed jointly. The rail first reflects linear
    velocity. The old spin curves the trajectory until rolling resumes.
    """
    slope=z/(a+3.1*b)
    energy=(.168*b+.05)/(.128+.875*slope*slope/(1+slope*slope))
    for _ in range(10):
        n=1/hypot(1,slope)
        t=slope*n
        L=a/n
        k=min(1.,2.5*(sqrt(1+2.74*L/energy)-1))
        normal=.565-.25*k
        tangent=.695+.28*k
        factor=hypot(n*normal,t*tangent)
        dt=.208*hypot((.8+.92*k)*n,(.97-k)*t)
        advance=dt*n*(.80+normal)*.5*energy
        offset=dt*t*(.97+tangent)*.5*energy
        # Estimate the remaining rolling distance to the pocket.
        rest=max(0,b-advance)*factor/(n*normal)
        energy=.5*(energy+(.168*rest+exit_speed**2)/factor**2)
        ratio=tangent/normal
        if b>advance:
            slope=z/(a+ratio*(b-advance)+offset/max(slope,1e-10))
        else:
            slope=z/(a+b*(1.21+.52*b/advance))
    red=sqrt(min(energy+2.74*L,(energy+.168*L)/.54))
    # Compensation for transferred backspin and tangential cushion drag.
    slope*=1.02 if k>=1 else 1.108
    return slope, red, k, advance


def banks(w,r,ys):
    """Yield score, image angle, desired cue-ball speed (m/s), path, aim point."""
    spares=[]
    found=False
    for n,h in WALLS:
        a=dot(r,n)-h
        for pocket in MOUTHS:
            b=dot(pocket,n)-h
            if b<120:
                continue
            delta=dot(pocket-r,1j*n)
            for exit_speed in (.19,.25,.155,.31):
                slope, red, k, advance=_aim(.0006*a,.0006*b,.0006*abs(delta),exit_speed)
                bounce=r+a*n*(-1+1j*(slope if delta>0 else -slope))
                x=bounce.imag if n in (1,-1) else bounce.real
                if not (95<x<905 or n in (1j,-1j) and 1095<x<1905):
                    continue
                u=unit(bounce-r)
                ghost=r-50*u
                d=unit(ghost-w)
                c=dot(d,u)
                if c<.36:
                    continue
                hit=red/(.919*c)
                q=(u/d).imag
                turn=q*(.022*hit-.020+.008*(c-.7))
                ghost=r-50*rect(1,-turn)*u
                if not (26<ghost.real<1974 and 26<ghost.imag<974):
                    continue
                gap=abs(ghost-w)
                speed=sqrt(min(hit**2+.001646*gap,(hit**2+.000101*gap)/.54))
                if speed>2.1:
                    continue
                gap_to_yellow=min((min(dist(w,ghost,y),dist(r,bounce,y),
                                       dist(bounce,pocket,y)) for y in ys),default=1e4)
                if gap_to_yellow<52:
                    continue
                # Avoid the white ball intercepting the return.
                length=abs(bounce-r)
                after=abs(bounce-pocket)
                lateral=d-.912*c*u
                meet=ghost+lateral*(length+abs(ghost-bounce))/c
                kiss=dist(bounce,pocket,meet)<105
                score=c-.27*speed-.00038*(gap+length+after)-1.5*kiss
                score-=.34*(k<.995)+.3*(b*.0006<advance)+.0007*abs(delta)
                score-=abs(exit_speed-.20)+.65*max(0,speed-1.75)
                shot=phase(ghost-w),speed,[r,bounce,pocket],bounce
                # Only offer tight clearances or a hard finish when the
                # regular search found no bank at all.
                if (x<=101 or x>=1899 or 899<=x<=1101 or abs(delta)<80
                        or gap_to_yellow<56 or exit_speed>.3):
                    spares.append((score-.45,*shot))
                else:
                    found=True
                    yield (score,*shot)
    if not found:
        yield from spares
