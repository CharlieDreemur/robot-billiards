"""Analytical cue-ball leave from a single RGB-derived layout, without a rollout."""
from math import sqrt

from policy import P, dist, dot, unit

# Velocity and surface speed in m/s. The model uses 0.6 mm per table unit.
SCALE = .0006
SLIDE = 1.37
ROLL = .084


def arriving(length, speed):
    """Return speed and forward spin after an initially sliding approach."""
    rolling = speed * (5 / 7)
    extra = 2 * length * SCALE - (speed**2 - rolling**2) / SLIDE
    if extra < 0:
        v = sqrt(rolling**2 - SLIDE * extra)
        return v, 2.5 * (speed - v)
    v = sqrt(max(0., rolling**2 - ROLL * extra))
    return v, v


def _reflect(v, s, n):
    """Reflect the normal velocity, keeping spin from the previous stroke."""
    a = dot(v, n)
    t = dot(v, 1j*n)
    slip = abs(dot(s,n)) + .0001
    f = .036 * a / max(.35*a, sqrt(t*t + slip*slip))
    return v - (1.79*a + 1j*f*t)*n, s - 2.5*f*dot(s,n)*n


def _trace(a, v, s, ys):
    danger = 0.
    spread = 12.
    for rail in range(4):
        # During sliding the acceleration opposes the cloth-relative velocity.
        # v + 2s/5 is conserved until rolling, apart from small rolling friction.
        slip = abs(s-v)
        t = slip / (3.5*SLIDE)
        u = (5*v + 2*s) / 7
        stop = abs(u) / ROLL
        segments = 3 if t > .04 else 1
        for i in range(segments + 1):
            if i < segments:
                dt = t/segments
                end = v + (u-v)/(segments-i)
                back = s - 2.5*(end-v)
            else:
                dt, end, back = stop, 0j, 0j
            step = (v+end)*(.5*dt/SCALE)
            if abs(step) < 1e-5:
                v, s = end, back
                continue
            dx, dy = step.real, step.imag
            x = ((1975 if dx>0 else 25)-a.real)/dx if dx else 2.
            y = ((975 if dy>0 else 25)-a.imag)/dy if dy else 2.
            frac = min(1., x, y)
            b = a + step*frac
            spread += .019 * abs(b-a)
            if abs(b-a) > .0001:
                gap = min(dist(a,b,p) for p in P)
                danger = max(danger, min(1., (57+spread-gap)/(1.5*spread)))
                for p in ys:
                    danger = max(danger, .42 * min(1., (51+spread-dist(a,b,p))/(1.5*spread)))
            if danger >= 1:
                return 1.
            a = b
            if frac < 1.:
                elapsed = frac if i < segments else 1-sqrt(1-frac)
                n = (1 if dx>0 else -1) if x<y else (1j if dy>0 else -1j)
                v, s = _reflect(v + elapsed*(end-v), s + elapsed*(back-s), n)
                spread += 15
                break
            v, s = end, back
        else:
            break
    return danger


def risk(w, r, ys, target, speed, *, bounce=None):
    """Estimate scratch and secondary-contact risk, from 0 (clear) to 1."""
    n = unit(target-r)
    hit = r - 50*n
    if bounce is None:
        d = unit(hit-w)
        v, s = arriving(abs(hit-w), speed)
        spin = s*d
    else:
        # In a kick the post-cushion curve changes both approach and spin.
        from cushions import RAILS, _flight

        normal, h = min(RAILS, key=lambda k: abs(dot(bounce,k[0])-k[1]))
        x = dot(w, normal)-h
        y = dot(hit, normal)-h
        slope = dot(bounce-w, 1j*normal)/x
        _, u, _, spin = _flight(x*SCALE, y*SCALE, slope, speed, .015, with_spin=True)
        d, v = unit(u)*normal, abs(u)
        spin *= normal
    c = dot(d,n)
    if c <= 0 or v <= .005:
        return 1.
    t = dot(d,1j*n)
    # Tangential impulse and throw vary with cut and impact speed.
    transfer = .956 - .026*t*t*v/c
    drag = t*(.018/max(.65,abs(t)) - .023*v)
    out = v*d - (transfer + 1j*drag)*v*c*n
    spin -= .063*dot(spin,n)*n
    return _trace(hit, out, spin, ys)
