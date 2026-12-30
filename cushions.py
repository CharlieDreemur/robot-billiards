"""Single-rail kicks. Image-plane coordinates, SI speeds, no trial rollouts."""
from cmath import phase
from math import hypot, sqrt

from policy import P, dist, dot, unit

SCALE = .0006
RAILS = ((1, 25), (-1, -1975), (1j, 25), (-1j, -975))


def _flight(x, y, t, speed, spin, *, with_spin=False):
    """Tangential travel and velocity, in local rail coordinates.

    x and y are the incident and outgoing normal distances. t is the
    incoming slope. spin is the initial rolling peripheral/linear speed.
    """
    sec = hypot(1, t)
    distance = x*sec
    rolling = (.714 + .286*spin)*speed
    slide = (speed**2 - rolling**2)/2.746
    if distance < slide:
        v = sqrt(speed**2 - 2.746*distance)
        k = min(.99, (2.5 + spin)*speed/v - 2.5)
    else:
        v = sqrt(max(.0001, rolling**2 - .168*(distance-slide)))
        k = .99
    n = v/sec
    # The rebound changes translational velocity far more than spin.
    # Reversed sliding after impact curves the path toward the tangent.
    friction = .037/max(.35, hypot(k, t))
    velocity = n*complex(.792+.010*k*k, t*(1-friction))
    rotation = n*complex(-k*(1-2.5*friction), k*t)
    slip = velocity-rotation
    delta = .286*slip
    duration = abs(delta)/1.373
    z = (velocity-.5*delta)*duration
    # Finite cushion compression delays the reversal.
    y += .00162*n
    if z.real >= y:
        a = delta/duration
        h = 2*y/(velocity.real+sqrt(max(0, velocity.real**2-2*y*a.real)))
        z = (velocity-.5*a*h)*h
        u = velocity-a*h
        rotation += 2.5*a*h
    else:
        u = velocity-delta
        leg = (y-z.real)/u.real*u
        z += leg
        u *= sqrt(max(.0001, abs(u)**2-.168*abs(leg)))/abs(u)
        rotation = .99*u
    result = x*t + z.imag, u, n
    return (*result, rotation) if with_spin else result


def kicks(w, r, ys, speeds=(.92, 1.13, 1.34, 1.52, 1.7, 1.88, 2.05), spin=.015):
    """Yield (higher-is-better score, image angle, launch m/s, path, pocket)."""
    for target in P:
        u = unit(target-r)
        length = abs(target-r)
        if any(dist(r, target, b) < 52 for b in ys):
            continue
        ghost = r-50*u
        for normal, h in RAILS:
            x = (dot(w, normal)-h)*SCALE
            y = (dot(ghost, normal)-h)*SCALE
            dt = ((ghost-w)/normal).imag*SCALE
            if y <= 0 or abs(dt) > 5*(x+y):
                continue
            for speed in speeds:
                # Secant inversion, accounting for throw at ball contact.
                t = dt/(x+1.4*y)
                gradient = x+1.4*y
                for i in range(7):
                    tangent, v, n = _flight(x, y, t, speed, spin)
                    d = normal*unit(v)
                    c = dot(d, u)
                    throw = (u/d).imag*(.022*abs(v)-.020+.008*(c-.7))
                    err = tangent - dt - .03*throw*c*abs(v)/v.real
                    if abs(err) < .00001:
                        break
                    if i:
                        gradient = (prev-err)/step
                    prev = err
                    step = err/max(.06, gradient)
                    t -= step
                if abs(err) > .0005 or c < .25 or n < .17:
                    continue
                energy = (abs(v)*c)**2
                need = .000235*length + .035
                if energy < .84*need:
                    continue
                b = w+normal*complex(-1,t)*x/SCALE
                along = b.real if normal.imag else b.imag
                if not (98 < along < 902 or normal.imag and 1098 < along < 1902):
                    continue
                if dist(w, b, r) < 52 or any(
                        min(dist(w, b, z), dist(b, ghost, z)) < 54 for z in ys):
                    continue
                # Estimate perpendicular error at impact from a 3% speed change
                # and the finite spreads of restitution and cue direction.
                spread = abs(_flight(x, y, t, speed*1.03, spin)[0]-tangent)
                angular = .0008*(abs(w-b)+abs(ghost-b))
                scatter = (.018*abs(t)*y + spread) * v.real/(abs(v)*SCALE)
                tolerance = 50*c*32/length
                score = tolerance/(tolerance+1.1+angular+scatter)
                excess = max(0, abs(v)-.65) + max(0, speed-1.7)
                score *= min(1, (energy/need)**1.4) / (1+.25*(speed-1.4)**2+.32*excess)
                yield score, phase(b-w), speed, [w, b, ghost], target
