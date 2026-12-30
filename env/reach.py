"""Closed-form Panda inverse kinematics and collision-checked cue strokes."""
from math import pi

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline

import robot


SHOULDER = np.array([*robot.BASE[:2], .333])
UP = np.array([0., 0., 1.])


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def _scale(f, v):
    return f[..., None]*v


def _frame(yaw, pitch, roll):
    """Local cue X (shaft), Y (finger spread), Z (gripper)."""
    direction = np.array([np.cos(yaw), np.sin(yaw), 0.])
    right = np.array([direction[1], -direction[0], 0.])
    x = _scale(np.cos(pitch), direction)-_scale(np.sin(pitch), UP)
    down = -_scale(np.sin(pitch), direction)-_scale(np.cos(pitch), UP)
    y = _scale(np.cos(roll), right)+_scale(np.sin(roll), down)
    z = _scale(np.cos(roll), down)-_scale(np.sin(roll), right)
    return x, y, z


def _ik(face, frame, q7, wrist, elbow):
    """Solve a batch of poses, with axis 7 as the redundant joint.

    All positions are in world metres. Branches wrist and elbow are each
    +/-1. Invalid poses are masked, never projected to a joint limit.
    """
    x, y, z = frame
    c, s = np.cos(q7-pi/4), np.sin(q7-pi/4)
    x6 = _scale(c, x)-_scale(s, y)
    y6 = -z
    # Removing the last link leaves a triangle from shoulder to joint 6.
    v = face - SHOULDER - robot.LENGTH*x - .209*z - .088*x6
    a, b, h = .316, .0825, .384
    u, t = a*h-b*b, b*(a+h)
    cos4 = (_dot(v, v)-a*a-2*b*b-h*h)/(2*np.hypot(u,t))
    q4 = -np.arctan2(t, u)-np.arccos(cos4.clip(-1., 1.))
    s4, c4 = np.sin(q4), np.cos(q4)
    # In the fourth link frame v = l*x4 + k*z5.
    l, k = a*s4+b*c4-b, a*c4-b*s4+h
    vx, vy = _dot(v, x6), _dot(v, y6)
    cos6 = k/np.maximum(1e-12, np.hypot(vx,vy))
    q6 = (np.arctan2(vx, vy)+wrist*np.arccos(cos6.clip(-1., 1.))+.0175)%(2*pi)-.0175
    z5 = _scale(np.sin(q6), x6)+_scale(np.cos(q6), y6)
    x5 = _scale(np.cos(q6), x6)-_scale(np.sin(q6), y6)
    x4 = (v-_scale(k, z5))/l[..., None]
    z4 = np.cross(x4, z5)
    q5 = np.arctan2(-_dot(x5, z4), _dot(x5, x4))
    z3 = _scale(s4, x4)+_scale(c4, z5)
    x3 = _scale(c4, x4)-_scale(s4, z5)
    q1 = np.arctan2(elbow*z3[...,0], -elbow*z3[...,1])
    q2 = elbow*np.arccos(z3[...,2].clip(-1., 1.))
    s1, c1 = np.sin(q1), np.cos(q1)
    q3 = np.arctan2(x3[...,0]*c1+x3[...,1]*s1,
                    (x3[...,0]*s1-x3[...,1]*c1)*np.cos(q2)-x3[...,2]*np.sin(q2))
    ok = (abs(cos4)<1.) & (abs(cos6)<1.)
    return np.stack(np.broadcast_arrays(q1,q2,q3,q4,q5,q6,q7), axis=-1), ok


def _pose(white, yaw, pitch, roll, reverse, slope=0.):
    """Face centre for either a square strike or a strike with the tip rim."""
    direction = np.array([np.cos(yaw), np.sin(yaw), 0.])
    pitch = np.asarray(pitch)
    frame = _frame(yaw+pi*np.asarray(reverse).flat[0], pitch, roll)
    shaft = frame[0]
    # At steep angles the front rim of the tip hits the back of the ball.
    # For a reverse tilt the normal needs a small downward component.
    dip = (pi/2-pitch+.075) * reverse
    normal = _scale(np.cos(dip), direction)-_scale(np.sin(dip), UP)
    edge = normal-_scale(_dot(normal, shaft), shaft)
    edge /= np.maximum(1e-9, np.linalg.norm(edge, axis=-1))[...,None]
    offset = np.where((pitch>.4)[...,None], robot.R*normal+.005*edge, robot.R*shaft)
    if slope:
        direction = direction*np.cos(slope)-UP*np.sin(slope)
    return white-offset, direction, frame


def _grid(pitch, roll, step, reverse):
    axes = np.meshgrid(pitch, roll, np.arange(-2.80,2.85,step), [-1,1], [-1,1])
    return tuple(t.ravel() for t in axes)+(np.full(axes[0].size, reverse),)


_NEAR = _grid([0.,.21,.35], [-1.25,-.85,-.45,0.,.45,.85,1.25], .28, False)
_FAR = _grid([.58,.78,.98,1.16,1.32,1.46], np.arange(-2.,2.01,.4), .24, False)
_STEEP = _grid([1.15,1.26,1.36,1.46,1.51], np.arange(-1.4,1.41,.2), .16, False)
_BACK = _grid([1.,1.12,1.26,1.36,1.44], np.arange(-pi,pi,.32), .24, True)
_EDGE = _grid([.76,.82,.88,.94,1.,1.05],
              np.r_[np.arange(-pi,-1.41,.12),np.arange(1.48,pi,.12)], .12, True)


def _margin(m, q):
    return np.minimum(q-m.jnt_range[:7,0],m.jnt_range[:7,1]-q).min(axis=-1)


def _candidates(m, white, yaw, speed, grid, swing, lift, slope=0.):
    pitch, roll, q7, wrist, elbow, reverse = grid
    face, direction, frame = _pose(white, yaw, pitch, roll, reverse, slope)
    q, valid = _ik(face, frame, q7, wrist, elbow)
    margin = _margin(m, q)
    heights = face[:,2]-robot.LENGTH*frame[0][:,2]-.209*frame[2][:,2]
    choice = np.where(valid & (margin>.025) & (heights>.067))[0]
    # Check straight-line entry and stroke extrema in one batch.
    rate = np.zeros(len(pitch))
    for forward, up in [(-swing,0.), (swing,0.), (-swing*.65,lift)]:
        if not len(choice):
            return
        qi, ok = _ik(face[choice]+direction*forward+up*UP,
                     [f[choice] for f in frame], q7[choice], wrist[choice], elbow[choice])
        margin[choice] = np.minimum(margin[choice], _margin(m,qi))
        movement = abs(qi-q[choice]).max(axis=-1)
        if up==0.:
            rate[choice] = np.maximum(rate[choice], movement * speed / swing)
        choice = choice[ok & (movement<1.3) & (margin[choice]>.015)]
    # Prefer relaxed joint motions and a low cue as long as it clears the cloth.
    weight = (pitch+.25*abs(roll)+.17*rate+.045*abs(q-robot.PARK).sum(axis=1)
              +.04/(.04+np.maximum(0.,margin)))
    for i in choice[np.argsort(weight[choice])]:
        yield tuple(a[i] for a in grid)+(swing,lift)


def _smooth(t):
    t = np.clip(t,0,1)
    return t**3*(10-15*t+6*t*t)


def _motion(m, white, yaw, drive, param, slope=0.):
    pitch, roll, q7, wrist, elbow, reverse, swing, lift = param
    face, direction, frame = _pose(white, yaw, pitch, roll, reverse, slope)
    speed = .40*drive
    duration = 2*swing*1.875/speed
    # Fix the sub-step phase when changing speeds. The simulated ball gets
    # exactly one physical contact sequence, with no manually applied impulse.
    hit = (round((robot.APPROACH+1.38+duration/2)/robot.STEP)+.4)*robot.STEP
    start, stop = hit-duration/2, hit+duration/2
    end = stop+.85
    t = np.concatenate((np.linspace(robot.APPROACH, start, 75, endpoint=False),
                        np.linspace(start,stop,101,endpoint=False),np.linspace(stop,end,47)))
    up = lift*(1.-_smooth((t-robot.APPROACH-.09)/.68)+_smooth((t-stop-.05)/.67))
    x = swing*(-.65-.35*_smooth((t-robot.APPROACH-.85)/.43)
               +2*_smooth((t-start)/duration)-1.65*_smooth((t-stop-.04)/.66))
    path = face+_scale(x,direction)+_scale(up,UP)
    q, valid = _ik(path, frame, q7, wrist, elbow)
    if not valid.all() or _margin(m,q).min()<.009 or abs(np.diff(q,axis=0)).max()>.14:
        return None
    lead = np.linspace(0.,robot.APPROACH,120,endpoint=False)
    entry = robot.PARK+_scale(_smooth(lead/robot.APPROACH),q[0]-robot.PARK)
    ref = CubicSpline(np.r_[lead,t], np.vstack((entry,q)), bc_type="clamped")
    ref.cue = param
    ref.slope = slope
    ref.halfstroke = duration/2
    return ref, hit, end


def _clear(m, d, motion):
    ref, hit, end = motion
    first = m.body("link1").geomadr[0]
    cue = m.geom("butt").id
    white = m.geom("orb0").id
    samples = np.r_[hit, np.arange(robot.APPROACH+.78,end,.016),
                    np.arange(robot.APPROACH+.76,0.,-.024)]
    for t,q in zip(samples,ref(samples)):
        d.qpos[:7] = q
        mj.mj_fwdPosition(m,d)
        for l,r in d.contact.geom.tolist():
            u,v = (l,r) if l<r else (r,l)
            if v<first or u>=white:
                continue
            if v<white or (u>=first and not (u>=cue and v==white and t>hit-.025)):
                return False
    return True


def _within_torque(m, d, motion):
    """Check nominal free-space motor demand at and around peak acceleration."""
    ref, hit, _ = motion
    time = hit+ref.halfstroke*np.linspace(-.94,.94,17)
    qs, vs, acc = [ref(time,n) for n in range(3)]
    bias, inertia = np.zeros(m.nv), np.zeros(m.nv)
    bounds = m.actuator_ctrlrange[:7,1]
    d.qacc[7:] = 0.
    for i in range(len(qs)):
        d.qpos[:7], d.qvel[:7], d.qacc[:7] = qs[i], vs[i], acc[i]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_comVel(m,d)
        mj.mj_makeM(m,d)
        mj.mj_rne(m,d,0,bias)
        mj.mj_mulM(m,d,inertia,d.qacc)
        effort = inertia[:7]+bias[:7]+m.dof_damping[:7]*vs[i]
        if any(abs(effort) > bounds*.98):
            return False
    return True


def find(m, observed, yaw, drive, *, limit=36):
    """Find a feasible full path for a perceived layout, or return None."""
    white = robot.point(*observed[0])
    d = robot.initialize(m, observed, robot.PARK)
    searches = [(_NEAR,.05,.115,0.), (_FAR,.043,.10,0.),
                (_STEEP,.034,.07,0.), (_FAR,.026,.068,0.),
                (_BACK,.034,.07,0.), (_BACK,.024,.064,0.)]
    if np.linalg.norm(white[:2]-SHOULDER[:2])>.90:
        # When even the shortest level stroke cannot clear the far corner,
        # make room for the backstroke by raising the tip slightly on draw.
        searches.extend((_EDGE,swing,lift,slope) for slope in (.18,.40)
                        for swing,lift in ((.022,.04),(.016,.033),(.012,.028)))
    for grid,swing,lift,slope in searches:
        checked = 0
        for param in _candidates(m,white,yaw,drive*.4,grid,swing,lift,slope):
            motion = _motion(m,white,yaw,drive,param,slope)
            if motion is not None and _clear(m,d,motion) and _within_torque(m,d,motion):
                return motion, param[:2]
            checked += 1
            if checked>=limit:
                break
    return None


def adjust(m, observed, yaw, drive, previous):
    """Reuse the posture and elbow branch for a small aim or speed change."""
    ref = previous[0][0]
    param = ref.cue
    motion = _motion(m,robot.point(*observed[0]),yaw,drive,param,ref.slope)
    if motion is None:
        return None
    d = robot.initialize(m,observed,robot.PARK)
    if _clear(m,d,motion) and _within_torque(m,d,motion):
        return motion, param[:2]
    return None
