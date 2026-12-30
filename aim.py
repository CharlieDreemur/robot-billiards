"""Plan one physical stroke from one overhead RGB frame, in table coordinates."""
import cmath
from math import cos, sin, sqrt

import mujoco as mj
import numpy as np

import robot
import reach
from leave import risk
from cushions import kicks
from banks import banks
from policy import detect, dist, dot, unit


# Fixed-camera calibration. Include only the inner, diffuse ring of each ball.
# The outer silhouette is biased by the contact shadow and antialiasing.
CAL = ((178,230,.776-1.066j), (168,205,.798-.995j), (183,225,.789-1.014j))
Y, X = np.ogrid[-15:16, -15:16]
GRID = 2*(X+1j*Y)
POCKETS = [complex(x,y) for x in (34,1966) for y in (34,966)] + [1000-12j,1000+1012j]


def observe(rgb):
    w,r,ys = detect(rgb)
    def refine(z,i):
        lo,hi,bias = CAL[i]
        x,y = round(z.real/2),round(z.imag/2)
        patch = rgb[y-15:y+16,x-15:x+16,0].astype(float)
        weights = (patch-lo).clip(0,hi-lo)
        return complex(2*x,2*y) + (GRID*weights).sum()/weights.sum() + bias
    return refine(w,0),refine(r,1),[refine(z,2) for z in ys]


def speed_at_start(v, length):
    # Invert v^2 = v0^2 - 2*a*length, allowing a transition from sliding
    # to rolling. Length in table units, velocity in m/s.
    return sqrt(min(v*v+.001648*length, (v*v+.000101*length)/.521))


def cut(start, ball, target, out):
    # Work backwards from the required outgoing speed and contact normal.
    u = unit(target-ball)
    ghost = ball-50*u
    d = unit(ghost-start)
    c = dot(u,d)
    if c < .19:
        return
    incoming = out/((.89+.042*c)*c)
    throw = (u/d).imag*(.022*incoming-.020+.008*(c-.7))
    ghost = ball-50*u*cmath.exp(-1j*throw)
    speed = speed_at_start(incoming,abs(ghost-start))
    if speed <= 2.13:
        return ghost,speed,c


def open_path(a,b,obs):
    return all(dist(a,b,z)>51.4 for z in obs)


def pocket_width(r,p):
    # Approximate the free target width between the two rounded jaws.
    u = unit(p-r)
    if p.real == 1000:
        return 47*abs(u.imag)-23
    return 31.4*(abs(u.real)+abs(u.imag))-23


def margin_risk(w,r,ys,target,speed):
    # Keep margin for transfer losses and spin before the first collision.
    mid = risk(w,r,ys,target,speed)
    sides = [risk(w,r,ys,target,speed*k) for k in (.956,1.046)]
    return .52*mid+.31*max(sides)+.17*min(sides)


def direct(w,r,ys):
    for p in POCKETS:
        width = pocket_width(r,p)
        if width < 1:
            continue
        u = unit(p-r)
        length = abs(r-p)
        for off in (0,-.5,.5,-.78,.78):
            target = p+1j*u*(width*off/.6)
            if not open_path(r,target,ys):
                continue
            for finish in (.21,.155,.27,.36,.45,.105):
                if finish<.15 and length>700:
                    continue
                exit_speed = speed_at_start(finish+.000013*length,length)
                hit = cut(w,r,target,exit_speed)
                if not hit:
                    continue
                ghost,speed,c = hit
                if not open_path(w,ghost,ys):
                    continue
                danger = margin_risk(w,r,ys,target,speed)
                score = (2*c+.33-.33*speed-.40*abs(off)-.65*abs(finish-.21)
                         -.7*(1-width/21)-.45*length/1600-2.5*danger-.36*(finish<.15))
                yield score,cmath.phase(ghost-w),speed,'直击',target


def combination(w,r,ys):
    for p in POCKETS:
        width = pocket_width(r,p)
        if width<5:
            continue
        length = abs(p-r)
        for z in ys:
            others = [t for t in ys if t!=z]
            for finish,off in ((.18,0),(.235,0),(.29,0),(.35,0),(.41,0),
                               (.127,0),(.18,.45),(.18,-.45),(.265,.45),(.265,-.45)):
                target = p+1j*unit(p-r)*(width*off/.6)
                if not open_path(r,target,ys):
                    continue
                first = cut(z,r,target,speed_at_start(finish,length))
                if not first:
                    continue
                point,v,c = first
                if not open_path(z,point,others):
                    continue
                last = cut(w,z,point,v)
                if not last:
                    continue
                ghost,speed,k = last
                if not open_path(w,ghost,[r,*others]):
                    continue
                risk_w = margin_risk(w,z,others,point,speed)
                risk_y = margin_risk(z,r,others,target,v)
                sharp = abs(point-z)*length/(220000*c*k)
                score = c+k-.37*speed-.94-sharp-1.6*(risk_w+risk_y)
                score -= abs(off)*.48+.42*(finish<.15)
                yield score,cmath.phase(ghost-w),speed,'借球',target


def transfer(m,motion,yaw,pitch):
    # Approximate lateral deflection from the inverse operational-space
    # inertia J M^-1 J^T at impact. No simulated shot is taken by the planner.
    ref,hit,_ = motion
    d = robot.initialize(m,[],ref(hit))
    j = np.zeros((3,m.nv))
    cue = d.body('cue')
    face = cue.xpos+robot.LENGTH*cue.xmat.reshape(3,3)[:,0]
    mj.mj_jac(m,d,j,None,face,cue.id)
    c,s = cos(yaw),sin(yaw)
    j = np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])@j
    h = np.empty_like(j)
    mj.mj_solveM(m,d,h,j)
    xy,_,yz = h@j[1]
    # Coupling varies by face / rim contact. For rolling range, project
    # linear velocity and forward spin onto the equivalent zero-spin shot.
    if ref.cue[5]:
        slope = getattr(ref,"slope",0.)
        ratio = .806 if not slope else .78+.9*slope*(1.52-pitch)
        return (-6.6*xy+3.2*yz)*.001,ratio
    if pitch>.4:
        return (-8.8*xy-.3*yz)*.001, .754
    if pitch>.3:
        return (-3.4*xy+2.5*yz)*.001, .795
    if pitch>.1:
        return (-5.7*xy+2*yz)*.001, .781
    return (-13*xy+yz)*.001, .755


def routes(w,r,ys):
    yield from direct(w,r,ys)
    yield from combination(w,r,ys)
    for score,a,v,path,target in banks(w,r,ys):
        if v<=2.11:
            yield score-.02-1.35*margin_risk(w,r,ys,target,v),a,v,"翻袋",target
    for score,a,v,path,target in kicks(w,r,ys,speeds=(.89,1.05,1.2,1.34,1.45,1.55,
                                                    1.64,1.72,1.81,1.9,2.0,2.09)):
        penalty = risk(w,r,ys,target,v,bounce=path[1])
        width = pocket_width(r,target)
        if width>0:
            yield score*2.4-1.86-1.65*penalty-.22*max(0,1-width/20),a,v,"解球",target


def plan(m,rgb):
    w,r,ys = observe(rgb)
    obs = [[z.real,z.imag] for z in (w,r,*ys)]
    white = robot.point(*obs[0])
    options = routes(w,r,ys)
    tried = []
    for score,angle,speed,kind,target in sorted(options,key=lambda v:v[0],reverse=True):
        if any(abs((angle-a+np.pi)%(2*np.pi)-np.pi)<.008 and speed>v*.86 for a,v in tried):
            continue
        tried.append((angle,speed))
        drive = speed/.775
        if len(tried)>14:break
        result = reach.find(m,obs,-angle,drive)
        if result is None:
            continue
        motion,pose = result
        offset,ratio = transfer(m,motion,-angle,pose[0])
        yaw = -angle-offset
        updated = reach.adjust(m,obs,yaw,speed/ratio,result)
        if updated is not None:
            return white,yaw,speed/ratio,kind,rgb,*updated
        return white,-angle,drive,kind,rgb,motion,pose
    raise ValueError("No clear shot in reach")
