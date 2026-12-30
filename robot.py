"""Panda pool. Robot and balls share one MuJoCo contact simulation."""
from pathlib import Path
import xml.etree.ElementTree as ET
import math

import cv2
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

import policy
from billiards_table import add_table

ROOT = Path(__file__).resolve().parent
STEP = .0005
R = .015
SCALE = .0006
LENGTH = .182
BASE = (-.175, .437, .0)
PARK = np.array([2.30,-.35,0,-1.91,0,1.56,-.785])
APPROACH = 2.4
ARRAY = np.array


def vec(a):
    return " ".join(str(float(x)) for x in a)


def point(x, y):
    return np.array([(x-1000)*SCALE, (500-y)*SCALE, R])


def add_tool(hand):
    # A rigid tool attachment. No slipping or grasp acquisition is modeled.
    cue = ET.SubElement(hand, "body", name="cue", pos="0 0 .102")
    ET.SubElement(cue, "inertial", pos=".035 0 0", mass=".075",
                  diaginertia=".000003 .00048 .00048")
    def part(a,b,r,color,name):
        prop = dict(name=name, type="cylinder", size=str(r),
                    fromto=vec([a,0,0,b,0,0]), rgba=color, group="2")
        ET.SubElement(cue, "geom", **prop)
    black, gold = ".055 .076 .095 1", ".97 .59 .14 1"
    part(-.076,-.068,.009,black,"butt")
    part(-.068,.034,.0085,".085 .12 .17 1","grip")
    part(-.064,-.058,.0088,gold,"band1")
    part(.030,.038,.0088,gold,"band2")
    part(.038,.046,.008,".23 .33 .40 1","collar")
    part(.046,.104,.0066,".86 .55 .24 1","shaft")
    part(.104,.166,.0057,".97 .72 .35 1","shaft2")
    part(.166,.178,.0051,".97 .95 .84 1","ferrule")
    part(.178,LENGTH,.005,".15 .37 .50 1","tip")
    ET.SubElement(cue,"site",name="face",pos=vec([LENGTH,0,0]),size=".001",rgba="0 0 0 0")


def model(n):
    folder = ROOT / "panda"
    root = ET.parse(folder/"panda.xml").getroot()
    root.find("compiler").set("meshdir",(folder/"assets").as_posix())
    root.remove(root.find("keyframe"))
    root.find("option").attrib.update(timestep=str(STEP),cone="elliptic",
                                      impratio="10",iterations="20")
    visual=ET.SubElement(root,"visual")
    ET.SubElement(visual,"global",offwidth="1600",offheight="1000")
    ET.SubElement(root,"statistic",extent="1.38",center="0 0 .22")
    ET.SubElement(visual,"quality",shadowsize="4096",offsamples="4",numslices="48",numstacks="24")
    ET.SubElement(visual,"map",znear=".024",zfar="10",shadowclip="1.52")
    ET.SubElement(visual,"headlight",ambient=".38 .38 .39",diffuse=".23 .23 .23",specular=".12 .12 .12")
    w=root.find("worldbody")
    for old in list(w.findall("light")):w.remove(old)
    link0=w.find("body[@name='link0']")
    link0.attrib.update(pos=vec(BASE),quat="1 0 0 -1")
    add_tool(w.find(".//body[@name='hand']"))
    for a in list(root.find("actuator"))[:7]:
        lim=a.get("forcerange","-87 87")
        a.attrib.update(biastype="none",biasprm="0 0 0",gainprm="1",ctrlrange=lim)
    # Hide the collision proxies but keep their contact response.
    ET.SubElement(w,"light",type="directional",pos="-.45 -.5 1.8",dir=".28 .32 -1",
                  diffuse=".34 .33 .32",specular=".44 .44 .44",castshadow="true")
    ET.SubElement(w,"light",type="directional",pos="1 .2 1.4",dir="-.8 -.1 -1",
                  diffuse=".16 .17 .18",specular=".17 .17 .17",castshadow="false")
    ET.SubElement(w,"geom",name="workbench",type="box",pos="0 0 -.152",
                  size="4 4 .05",rgba=".95 .97 .99 1")
    ET.SubElement(w,"geom",name="pedestal",type="cylinder",size=".098 .051",
                  pos=vec([*BASE[:2],-.051]),rgba=".18 .22 .28 1")
    add_table(w)
    ET.SubElement(w,"camera",name="top",pos="0 0 1.6",projection="orthographic",fovy=".6")
    for name,eye,center,fov in [
        ("wide",[.42,-1.61,1.33],[0,.05,.16],35),
        ("side",[-.49,-1.25,1.12],[0,.02,.12],39),
        ("player",[.12,-.99,1.05],[0,.025,.04],37),
        ("detail",[.2,-.57,.36],[-.1,0,.068],36),
        ("high",[-.09,-.67,1.55],[0,.02,.055],31)]:
        a=ARRAY(eye)-center
        x=np.cross([0,0,1],a)
        y=np.cross(a,x)
        ET.SubElement(w,"camera",name=name,pos=vec(eye),xyaxes=vec(np.r_[x,y]),fovy=str(fov))
    for i in range(n):
        b=ET.SubElement(w,"body",name=f"ball{i}",pos=vec([.1*i-.35,.13,R]))
        ET.SubElement(b,"freejoint")
        color=[".98 .98 .95 1",".92 .045 .035 1","1 .70 .035 1"][min(i,2)]
        ET.SubElement(b,"geom",name=f"orb{i}",type="sphere",size=str(R),mass=".044",
                      rgba=color,condim="6",priority="2",friction=".14 .00005 .00018",
                      solref=".002 .45",solimp=".94 .99 .00025")
    contact=root.find("contact")
    rails=[g.get("name") for g in w.findall("geom") if g.get("name","").startswith("rail_")]
    for i in range(n):
        for rail in rails:
            ET.SubElement(contact,"pair",geom1=rail,geom2=f"orb{i}",condim="3",
                          friction=".02 .02 .0001 .0001 .0001",solref="-2200000 -220",
                          solimp=".94 .99 .0004")
        for other in ["tip",*(f"orb{k}" for k in range(i))]:
            ET.SubElement(contact,"pair",geom1=other,geom2=f"orb{i}",condim="3",
                          friction=".035 .035 .0001 .0001 .0001",solref="-3200000 -115",
                          solimp=".96 .995 .0004")
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))


def initialize(m,balls,q):
    d=mj.MjData(m)
    d.qpos[:7]=q
    d.qpos[7:9]=.0085
    d.ctrl[7]=.0085/.04*255
    for i,xy in enumerate(balls):
        d.qpos[9+7*i:12+7*i]=point(*xy)
    mj.mj_forward(m,d)
    return d


def draw(renderer,d,cam):
    opt=mj.MjvOption()
    opt.geomgroup[3]=0
    opt.sitegroup[:]=0
    renderer.update_scene(d,camera=cam,scene_option=opt)
    return renderer.render()


def sense(m,renderer,balls):
    # Camera exposure while the arm is parked behind the table.
    parked=initialize(m,balls,PARK)
    rgb=draw(renderer,parked,"top")
    angle,speed,mode,paths=policy.play(rgb)
    w=paths[0][0]
    # Fixed pixel-center and overhead lighting compensation.
    white=point(w.real+1.55,w.imag-.2)
    # Extra energy for sliding after a rail reverses the linear velocity
    # but the spin still points the old way.
    drive=float(speed)*(1.42 if mode=="翻袋" else 1.)
    return white, -float(angle),drive,mode,rgb


def solve_ik(m,d,pos,rot):
    """Damped least squares on the cue face frame, optimizing seven joints."""
    J=np.zeros((6,m.nv))
    for _ in range(45):
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        # Site pose from the tool body (no contacts or dynamics modified).
        cue=d.body("cue")
        M=cue.xmat.reshape(3,3)
        tip=cue.xpos+LENGTH*M[:,0]
        err=np.r_[pos-tip,Rotation.from_matrix(rot@M.T).as_rotvec()]
        if np.linalg.norm(err)<1e-7:
            return d.qpos[:7].copy()
        mj.mj_jac(m,d,J[:3],J[3:],tip,cue.id)
        j=J[:,:7]
        dq=j.T@np.linalg.solve(j@j.T+1e-5*np.eye(6),err)
        d.qpos[:7]=np.clip(d.qpos[:7]+dq/max(1.,np.linalg.norm(dq)/.22),
                           m.jnt_range[:7,0]+.006,m.jnt_range[:7,1]-.006)
    raise ValueError("IK out of reach")


def smooth(x):
    t=min(max(x,0.),1.)
    return t**3*(10-15*t+6*t*t)


def trajectory(m,white,yaw,speed,*,pose=None):
    axis=ARRAY([math.cos(yaw),math.sin(yaw),0.])
    rot=np.column_stack((axis,[axis[1],-axis[0],0.],[0.,0.,-1.]))
    if pose is not None:
        pitch,roll,q0=pose
        rot=rot@Rotation.from_euler("YX",[-pitch,roll]).as_matrix()
    impact=white-R*rot[:,0]
    swing=.068
    tip_speed=.40*speed
    duration=2*swing*1.875/tip_speed
    t0=1.38
    t1=t0+duration
    def path(t):
        z=.15*(1-smooth((t-.10)/.72))+.145*smooth((t-t1-.08)/.60)
        x=-.024-.044*smooth((t-.85)/.44)+2*swing*smooth((t-t0)/duration)
        x-=.092*smooth((t-t1-.06)/.62)
        return impact+axis*x+ARRAY([0,0,z])
    ik=mj.MjData(m)
    # Pick the equivalent wrist rotation inside the joint limits.
    seeds = ([q0] if pose is not None else
             [[0,-.3,0,-2.1,0,1.8,w] for w in (-.785,1.5,-2.)])
    for initial in seeds:
        ik.qpos[:7]=initial
        try:
            solve_ik(m,ik,path(0),rot)
            break
        except ValueError:
            continue
    else:
        raise ValueError("Initial pose out of reach")
    ts=np.arange(0,t1+1.0,.02)
    targets=np.array([solve_ik(m,ik,path(t),rot) for t in ts])
    lead=np.arange(0,APPROACH,.02)
    entry=np.array([PARK+(targets[0]-PARK)*smooth(t/APPROACH) for t in lead])
    ref=CubicSpline(np.r_[lead,ts+APPROACH],np.vstack((entry,targets)),bc_type="clamped")
    return ref,APPROACH+t0+duration/2,APPROACH+ts[-1]


def execute(m,balls,command,*,seconds=7.,idle=False):
    """Run with actuator torques only. Free joints are set once at reset."""
    white,yaw,speed=command[:3]
    ref,hit,end=command[5] if len(command)>5 else trajectory(m,white,yaw,speed)
    d=initialize(m,balls,ref(0))
    time=np.minimum(np.arange(round((seconds+APPROACH)/STEP))*STEP,end)
    if idle:time=np.minimum(time,APPROACH+1.35)
    q,v,a=[ref(time,i) for i in range(3)]
    accel=np.zeros(m.nv)
    torque=np.zeros(m.nv)
    balls0=m.geom("orb0").id
    tip=m.geom("tip").id
    robot_start=m.body("link1").geomadr[0]
    names=[m.geom(j).name for j in range(m.ngeom)]
    rails={i for i,n in enumerate(names) if n.startswith("rail_")}
    n=len(balls)
    history=np.empty(((len(time)+9)//10,m.nq))
    contacts={}
    peak=0.
    peakdq=np.zeros(7)
    bad=set()
    prehit=0.
    dropped={}
    previous=b''
    # These views track MuJoCo's in-place state updates at each step.
    pos,vel=d.qpos,d.qvel
    armpos,armvel=pos[:7],vel[:7]
    bias,passive=d.qfrc_bias[:7],d.qfrc_passive[:7]
    target,effort,ctrl=accel[:7],torque[:7],d.ctrl[:7]
    for i in range(len(time)):
        target[:]=a[i]+150*(v[i]-armvel)+6000*(q[i]-armpos)
        mj.mj_mulM(m,d,torque,accel)
        ctrl[:]=effort+bias-passive
        mj.mj_step(m,d)
        if i%10==0:
            history[i//10]=pos
            np.maximum(peakdq,abs(armvel),out=peakdq)
            for j in np.where(pos[11::7]<-.012)[0]:
                dropped.setdefault(int(j),round(d.time,4))
        # Only first contact times matter. Check the IDs every step, even
        # between recorded frames, but classify only changes in the pairs.
        pairs=d.contact.geom
        current=pairs.tobytes()
        if current!=previous:
            previous=current
            for x,y in pairs.tolist():
                u,z=(x,y) if x<y else (y,x)
                if z<balls0:
                    if z>=robot_start and not m.geom_bodyid[u]:
                        bad.add((names[u],m.body(m.geom_bodyid[z]).name))
                elif u==tip or u>=balls0 or u in rails:
                    contacts.setdefault((names[u],names[z]),round(d.time,5))
                elif m.geom_bodyid[u]:
                    bad.add((names[u],names[z]))
        speed_xy=math.hypot(vel[9],vel[10])
        if ("tip","orb0") not in contacts and speed_xy>prehit:prehit=speed_xy
        if speed_xy>peak:peak=speed_xy
    positions=d.qpos[9:].reshape(n,7)[:,:3]
    sunk=np.where(positions[:,2]<-.012)[0].tolist()
    return dict(ok=sunk==[1] and not bad and ("tip","orb0") in contacts and prehit<1e-4,
                sunk=sunk,contacts=contacts,peak=peak,prehit=prehit,unexpected=bad,
                positions=positions.copy(),qpos=history,hit=hit,max_joint_speed=peakdq,
                dropped=dropped)
