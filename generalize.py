"""Reproducible, single-attempt MuJoCo trials. All distances here are in table coordinates."""
import csv
import hashlib
import json
from collections import Counter
from random import Random
import time

import mujoco as mj
import numpy as np
from math import atan2, cos, sin, pi

import robot
import policy
import aim

GROUPS = ("center", "full", "dense")
LABELS = {"center":"中区随机","full":"全桌随机","dense":"多球挑战"}
FIRST, N = 50191568, 60
HOLDOUT, H = 827340000, 200


def fingerprint():
    """Tie each row to the actual camera, controller, policy and scoring code."""
    digest=hashlib.sha256()
    for name in ("generalize.py", "policy.py", "aim.py", "leave.py", "cushions.py",
                 "banks.py", "reach.py", "robot.py", "billiards_table.py", "panda/panda.xml"):
        digest.update((robot.ROOT/name).read_bytes().replace(b"\r\n",b"\n"))
    return digest.hexdigest()


CODE=fingerprint()


def layout(key, seed):
    if key not in GROUPS or not 0 <= seed <= 2147483647:
        raise ValueError("Invalid test case")
    generator = Random(seed)
    balls = []
    for i in range(7 if key == "dense" else 4):
        while True:
            if i == 0 and key != "full":
                p = [generator.uniform(620,1350), generator.uniform(240,720)]
            else:
                p = [generator.uniform(85,1915), generator.uniform(85,915)]
            if all(np.hypot(p[0]-x,p[1]-y) >= 90 for x,y in balls):
                balls.append(p)
                break
    return balls


def verdict(res):
    if res["unexpected"]:
        return "机械臂或球杆误碰"
    if res["prehit"]>=1e-4 or ("tip","orb0") not in res["contacts"]:
        return "未正常击中白球"
    if 0 in res["sunk"]:
        return "白球落袋"
    if any(i>1 for i in res["sunk"]):
        return "黄球落袋"
    return "红球入袋" if res["ok"] else "红球未进"


def poses(white,angle):
    """Tilt to clear the cushion and roll about the cue to move the elbow."""
    x,y=white[:2]-.21*np.array([cos(angle),sin(angle)])
    shoulder=atan2(x-robot.BASE[0],robot.BASE[1]-y)
    wrist=(shoulder-angle-.785+pi)%(2*pi)-pi
    front=1 if sin(shoulder-angle)>0 else -1
    neutral=[shoulder,-.32,0,-2.22,0,1.9,wrist]
    for tilt,roll in [(0,0),(.20,0),(.24,.72*front),(.24,-.72*front),
                      (.30,1.15*front),(.30,-1.15*front)]:
        yield tilt,roll,neutral
    for sign in (-1,1):
        yield .25,.50*sign,[shoulder+sign, -.6,-sign*1.5,-2.25,sign,2.0,wrist-sign]


def clear(m,observed,motion):
    """Geometry-only check of the arm path against the table and perceived balls."""
    ref,hit,end=motion
    samples=np.arange(0,end,.032)
    d=robot.initialize(m,observed,ref(0))
    first=m.body("link1").geomadr[0]
    cue=m.geom("butt").id
    white=m.geom("orb0").id
    for t,q in zip(samples,ref(samples)):
        d.qpos[:7]=q
        mj.mj_fwdPosition(m,d)
        for l,r in d.contact.geom.tolist():
            u,v=sorted((l,r))
            if v<first or u>=white:continue
            if v<white or (u>=first and not (u>=cue and v==white and t>hit-.03)):
                return False
    return True


def reference(m,rgb):
    """The preceding 69.4% controller, frozen for paired comparisons."""
    options=[]
    policy.play(rgb,options)
    w,r,ys=policy.detect(rgb)
    observed=[[w.real+1.55,w.imag-.2]]+[[p.real+1,p.imag+1] for p in [r,*ys]]
    white=robot.point(*observed[0])
    def preference(opt):
        value,(_,speed,mode,_)=opt
        return value-{"翻袋":2.5,"解球":3.5,"借球":.7,"直击":0}[mode]-.25*speed
    previous=[]
    for score,(angle,speed,mode,paths) in sorted(options,key=preference,reverse=True):
        if score < -7 or len(previous)>=4:break
        if any(abs(angle-a)<.013 for a in previous):continue
        previous.append(angle)
        drive=speed*(1.42 if mode=="翻袋" else 1.)
        for pose in poses(white,-angle):
            try:
                motion=robot.trajectory(m,white,-angle,drive,pose=pose)
            except ValueError:
                continue
            if clear(m,observed,motion):
                return (white,-float(angle),drive,mode,rgb,motion,pose[:2])
    raise ValueError("No clear shot in reach")


def attempt(m,renderer,key,seed,base):
    balls = layout(key,seed)
    row=dict(key=key,seed=seed,base=base,ok=False,mode="",reason="",contact=False,
             peak=0.,before=0.,qmax=0.,angle=0.,drive=0.,events="",xy=json.dumps(balls),
             pitch=0.,roll=0.,slope=0.,drop="{}",code=CODE)
    result=None
    try:
        rgb=robot.draw(renderer,robot.initialize(m,balls,robot.PARK),"top")
        command=(reference if base else aim.plan)(m,rgb)
        row.update(mode=command[3],angle=command[1],drive=command[2],
                   pitch=command[6][0],roll=command[6][1],
                   slope=getattr(command[5][0],"slope",0.))
        result=robot.execute(m,balls,command)
    except (IndexError,ValueError) as e:
        if isinstance(e,ValueError) and "reach" not in str(e):
            raise
        row.update(reason="未找到可执行球路" if "reach" in str(e) else "观测失败")
    if result is not None:
        row.update(ok=bool(result["ok"]), reason=verdict(result), peak=result["peak"],
                   before=result["prehit"],qmax=max(result["max_joint_speed"]),
                   contact=("tip","orb0") in result["contacts"],
                   drop=json.dumps(result["dropped"]),
                   events=json.dumps({"/".join(k):t for k,t in result["contacts"].items()}))
    return row,result


def batch(key,first,n,base=False):
    t=time.time()
    m=robot.model(len(layout(key,first)))
    with mj.Renderer(m,500,1000) as camera:
        rows=[]
        for s in range(first,first+n):
            rows.append(attempt(m,camera,key,s,base)[0])
            if len(rows)%20==0:
                print(key,first,base,len(rows),"/",n,round(time.time()-t,1),"s",flush=True)
    print(key,first,n,base,round(time.time()-t,2),Counter(r["reason"] for r in rows),flush=True)
    return rows


def audit(rows,holdout):
    first,n,versions=(HOLDOUT,H,("False",)) if holdout else (FIRST,N,("True","False"))
    expected={(k,s,b) for k in GROUPS for s in range(first,first+n) for b in versions}
    assert len(rows)==len(expected)
    code=fingerprint()
    for r in rows:
        key,seed,base=r["key"],int(r["seed"]),str(r["base"])
        expected.remove((key,seed,base))
        assert json.loads(r["xy"])==layout(key,seed)
        assert r["code"]==code
        assert (str(r["ok"])=="True") == (r["reason"]=="红球入袋")
        if str(r["ok"])=="True":
            assert str(r["contact"])=="True" and float(r["before"])<1e-4
            assert "tip/orb0" in json.loads(r["events"])
            assert set(json.loads(r["drop"]))=={"1"}
    assert not expected


def save(rows,holdout=False):
    audit(rows,holdout)
    dest="holdout_trials.csv" if holdout else "random_trials.csv"
    with (robot.ROOT/dest).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(stage,jobs):
    """Evaluate fixed lists, with one independent renderer per worker."""
    from concurrent.futures import ProcessPoolExecutor
    if stage=="paired":
        todo=[(key,FIRST,N,base) for key in GROUPS for base in (True,False)]
    else:
        todo=[(key,HOLDOUT,H,False) for key in GROUPS]
    if jobs==1:
        results=[batch(*args) for args in todo]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures=[pool.submit(batch,*args) for args in todo]
            results=[f.result() for f in futures]
    rows=[r for result in results for r in result]
    save(rows,stage=="holdout")
    new=[r for r in rows if not r["base"]]
    print(stage,sum(r["ok"] for r in new),"/",len(new),CODE,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["all","paired","holdout"],default="all")
    parser.add_argument("--jobs",choices=[1,2,3],type=int,default=1)
    args=parser.parse_args()
    for stage in ("paired","holdout"):
        if args.stage in ("all",stage):
            evaluate(stage,args.jobs)
