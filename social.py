"""Shoot a choreographed JEPA break with the benchmark controller."""
import xml.etree.ElementTree as ET
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch
import wave

from PIL import Image, ImageDraw, ImageFont, ImageColor
from scipy.spatial.transform import Rotation
import numpy as np
import mujoco as mj
import aim
import robot

WORD = "JEPA"
COLORS = ["#2460cf", "#12ad59", "#ed3838", "#ffc125"]


def rack(x, y, step, wx, wy):
    return [[wx, wy]] + [[x + step * i, y] for i in range(4)]


def remaining(run):
    # Carry the actual resting positions into the next robot reset.
    xy = run["positions"][[0, *range(2, len(run["positions"]))], :2]
    return (xy / [robot.SCALE, -robot.SCALE] + [1000, 500]).tolist()


def play(model, overhead, balls, kind):
    # Keep the normal red target / yellow distractor palette for perception.
    # The director specifies the shot family.
    obs = robot.draw(overhead, robot.initialize(model, balls, robot.PARK), "top")
    routes = aim.routes
    def trick(*args):
        return (r for r in routes(*args) if r[3] == kind)
    with patch.object(aim, "routes", trick):
        cmd = aim.plan(model, obs)
    return robot.execute(model, balls, cmd, seconds=11)


def sequence():
    balls = rack(640, 380, 235, 980, 600)
    for i, kind in enumerate(("直击", "直击", "翻袋", "解球")):
        m = robot.model(len(balls))
        with mj.Renderer(m, 500, 1000) as overhead:
            res = play(m, overhead, balls, kind)
        assert res["ok"] and set(res["dropped"]) == {1}
        assert np.max(abs(res["qpos"][-1,9:].reshape(-1,7)[:,:2] -
                          res["qpos"][-101,9:].reshape(-1,7)[:,:2])) < 1e-5
        events = [("/".join(k), v) for k, v in res["contacts"].items()]
        events.append(("pocket", res["dropped"][1]))
        path = res["qpos"]
        print(WORD[i], kind, events, flush=True)
        yield i, path, events
        balls = remaining(res)


W, H, FPS, RATE = 1600, 900, 60, 48000
# Every frame advances exactly five samples of the recorded 200 Hz state.
HZ, STRIDE, DURATION = 200, 5, 10
SPEED = FPS * STRIDE / HZ
RGB = [ImageColor.getrgb(c) for c in COLORS]


def center(draw, x, y, text, face, color):
    a,b,c,d = draw.textbbox((0,0), text, font=face)
    draw.text((x-(c+a)/2,y-(b+d)/2),text,font=face,fill=color)


def pose(camera,eye,look,fov,overhead=False):
    z = np.subtract(eye,look)
    z /= np.linalg.norm(z)
    x = np.cross(np.cross(z,[1,0,0]),z) if overhead else np.cross([0,0,1],z)
    x /= np.linalg.norm(x)
    camera.pos[:] = eye
    camera.quat[:] = np.roll(Rotation.from_matrix(np.column_stack((x,np.cross(z,x),z))).as_quat(),1)
    camera.fovy[0] = fov


def display_model(i):
    # Recompile a replay-only model with cube textures on the moving spheres.
    base=robot.model(5-i)
    with tempfile.TemporaryDirectory() as directory:
        xml=Path(directory)/"panda.xml"
        mj.mj_saveLastXML(str(xml),base)
        root=ET.parse(xml).getroot()
    assets=root.find("asset")
    for j,letter in enumerate(WORD[i:],1):
        ET.SubElement(assets,"texture",name=letter,type="cube",builtin="flat",
                      width="256",height="256")
        ET.SubElement(assets,"material",name=letter,texture=letter,
                      specular=".48",shininess=".45")
        geom=root.find(f".//geom[@name='orb{j}']")
        geom.attrib.update(material=letter,rgba="1 1 1 1",quat=".8660254 .5 0 0")
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    assert m.nq==base.nq
    font_file = Path("C:/Windows/Fonts/ariblk.ttf")
    font = ImageFont.truetype(str(font_file) if font_file.exists() else "DejaVuSans-Bold.ttf",147)
    for j,letter in enumerate(WORD[i:]):
        idx=m.texture(letter).id
        start=m.tex_adr[idx]
        faces=m.tex_data[start:start+6*256*256*3].reshape(6,256,256,3)
        color=RGB[i+j]
        faces[:]=color
        face=Image.new("RGB",(256,256),color)
        ctx=ImageDraw.Draw(face)
        ctx.ellipse((34,34,222,222),fill="#fffcf2")
        center(ctx,128,128,letter,font,"#101722")
        faces[4]=faces[5]=np.asarray(face)
    m.geom("workbench").size[:2]=10
    pose(m.cam("detail"),[-.005,-.66,.397],[-.005,.059,.015],19.6)
    # Choose a static camera for each stroke, looking past the cue hand.
    eyes=[[-.12,-1.45,1.28],[.08,-1.52,1.35],[.035,-1.52,1.25],[1.01,-.54,1.85]]
    targets=[[0,.04,.145],[0,.04,.183],[0,.02,.143],[.09,.01,.12]]
    pose(m.cam("wide"),eyes[i],targets[i],(32.8,34.8,30.5,31)[i],overhead=i==3)
    return m


def timeline(i, events):
    hit,pocket = events[0][1],events[-1][1]
    if i==0:
        for k in range(44):
            yield .2+k*STRIDE/HZ,"detail"
    lead=(45,33,33,35)[i]
    tail=(12,12,16,16)[i]
    # robot.execute stores after mj_step, so sample 0 is at robot.STEP.
    impact_sample=round((hit-robot.STEP)*HZ)
    flight=int(np.ceil(((pocket-robot.STEP)*HZ-impact_sample)/STRIDE))
    for k in range(-lead,flight+tail):
        yield (impact_sample+k*STRIDE)/HZ, "wide"


def impact(track, at, event, x):
    # Short synthetic impacts only. Timing comes from the contact log.
    rng=np.random.default_rng(round(at*RATE))
    pan=np.clip(x,-.6,.6)
    gains=np.sqrt([1-pan,1+pan])
    def tap(offset,base,level,tail):
        t=np.arange(round(RATE*.19))/RATE
        sound=rng.normal(0,.50,len(t))*np.exp(-t/.0017)
        for harmonic,vol in [(1,1),(2.63,.43),(4.76,.23)]:
            sound += vol*np.sin(2*np.pi*base*harmonic*t)*np.exp(-t/(tail/harmonic**.45))
        start=round((at+offset)*RATE)
        impulse=level*sound*(1-np.exp(-t/.0002))
        segment=track[start:start+len(t)]
        segment += impulse[:len(segment),None]*gains
    if event=="pocket":
        tap(.0,185,.38,.037)
        tap(.062,395,.28,.020)
        tap(.143,240,.19,.029)
        tap(.205,186,.075,.023)
    elif event.startswith("rail"):
        tap(0,244,.28,.026)
    elif event.startswith("tip"):
        tap(0,810,.45,.012)
        tap(.002,320,.19,.019)
    else:
        tap(0,1630,.43,.008)
        tap(.001,938,.28,.011)


def render(shots):
    with tempfile.TemporaryDirectory() as folder:
        clip = Path(folder)/"shots.mp4"
        audio = Path(folder)/"hits.wav"
        args=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
              "-s",f"{W}x{H}","-r",str(FPS),"-i","-","-vcodec","libx264","-threads","3",
              "-preset","veryfast","-pix_fmt","yuv420p","-crf","15",str(clip)]
        cues=[]
        count=0
        with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
            for i,path,events in shots:
                timing = list(timeline(i,events))
                seconds = [t+robot.STEP for t,cam in timing if cam!="detail"]
                offset = count+len(timing)-len(seconds)
                assert np.allclose(np.diff(seconds),STRIDE/HZ)
                for name,t in events:
                    k=9 if name.endswith("orb0") else 16
                    x=path[round((t-robot.STEP)*HZ),k]
                    cues.append((offset/FPS+(t-seconds[0])/SPEED,name,float(x)))
                m=display_model(i)
                d=mj.MjData(m)
                with mj.Renderer(m,H,W) as renderer:
                    for t,cam in timing:
                        d.qpos[:]=path[round(t*HZ)]
                        mj.mj_forward(m,d)
                        frame=robot.draw(renderer,d,cam)
                        proc.stdin.write(frame.tobytes())
                        count+=1
                print(WORD[i], count, flush=True)
            assert count == DURATION*FPS
        if proc.returncode: raise RuntimeError("ffmpeg failed")
        track=np.zeros((count*(RATE//FPS),2))
        for t,name,x in cues: impact(track,t,name,x)
        for delay,level in [(916,.06),(1650,.03)]:
            track[delay:]+=level*track[:-delay]
        with wave.open(str(audio),"wb") as wav:
            wav.setparams((2,2,RATE,0,"NONE",""))
            wav.writeframes((np.tanh(track)*19500).astype("<i2").tobytes())
        subprocess.run(["ffmpeg","-y","-loglevel","error","-i",str(clip),"-i",str(audio),
                        "-c:v","copy","-c:a","aac","-b:a","160k","-movflags","+faststart",
                        str(robot.ROOT/"jepa.mp4")],check=True)
        print(cues)


if __name__=="__main__":
    render(sequence())
