import os,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import render,smooth_render
from PIL import Image
D=Path(__file__).parent;OUT=D/'final';OUT.mkdir(exist_ok=True)
BG=render.load_background()
def one(i):
 t=i/render.FPS;im=render.frame(BG,t)
 u=render.smooth((t-3.15)/1.7)*(1-render.smooth((t-7.65)/1.25))
 zoom=1+.52*u;hw=render.W/(2*zoom);hh=render.H/(2*zoom)
 cx=render.W/2+17*u;cy=render.H/2+20*u
 im=im.crop((round(cx-hw),round(cy-hh),round(cx+hw),round(cy+hh))).resize((render.W,render.H),Image.Resampling.LANCZOS)
 # At the replay transition fade the scene briefly rather than teleporting the ball.
 if 8.62<t<8.96:
  f=.30*(1-abs(t-8.79)/.17);im=Image.blend(im,Image.new('RGB',im.size,(15,20,29)),max(0,f))
 im.save(OUT/f'{i:04d}.png',compress_level=3)
 return i
if __name__=='__main__':
 n=int(render.FPS*render.SECONDS);start=time.time()
 with ProcessPoolExecutor(max_workers=6) as ex:
  for j,f in enumerate(as_completed([ex.submit(one,i) for i in range(n)])):
   f.result()
   if j%15==0:print(f'{j+1}/{n} renders completed {time.time()-start:.1f}s',flush=True)
 print('DONE',n,round(time.time()-start,1),flush=True)
