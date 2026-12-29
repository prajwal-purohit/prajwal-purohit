import ctypes, time, math, os, sys, argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import render
D=Path(__file__).parent
lib=ctypes.CDLL(str(D/'raster.so'))
fp=ctypes.POINTER(ctypes.c_float);ip=ctypes.POINTER(ctypes.c_int32);bp=ctypes.POINTER(ctypes.c_uint8)
lib.render_mesh.argtypes=[fp,fp,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,bp,fp]
K=2
class Smooth3D(render.Scene):
 def __init__(self):
  super().__init__();self.vs=[];self.fs=[];self.colors=[];self.count=0
 def mesh(self,verts,faces,color,center=None):
  v=np.asarray(verts,dtype=np.float32);f=np.asarray(faces,dtype=np.int32)
  tri=v[f];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);nlen=np.linalg.norm(n,axis=1)
  if center is not None:
   flip=(n*(tri.mean(axis=1)-center)).sum(axis=1)<0
   f=f.copy();f[flip]=f[flip][:,[0,2,1]];n[flip]*=-1
  vn=np.zeros_like(v)
  # Area-weighted vertex normals, smooth surfaces and real z depth instead of painter's sorting.
  for j in range(3):np.add.at(vn,f[:,j],n)
  vn/=np.maximum(np.linalg.norm(vn,axis=1)[:,None],1.e-8)
  diff=np.maximum(0,vn@render.LIGHT);rim=np.maximum(0,vn@render.RIM)
  view=render.CAM-v;view/=np.maximum(np.linalg.norm(view,axis=1)[:,None],1.e-8)
  half=view+render.LIGHT;half/=np.maximum(np.linalg.norm(half,axis=1)[:,None],1.e-8)
  spec=np.maximum(0,(vn*half).sum(axis=1))**22
  shade=.69+.28*diff+.10*rim
  c=np.clip(np.array(color)[None,:]*shade[:,None]+18*spec[:,None],0,255).astype(np.float32)
  self.vs.append(v);self.fs.append(f+self.count);self.colors.append(c);self.count+=len(v)
 def render(self,bg):
  v=np.concatenate(self.vs);f=np.ascontiguousarray(np.concatenate(self.fs),dtype=np.int32);c=np.ascontiguousarray(np.concatenate(self.colors),dtype=np.float32)
  pts,d=render.project(v)
  visible=(d[f]>.1).all(axis=1);f=np.ascontiguousarray(f[visible],dtype=np.int32)
  coords=np.ascontiguousarray(np.column_stack((pts*K,1/np.maximum(d,1e-5))),np.float32)
  w=render.W*K;h=render.H*K
  out=np.zeros((h,w,4),np.uint8);db=np.zeros((h,w),np.float32)
  lib.render_mesh(coords.ctypes.data_as(fp),c.ctypes.data_as(fp),f.ctypes.data_as(ip),len(f),w,h,out.ctypes.data_as(bp),db.ctypes.data_as(fp))
  im=bg.copy().convert('RGBA')
  sh=Image.new('RGBA',(render.W,render.H),(0,0,0,0));draw=ImageDraw.Draw(sh)
  for pt,r,a in self.shadows:
   x,y=pt
   for k in range(4,0,-1):
    rr=r*(.7+k*.12);draw.ellipse((x-rr,y-rr*.20,x+rr,y+rr*.20),fill=(0,22,9,int(a*130/k)))
  im=Image.alpha_composite(im,sh)
  overlay=Image.fromarray(out,'RGBA').resize(im.size,Image.Resampling.LANCZOS)
  im=Image.alpha_composite(im,overlay)
  draw=ImageDraw.Draw(im)
  for (x,y),label,color,sz in self.labels:
   if sz>=5:draw.text((x,y),label,font=render.getfont(sz),fill=tuple(color),anchor='mm')
  return im.convert('RGB')
render.Scene=Smooth3D
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--frames');ap.add_argument('--out',default=str(D/'smooth'));args=ap.parse_args()
 out=Path(args.out);out.mkdir(exist_ok=True);bg=render.load_background()
 ts=[float(x) for x in args.frames.split(',')] if args.frames else [i/render.FPS for i in range(int(render.FPS*render.SECONDS))]
 start=time.time()
 for i,t in enumerate(ts):
  frame=render.frame(bg,t)
  # Cinematic 3D camera crop gently follows the scorer and jersey.
  u=render.smooth((t-3.15)/1.7)*(1-render.smooth((t-7.65)/1.25))
  zoom=1+.48*u;hw=render.W/(2*zoom);hh=render.H/(2*zoom)
  cx=render.W/2+17*u;cy=render.H/2+20*u
  frame=frame.crop((round(cx-hw),round(cy-hh),round(cx+hw),round(cy+hh))).resize((render.W,render.H),Image.Resampling.LANCZOS)
  frame.save(out/f'{i:04d}.png')
  if i%16==0:print(f'{i+1}/{len(ts)} frames {time.time()-start:.1f}s',flush=True)
 print('DONE',len(ts),round(time.time()-start,1),flush=True)
