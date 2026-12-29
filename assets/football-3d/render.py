import argparse, math, os, time
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
W,H=720,312
FPS=15
SECONDS=9.25
F=850.
CAM=np.array([0.,0.,2.17])
TILT=.020
FORWARD=np.array([0.,math.cos(TILT),-math.sin(TILT)])
UP=np.array([0.,math.sin(TILT),math.cos(TILT)])
RIGHT=np.array([1.,0.,0.])
LIGHT=np.array([-.42,-.55,.78]);LIGHT/=np.linalg.norm(LIGHT)
RIM=np.array([.50,.45,.74]);RIM/=np.linalg.norm(RIM)
WHITE=(236,238,247); PURPLE=(103,69,156); NAVY=(42,60,106); RED=(180,55,69)
GOLD=(232,177,45);SKIN=(176,118,80);HAIR=(49,32,24);BEARD=(66,39,26)
BASE=Path(__file__).resolve().parent
def rgb(c):return np.array(c,dtype=float)
def norm(v):
 n=np.linalg.norm(v);return v/n if n>1.e-8 else np.array([0.,0.,1.])
def rz(a):
 c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def ry(a):
 c,s=np.cos(a),np.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rx(a):
 c,s=np.cos(a),np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def lerp(t,keys):
 if t<=keys[0][0]:return np.array(keys[0][1],dtype=float)
 for (ta,a),(tb,b) in zip(keys,keys[1:]):
  if t<=tb:return np.array(a)+(np.array(b)-np.array(a))*smooth((t-ta)/(tb-ta))
 return np.array(keys[-1][1],dtype=float)
def project(v):
 v=np.asarray(v)-CAM
 d=v@FORWARD
 return np.stack((W/2+F*(v@RIGHT)/d,H/2-F*(v@UP)/d),axis=-1), d
@lru_cache(None)
def sphere_mesh(nlat,nlon):
 # Closed, consistently outward-wound sphere triangulation.
 v=[]
 for i in range(nlat+1):
  a=math.pi*i/nlat
  for j in range(nlon):
   b=2*math.pi*j/nlon;v.append([math.sin(a)*math.cos(b),math.sin(a)*math.sin(b),math.cos(a)])
 faces=[]
 for i in range(nlat):
  for j in range(nlon):
   a=i*nlon+j;b=i*nlon+(j+1)%nlon;c=(i+1)*nlon+j;d=(i+1)*nlon+(j+1)%nlon
   if i>0: faces.append([a,c,b])
   if i<nlat-1:faces.append([b,c,d])
 v=np.array(v);f=np.array(faces)
 tri=v[f];nn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
 flip=(nn*tri.mean(axis=1)).sum(axis=1)<0
 f[flip]=f[flip][:,[0,2,1]]
 return v,f
class Scene:
 def __init__(self):
  self.polys=[];self.z=[];self.cols=[];self.labels=[];self.shadows=[]
 def mesh(self,verts,faces,color,center=None):
  v=np.asarray(verts,dtype=float); f=np.asarray(faces,dtype=int)
  pts, depths=project(v)
  tri=v[f];cent=tri.mean(axis=1)
  n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);ln=np.linalg.norm(n,axis=1)
  n=n/np.maximum(ln[:,None],1e-9)
  if center is not None:
   back=(n*(cent-center)).sum(axis=1)<0;n[back]*=-1
  vis=(n*(CAM-cent)).sum(axis=1)>0
  vis&=(depths[f]>0.1).all(axis=1)
  if not vis.any():return
  f=f[vis];n=n[vis];cent=cent[vis]
  diff=np.maximum(0,n@LIGHT);rim=np.maximum(0,n@RIM)
  view=(CAM-cent);view/=np.maximum(np.linalg.norm(view,axis=1)[:,None],1.e-8)
  half=view+LIGHT;half/=np.maximum(np.linalg.norm(half,axis=1)[:,None],1.e-8)
  spec=np.maximum(0,(n*half).sum(axis=1))**19
  shade=.52+.44*diff+.12*rim
  c=np.clip(rgb(color)[None,:]*shade[:,None]+30*spec[:,None],0,255).astype(np.uint8)
  self.polys.append(pts[f]);self.z.append(depths[f].mean(axis=1));self.cols.append(c)
 def ell(self,at,r,color,R=None,lod=0):
  v,f=sphere_mesh(11 if lod==0 else 7,20 if lod==0 else 12)
  rot=np.eye(3) if R is None else R
  a=np.asarray(at);w=(v*np.asarray(r))@rot.T+a
  self.mesh(w,f,color,a)
 def label(self,world,text,color,size):
  pos,_=project(np.array(world))
  self.labels.append((tuple(pos),text,color,int(size)))
 def shadow(self,world,r,opacity=.24):
  pt,d=project(np.array(world));self.shadows.append((pt,F*r/d,opacity))
 def render(self,bg):
  im=bg.copy().convert('RGB')
  # Low soft-contact shadows anchored to the actual ground plane.
  sh=Image.new('RGBA',(W,H),(0,0,0,0));d=ImageDraw.Draw(sh)
  for pt,r,a in self.shadows:
   x,y=pt
   for k in range(4,0,-1):
    rr=r*(.7+k*.12);d.ellipse((x-rr,y-rr*.20,x+rr,y+rr*.20),fill=(0,22,9,int(a*130/k)))
  im=Image.alpha_composite(im.convert('RGBA'),sh).convert('RGB')
  polys=np.concatenate(self.polys);dep=np.concatenate(self.z);col=np.concatenate(self.cols)
  order=np.argsort(dep)[::-1]
  draw=ImageDraw.Draw(im)
  pp=np.rint(polys).astype(np.int16)
  for i in order:
   xy=pp[i];draw.polygon(tuple(map(tuple,xy.tolist())),fill=tuple(col[i].tolist()))
  for (x,y),label,c,sz in self.labels:
   if sz<5:continue
   font=getfont(sz)
   draw.text((x,y),label,font=font,fill=c,anchor='mm',stroke_width=0)
  return im
@lru_cache(None)
def getfont(size):
 for path in ('/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'):
  try:return ImageFont.truetype(path,size)
  except OSError:pass
 return ImageFont.load_default()
def bone_basis(delta):
 z=norm(delta);a=np.array([0.,1.,0.])
 if abs(np.dot(a,z))>.94:a=np.array([1.,0.,0.])
 x=norm(np.cross(a,z));y=np.cross(z,x)
 return np.column_stack((x,y,z))
def knee_ik(a,b,forward):
 delta=b-a;dist=np.linalg.norm(delta);u=norm(delta)
 bend=forward-np.dot(forward,u)*u
 if np.linalg.norm(bend)<.05:bend=np.array([0.,0.,-1.])-u*np.dot(np.array([0.,0.,-1.]),u)
 bend=norm(bend);h=math.sqrt(max(0,.45**2-(min(dist,.899)*.5)**2))
 return (a+b)/2+bend*h
class Player:
 def __init__(self,scene,root,yaw,kit=WHITE,trim=PURPLE,skin=SKIN,hair=HAIR,number=None,hero=False,roll=0,scale=1.,lod=1):
  self.s=scene;self.p=np.array(root);self.R=ry(roll)@rz(yaw);self.kit=kit;self.trim=trim;self.skin=skin;self.hair=hair;self.number=number;self.hero=hero;self.scale=scale;self.lod=lod
 def w(self,p):return self.p+self.R@(np.array(p)*self.scale)
 def e(self,p,r,c,R=None):
  rot=self.R if R is None else self.R@R
  self.s.ell(self.w(p),np.array(r)*self.scale,c,rot,self.lod)
 def capsule(self,a,b,r,color,r2=None):
  a=np.asarray(a);b=np.asarray(b)
  self.e((a+b)/2,(r,r if r2 is None else r2,np.linalg.norm(b-a)/2+r*.62),color,bone_basis(b-a))
 def torso(self,lean=0):
  # Continuous sculpted jersey mesh: no stacked chest spheres.
  rings=[(.88,.151,.114),(.94,.211,.141),(1.02,.221,.147),(1.14,.222,.147),(1.25,.243,.152),(1.37,.27,.157),(1.46,.274,.148),(1.50,.235,.129),(1.55,.123,.103),(1.565,.095,.083)]
  n=32 if self.hero else 18;verts=[]
  for z,x,y in rings:
   for i in range(n):
    ang=2*math.pi*i/n;v=np.array([x*math.cos(ang),y*math.sin(ang),z-1.15]);v=rx(lean)@v+np.array([0,0,1.15]);verts.append(self.w(v))
  faces=[]
  for row in range(len(rings)-1):
   for i in range(n):
    a=row*n+i;b=row*n+(i+1)%n;c=(row+1)*n+i;d=(row+1)*n+(i+1)%n
    faces.extend([(a,b,c),(b,d,c)])
  self.s.mesh(np.array(verts),np.array(faces),self.kit,self.w((0,0,1.2)))
 def beard_surface(self):
  # Anatomical jaw patch using a continuous curved surface instead of a bulky beard sphere.
  n=30;m=10;v=[]
  for j in range(m+1):
   u=j/m
   for i in range(n+1):
    angle=-1.76+3.52*i/n
    zz=1.545+(1.716+.053*abs(math.sin(angle)) -1.545)*u
    r=math.sqrt(max(0,1-((zz-1.68)/.157)**2))
    x=.178*r*math.sin(angle);y=-.177*r*math.cos(angle)-.007
    v.append(self.w((x,y,zz)))
  faces=[]
  for j in range(m):
   for i in range(n):
    a=j*(n+1)+i;b=a+1;c=a+n+1;d=c+1;faces.extend([(a,b,c),(b,d,c)])
  self.s.mesh(np.array(v),np.array(faces),(72,46,34),self.w((0,0,1.68)))
 def head(self,tilt=0):
  # A sculpted head, separate ears, natural-sized eyes and closed lips.
  # Whole face and hair are solid 3-D geometry, not a billboard.
  c=np.array([0,0,1.80]);skin=self.skin
  self.e(c,(.211,.193,.263),skin,rx(tilt))
  self.e((0,-.008,1.68),(.176,.175,.155),skin)
  for sign in [-1,1]:
   self.e((sign*.209,.002,1.78),(.042,.038,.073),skin)
   self.e((sign*.231,-.013,1.775),(.009,.017,.040),tuple(max(0,x-23) for x in skin))
  if self.hero:
   # Real lower beard geometry tracks the jaw silhouette as it rotates.
   self.beard_surface()
   self.e((0,-.173,1.705),(.067,.010,.015),BEARD)
   self.e((0,-.184,1.681),(.055,.013,.010),tuple(int(x*.84) for x in skin))
   self.e((0,-.196,1.681),(.049,.005,.003),(80,40,32))
  else:
   self.e((0,-.181,1.695),(.054,.014,.006),(95,48,33))
  # small nose and bridge
  self.e((0,-.171,1.785),(.032,.048,.058),skin)
  self.e((0,-.198,1.765),(.040,.038,.029),skin)
  for sign in [-1,1]:
   ex=sign*.087
   # recessed orbital socket, almond-sized white, chestnut iris and pupil
   self.e((ex,-.178,1.831),(.057,.019,.035),tuple(max(0,x-14) for x in skin))
   self.e((ex,-.191,1.827),(.043,.012,.018),(230,224,215))
   self.e((ex+.007,-.202,1.827),(.016,.009,.018),(79,48,30))
   self.e((ex+.007,-.211,1.828),(.008,.005,.011),(23,20,18))
   self.e((ex+.001,-.216,1.835),(.004,.003,.005),(250,247,235))
   self.capsule((ex-.042,-.186,1.866),(ex+.044,-.184,1.875),.013,self.hair,.011)
  # Swept hair made from layered sculptural volume; identical front/back surface
  self.e((0,.040,1.940),(.222,.198,.188),self.hair,rx(-.14))
  self.e((0,.140,1.865),(.215,.112,.171),self.hair)
  # sculpted quiff and ridges
  for i in range(7 if self.hero else 3):
   u=i/(6 if self.hero else 2);x=-.15+.30*u;z=2.045+.021*math.sin(u*math.pi)
   self.e((x,-.065+.045*u,z),(.079,.148,.065),tuple(min(255,int(k*(1.05+u*.08))) for k in self.hair),rz(-.36),)
  if self.hero:
   self.e((-.145,.04,1.924),(.078,.177,.116),self.hair,ry(-.19))
   self.e((.146,.022,1.912),(.067,.16,.1),self.hair,ry(.21))
 def build(self,feet,arms,lean=0):
  # Exact shared joints: two-bone knee solution maintains continuous limbs.
  self.s.shadow((self.p[0],self.p[1],.006),.40*self.scale)
  self.torso(lean)
  self.e((0,0,.925),(.212,.149,.115),self.kit)
  self.e((0,0,1.57),(.092,.088,.108),self.skin)
  self.e((0,0,1.54),(.114,.105,.024),self.trim)
  for side in [-1,1]:
   j=0 if side==-1 else 1; hip=np.array([side*.132,0,.928])
   ankle=np.array(feet[j],float); knee=knee_ik(hip,ankle,np.array([0.,-1.,0.]))
   self.capsule(hip,hip+(knee-hip)*.63,.119,self.kit,.125)
   self.capsule(hip+(knee-hip)*.58,knee,.085,self.skin,.085)
   # shorts piping, subtle 3D stripe at side
   a=hip+np.array([side*.106,0,0]);b=hip+(knee-hip)*.60+np.array([side*.087,0,0])
   self.capsule(a,b,.017,self.trim)
   self.e(knee,(.082,.080,.073),self.skin)
   self.capsule(knee,ankle,.070,self.kit,.073)
   self.e(knee+(ankle-knee)*.17,(.078,.080,.027),self.trim)
   bootc=ankle+np.array([0,-.055,-.032])
   self.e(bootc,(.086,.153,.063),(105,113,127),rx(-.17 if ankle[2]>.25 else 0))
   self.e(bootc+np.array([0,-.006,-.047]),(.085,.148,.021),(225,97,40))
   for fx in [-.045,.045]:
    self.e(bootc+np.array([fx,-.08,-.063]),(.019,.026,.014),(36,39,43))
   shoulder=np.array([side*.257,0,1.455]);elbow=np.array(arms[j][0]);hand=np.array(arms[j][1])
   self.capsule(shoulder,shoulder+(elbow-shoulder)*.58,.091,self.kit)
   # shoulder stripes in purple for home kit
   for k in range(3):
    offset=np.array([side*(.064+k*.008),-.035+k*.031,0])
    self.capsule(shoulder+offset,shoulder+(elbow-shoulder)*.42+offset,.008,self.trim)
   self.capsule(shoulder+(elbow-shoulder)*.51,elbow,.057,self.skin)
   self.e(elbow,(.059,.060,.062),self.skin)
   self.capsule(elbow,hand,.051,self.skin)
   self.e(hand,(.061,.042,.073),self.skin,bone_basis(hand-elbow))
  self.head()
  # Project jersey lettering only when the relevant jersey surface faces camera.
  face=self.R@np.array([0.,-1.,0.]);towards=norm(CAM-self.p)
  if np.dot(face,towards)<-.63 and self.number is not None:
   pt=self.w((0,.167,1.23));_,dep=project(pt)
   self.s.label(pt,str(self.number),self.trim,max(8,F*.18*self.scale/dep))
   if self.hero:
    self.s.label(self.w((0,.17,1.43)),"PRAJWAL",self.trim,max(6,F*.098*self.scale/dep))
  elif np.dot(face,towards)>.48 and self.hero:
   pt=self.w((0,-.168,1.23));_,dep=project(pt)
   self.s.label(pt,"Emirates",self.trim,max(5,F*.075*self.scale/dep))
   # Crown-like chest badge physically attached to surface
   self.e((.13,-.154,1.43),(.035,.013,.039),(221,184,56))
   self.e((.13,-.168,1.43),(.025,.008,.025),(43,74,140))
def neutral():
 return [[-.17,-.025,.09],[.17,.035,.09]],[[[-.35,-.035,1.17],[-.34,-.04,.95]],[[.35,.02,1.17],[.34,-.06,.95]]]
def arms_for(spread=0,raise_=0,swing=0):
 return [[[-.36-spread*.24,-.06+swing*.16,1.19+raise_*.52],[-.39-spread*.45,-.10+swing*.22,.94+raise_*.91]],[[.36+spread*.24,-.06-swing*.16,1.19+raise_*.52],[.39+spread*.45,-.10-swing*.22,.94+raise_*.91]]]
def goal(scene):
 # Actual 3-dimensional goal and mesh net. Tubular frame, depth and crossbar.
 cx=5.6;yy=26.1;left=cx-3.66;right=cx+3.66;h=2.44;deep=1.9
 def rod(a,b,r=.053,c=(246,244,235)):
  a=np.array(a);b=np.array(b);scene.ell((a+b)/2,(r,r,np.linalg.norm(b-a)/2+r*.3),c,bone_basis(b-a),1)
 rod((left,yy,0),(left,yy,h));rod((right,yy,0),(right,yy,h));rod((left,yy,h),(right,yy,h))
 for x in [left,right]:
  rod((x,yy,h),(x,yy+deep,2.05),.028,(204,211,216));rod((x,yy+deep,2.05),(x,yy+deep,0),.027,(204,211,216))
 rod((left,yy+deep,2.05),(right,yy+deep,2.05),.026,(204,211,216))
 # Thin actual 3D meshes are expensive, use projection for net threads behind models.
 return (left,right,yy,deep,h)
def net_bg(im,t):
 # Project 3D net into the backplate, with a physically damped ripple near impact.
 draw=ImageDraw.Draw(im); left,right,yy,deep,h=1.94,9.26,26.1,1.9,2.44
 impact=3.09;dt=max(0,t-impact)
 bulge=0 if t<impact else .30*math.exp(-5*dt)*math.sin(16*dt)
 def pl(points):
  pts,_=project(np.array(points));draw.line([tuple(p) for p in pts],fill=(180,189,192),width=1)
 for x in np.linspace(left,right,21):
  p=math.exp(-((x-7.05)/1.1)**2)*bulge
  pl([[x,yy,h],[x,yy+deep+p,2.05],[x,yy+deep+p,0]])
 for z in np.linspace(.15,2.04,11):
  pl([[left,yy+deep,z],[5.6,yy+deep+bulge,z],[right,yy+deep,z]])
 for x in [left,right]:
  for z in np.linspace(.05,2.0,10):pl([[x,yy,z],[x,yy+deep,z]])
def ball(scene,t):
 start=np.array([.16,15.6,.13]);target=np.array([7.25,26.8,1.70]);shot=2.25;impact=3.09
 if t<shot:p=start;ang=0
 elif t<impact:
  u=(t-shot)/(impact-shot);e=(1-math.exp(-.36*u))/(1-math.exp(-.36))
  p=start+(target-start)*e;p[2]=start[2]+(target[2]-start[2])*u+4*1.54*u*(1-u)
  ang=4.1*u
 elif t<4.05:
  u=t-impact;p=target+np.array([.10*math.exp(-5*u)*math.sin(18*u),.20*math.exp(-6*u)*math.sin(18*u),0.])
  fall=.57
  if u<fall:p[2]=max(.13,target[2]-(target[2]-.13)*(u/fall)**2)
  else:p[2]=.13+.18*abs(math.sin((u-fall)*14))*math.exp(-6*(u-fall))
  ang=4.1+1.1*(1-math.exp(-5*u))
 elif t<8.8:p=np.array([7.25,26.8,.13]);ang=5.2
 else:p=start;ang=0
 rad=.135;scene.shadow((p[0],p[1],.005),rad*1.1,.48 if p[2]<.3 else .13)
 # Pattern is painted on the actual sphere faces, and rotates with the ball.
 v,f=sphere_mesh(12,24);R=rz(ang)@rx(ang*.65);verts=(v*rad)@R.T+p
 cent=v[f].mean(axis=1);dark=((np.sin(cent[:,0]*11)+np.cos(cent[:,1]*10)+np.cos(cent[:,2]*11))>1.18)
 scene.mesh(verts,f[~dark],(247,246,236),p);scene.mesh(verts,f[dark],(38,55,102),p)
def hero_pose(t):
 # root progression: approach, strike, recover, celebrate, then reset while fading.
 root=lerp(t,[(0,[-2.55,14.8,0]),(.64,[-2.55,14.8,0]),(1.10,[-2.25,15.22,0]),(1.55,[-1.55,15.32,0]),(1.94,[-.86,15.40,0]),(2.25,[-.63,15.46,0]),(2.65,[-.40,15.48,0]),(3.1,[-.32,15.48,0]),(3.65,[-.10,15.1,0]),(4.2,[.24,14.7,0]),(5.13,[.60,14.50,0]),(5.8,[.60,14.50,0]),(7.85,[.60,14.5,0]),(9.25,[-2.55,14.8,0])])
 a=float(lerp(t,[(0,[.64]),(.6,[.64]),(1.1,[1.39]),(2.3,[1.49]),(2.75,[1.15]),(3.5,[.6]),(4.12,[.55]),(5.13,[math.pi]),(7.85,[math.pi]),(8.75,[.97]),(9.25,[.64])])[0])
 normal,_=neutral();f=np.array(normal,float);spread=0;raise_=0;swing=0
 if .64<t<1.99:
  u=(t-.64)/1.35;phase=2*math.pi*1.75*u
  for j in range(2):
   ph=phase+j*math.pi;f[j,1]=.28*math.cos(ph);f[j,2]=.09+.14*max(0,math.sin(ph))
  swing=.75*math.sin(phase)
  root[2]=.035*(1-math.cos(phase*2));root[2]=max(0,root[2])
 elif 1.99<=t<=2.69:
  f=np.array(lerp(t,[(1.99,[[-.17,-.15,.09],[.17,.43,.24]]),(2.10,[[-.18,-.22,.09],[.17,.57,.29]]),(2.25,[[-.18,-.22,.09],[.16,-.75,.19]]),(2.40,[[-.18,-.22,.09],[.16,-.60,.48]]),(2.55,[[-.17,-.03,.09],[.17,-.18,.18]]),(2.69,normal)]))
  # right instep touches ball at 2.25; opposite arm counterbalances
  spread=.5; swing=-.6
 elif 3.1<=t<4.2:
  phase=(t-3.1)*2*math.pi*2
  for j in range(2):
   ph=phase+j*math.pi;f[j,1]=.22*math.cos(ph);f[j,2]=.09+.12*max(0,math.sin(ph))
  swing=.55*math.sin(phase);raise_=.28*smooth((t-3.3)/.9)
 elif 4.2<=t<=5.13:
  u=(t-4.2)/.93;root[2]=4*.58*u*(1-u);f=np.array([[-.17-.12*u,.02,.09+.11*math.sin(math.pi*u)],[.17+.12*u,-.03,.09+.1*math.sin(math.pi*u)]])
  raise_=math.sin(math.pi*min(1,u*.80));spread=.45+.35*u
 elif 5.13<t<7.85:
  f=np.array([[-.29,.025,.09],[.29,.025,.09]])
  root[2]=-.035*math.exp(-7*(t-5.13))*math.sin(20*(t-5.13));spread=.83
 elif t>=7.85:
  u=smooth((t-7.85)/1.4);f=np.array([[-.29+.12*u,.025,.09],[.29-.12*u,.025,.09]])
  spread=.83*(1-u);swing=.15*math.sin(u*math.pi*4)
 return root,a,f,arms_for(spread,raise_,swing)
def frame(bg,t):
 im=bg.copy();net_bg(im,t);s=Scene();goal(s)
 pos,a,f,arms=hero_pose(t)
 Player(s,pos,a,skin=(184,124,85),hair=(52,34,26),number=7,hero=True,scale=1.12,lod=0).build(f,arms)
 for j,(x,y,skin,hair,no) in enumerate([(-5.4,18.5,(210,153,118),(47,31,22),4),(-4.1,19.5,(145,87,52),(26,21,20),12),(-2.85,20.4,(216,163,117),(97,66,37),19)]):
  f,_=neutral();q=max(0,min(1,(t-3.14-j*.08)/.60));jump=.14*4*q*(1-q) if t>=3.14+j*.08 else 0
  cheer=.8*smooth((t-3.15)/.5)*(1-smooth((t-5.7)/.9))
  Player(s,(x,y,jump),.35,skin=skin,hair=hair,number=no,scale=1.0).build(f,arms_for(.45*cheer,cheer,0))
 for j in range(4):
  x=2.4+j*.52;y=21.3+(j%2)*.06;q=max(0,min(1,(t-2.34-j*.022)/.64));z=.31*4*q*(1-q) if t>=2.34+j*.022 else 0
  f,_=neutral();arms=[[[ -.28,-.12,1.21],[-.09,-.23,1.03]],[[.28,-.13,1.21],[.08,-.23,1.02]]]
  Player(s,(x,y,z),-.25,kit=NAVY,trim=RED,skin=[(182,119,79),(213,157,112),(118,77,53),(191,129,81)][j],hair=HAIR,number=5+j,scale=1.0).build(f,arms)
 # Goalkeeper tracks kick and dives in 3-D with arms stretched to intercept, but misses.
 q=smooth((t-2.50)/.13);d=smooth((t-2.63)/.62)
 if t<2.63: kx=5.45;kz=0.;roll=0.
 elif t<3.25:
  u=(t-2.63)/.62;kx=5.45+1.25*u;kz=.37*4*u*(1-u);roll=math.radians(60)*u
 elif t<3.80:kx=6.70;kz=.08;roll=math.radians(60)
 else:
  u=smooth((t-3.80)/.65);kx=6.70-1.25*u;kz=.08*(1-u);roll=math.radians(60)*(1-u)
 f,_=neutral();ka=arms_for(.72*d,.80*d)
 Player(s,(kx,25.65,kz),0.,kit=GOLD,trim=(68,48,30),skin=(183,123,92),hair=(43,29,21),number=1,roll=roll,scale=1.03).build(f,ka)
 ball(s,t)
 return s.render(im)
def load_background():
 p=BASE/'stadium.jpg'
 if not p.exists():p=Path('/tmp/prajwal-natural/stadium.jpg')
 im=Image.open(p).convert('RGB')
 # stadium grass starts about 72% of image; reposition vanishing line to y=211.
 yy=round(im.height*.72)
 out=Image.new('RGB',(W,H))
 out.paste(im.crop((0,0,im.width,yy)).resize((W,211),Image.Resampling.LANCZOS),(0,0))
 out.paste(im.crop((0,yy,im.width,im.height)).resize((W,H-211),Image.Resampling.LANCZOS),(0,211))
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--frames',default='');ap.add_argument('--out',default=str(BASE/'frames'));args=ap.parse_args()
 out=Path(args.out);out.mkdir(exist_ok=True,parents=True);bg=load_background()
 ts=[float(x) for x in args.frames.split(',')] if args.frames else [i/FPS for i in range(int(FPS*SECONDS))]
 t0=time.time()
 for i,t in enumerate(ts):
  frame(bg,t).save(out/f'{i:04d}.png')
  if i%16==0:print(f'{i+1}/{len(ts)} frames, {time.time()-t0:.1f}s',flush=True)
 print(f'RENDERED {len(ts)} frames in {time.time()-t0:.2f}s')
if __name__=='__main__':main()
