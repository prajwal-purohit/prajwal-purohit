#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
extern "C" void render_mesh(const float* xyzd,const float* rgb,const int* tr,int nf,int w,int h,uint8_t* out,float* db){
  for(int f=0;f<nf;f++){
    int i=tr[3*f],j=tr[3*f+1],k=tr[3*f+2];
    float ax=xyzd[3*i],ay=xyzd[3*i+1],az=xyzd[3*i+2],bx=xyzd[3*j],by=xyzd[3*j+1],bz=xyzd[3*j+2],cx=xyzd[3*k],cy=xyzd[3*k+1],cz=xyzd[3*k+2];
    float den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);if(std::abs(den)<1e-5)continue;
    int l=std::max(0,(int)std::floor(std::min({ax,bx,cx}))),r=std::min(w-1,(int)std::ceil(std::max({ax,bx,cx})));
    int u=std::max(0,(int)std::floor(std::min({ay,by,cy}))),d=std::min(h-1,(int)std::ceil(std::max({ay,by,cy})));
    for(int y=u;y<=d;y++){for(int x=l;x<=r;x++){
      float xx=x+.5f,yy=y+.5f,a=((by-cy)*(xx-cx)+(cx-bx)*(yy-cy))/den,b=((cy-ay)*(xx-cx)+(ax-cx)*(yy-cy))/den,c=1.f-a-b;
      if(a<-.0001f||b<-.0001f||c<-.0001f)continue;
      float z=a*az+b*bz+c*cz;int idx=y*w+x;if(z<=0||z<=db[idx])continue;db[idx]=z;
      a=a*az/z;b=b*bz/z;c=c*cz/z;
      for(int ch=0;ch<3;ch++){float v=a*rgb[3*i+ch]+b*rgb[3*j+ch]+c*rgb[3*k+ch];out[4*idx+ch]=(uint8_t)std::clamp(v,0.f,255.f);}
      out[4*idx+3]=255;
    }}
  }
}
