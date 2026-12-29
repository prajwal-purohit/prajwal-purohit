# Procedural 3D football animation

The profile banner is a pre-rendered looping WebP, produced from solid three-dimensional character and prop meshes. The software renderer projects actual 3D vertices with a perspective camera, smooth vertex shading, depth buffering and antialiasing. The rig uses articulated limbs and two-bone knee positioning; the free kick uses a curved projectile trajectory, timed defensive reactions and a goal-net response. The stadium background is an original generated illustration. The players are stylised models, not photorealistic scans.

To reproduce the animation, install Python 3 with NumPy and Pillow, a C++17 compiler and FFmpeg. From this directory:

```sh
g++ -O3 -shared -fPIC -std=c++17 raster.cpp -o raster.so
OPENBLAS_NUM_THREADS=1 python render_parallel.py
ffmpeg -framerate 15 -i final/%04d.png -vf scale=640:-1 -c:v libwebp_anim -lossless 0 -compression_level 5 -q:v 78 -loop 0 football-3d.webp
```

The old SVG animation is retained separately. GitHub displays the rendered image without running scripts or requiring a 3D engine.
