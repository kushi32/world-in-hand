"""Drawing a textured, shaded, spinning Earth with NumPy (no 3D engine)."""
import os
import urllib.request

import cv2
import numpy as np

TEXTURE = os.path.join("assets", "earth.jpg")
TEXTURE_URL = "https://threejs.org/examples/textures/planets/earth_atmos_2048.jpg"

# light comes from the upper left, slightly in front
LIGHT = np.array([-0.5, -0.5, 0.7])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def load_texture():
    """Download the Earth picture if needed and load it."""
    if not os.path.exists(TEXTURE):
        print("Downloading Earth texture...")
        os.makedirs("assets", exist_ok=True)
        urllib.request.urlretrieve(TEXTURE_URL, TEXTURE)
    tex = cv2.imread(TEXTURE)                    # BGR, same as the webcam
    return cv2.resize(tex, (1024, 512))          # smaller = faster


def draw_globe(frame, tex, cx, cy, r, angle):
    """Draw a spinning Earth of radius r centred at (cx, cy)."""
    r = int(r)
    if r < 2:
        return
    tex_h, tex_w = tex.shape[:2]

    # a grid of points from -1 to 1 covering the globe's square
    ys, xs = np.mgrid[-r:r + 1, -r:r + 1] / r
    inside = xs ** 2 + ys ** 2 <= 1.0            # only the round part
    zs = np.sqrt(np.clip(1.0 - xs ** 2 - ys ** 2, 0, None))   # how far it bulges out

    # spin around the vertical axis
    c, s = np.cos(angle), np.sin(angle)
    x_rot = xs * c + zs * s
    z_rot = -xs * s + zs * c

    # point on the sphere -> longitude / latitude -> pixel in the texture
    lon = np.arctan2(x_rot, z_rot)               # -pi .. pi
    lat = np.arcsin(np.clip(-ys, -1, 1))         # -pi/2 .. pi/2
    u = ((lon / (2 * np.pi) + 0.5) * (tex_w - 1)).astype(int)
    v = ((0.5 - lat / np.pi) * (tex_h - 1)).astype(int)
    colour = tex[v, u].astype(np.float32)

    # shading: brighter where the surface faces the light
    light = xs * LIGHT[0] + ys * LIGHT[1] + zs * LIGHT[2]
    shade = 0.3 + 0.9 * np.clip(light, 0, 1)
    colour = np.clip(colour * shade[..., None], 0, 255).astype(np.uint8)

    # paste onto the frame (cut off any part outside the screen)
    h, w = frame.shape[:2]
    x0, y0 = int(cx) - r, int(cy) - r
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + 2 * r + 1, w), min(y0 + 2 * r + 1, h)
    if fx0 >= fx1 or fy0 >= fy1:
        return                                   # completely off screen

    gx0, gy0 = fx0 - x0, fy0 - y0
    gx1, gy1 = gx0 + (fx1 - fx0), gy0 + (fy1 - fy0)
    region = frame[fy0:fy1, fx0:fx1]
    mask = inside[gy0:gy1, gx0:gx1]
    region[mask] = colour[gy0:gy1, gx0:gx1][mask]
