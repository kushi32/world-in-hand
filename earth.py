"""Drawing a textured, shaded, spinning Earth with NumPy (no 3D engine)."""
import os
import urllib.request

import cv2
import numpy as np

TEXTURE = os.path.join("assets", "earth.jpg")
TEXTURE_URL = "https://threejs.org/examples/textures/planets/earth_atmos_2048.jpg"
NIGHT = os.path.join("assets", "earth_night.png")
NIGHT_URL = "https://threejs.org/examples/textures/planets/earth_lights_2048.png"
NIGHT_STRENGTH = 1.5    # how bright the city lights are

# sunlight comes from the left, so the right side of the Earth is night
LIGHT = np.array([-0.85, -0.3, 0.45])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def _load(path, url, what):
    """Download a picture if needed and load it."""
    if not os.path.exists(path):
        print(f"Downloading {what}...")
        os.makedirs("assets", exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return cv2.imread(path)                      # BGR, same as the webcam


def load_texture():
    """The daytime Earth."""
    return cv2.resize(_load(TEXTURE, TEXTURE_URL, "Earth texture"), (1024, 512))


def load_night():
    """City lights for the dark side, turned into warm orange dots."""
    img = _load(NIGHT, NIGHT_URL, "night lights")
    bright = img.max(axis=2).astype(np.float32)          # how bright each spot is
    lights = np.clip((bright - 65) / 120, 0, 1) ** 0.7   # keep only the real cities
    # (kept full size: shrinking it would blur the tiny city dots away)
    warm = np.array([80, 190, 255], np.float32)          # orange-yellow (BGR)
    return (lights[..., None] * warm).astype(np.uint8)


GLOW_COLOUR = np.array([255, 175, 70], np.float32)    # sky blue (BGR)
GLOW_SIZE = 0.25        # how far the glow reaches, as a fraction of the radius
GLOW_STRENGTH = 0.7     # 0..1


def draw_glow(frame, cx, cy, r):
    """Soft blue atmosphere: a halo outside the Earth and a bright rim just inside."""
    R = int(r * (1 + GLOW_SIZE))
    if R < 2:
        return
    ys, xs = np.mgrid[-R:R + 1, -R:R + 1]
    d = np.sqrt(xs ** 2 + ys ** 2) / r           # 1.0 = the Earth's edge

    outer = np.clip(1 - (d - 1) / GLOW_SIZE, 0, 1) ** 2 * (d >= 1)    # fades outward
    inner = np.clip((d - 0.8) / 0.2, 0, 1) ** 3 * (d < 1) * 0.6        # bright rim inside
    glow = (outer + inner) * GLOW_STRENGTH

    # mix the glow colour into the frame (cut off any part outside the screen)
    h, w = frame.shape[:2]
    x0, y0 = int(cx) - R, int(cy) - R
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + 2 * R + 1, w), min(y0 + 2 * R + 1, h)
    if fx0 >= fx1 or fy0 >= fy1:
        return
    gx0, gy0 = fx0 - x0, fy0 - y0
    g = glow[gy0:gy0 + (fy1 - fy0), gx0:gx0 + (fx1 - fx0), None]
    region = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    mixed = region * (1 - g) + GLOW_COLOUR * g   # works on dark and bright backgrounds
    frame[fy0:fy1, fx0:fx1] = np.clip(mixed, 0, 255).astype(np.uint8)


def draw_globe(frame, tex, cx, cy, r, angle, night=None):
    """Draw a spinning Earth of radius r centred at (cx, cy).

    night = optional city-lights picture, shown on the dark side.
    """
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
    shade = 0.15 + 1.0 * np.clip(light, 0, 1)
    colour = colour * shade[..., None]

    # city lights: fade in where the surface faces away from the light
    if night is not None:
        dark = np.clip(-light * 3 + 0.1, 0, 1)   # 0 on the day side, 1 deep in the night
        nh, nw = night.shape[:2]                 # night picture is a different size
        nu = ((lon / (2 * np.pi) + 0.5) * (nw - 1)).astype(int)
        nv = ((0.5 - lat / np.pi) * (nh - 1)).astype(int)
        colour = colour + night[nv, nu].astype(np.float32) * (dark * NIGHT_STRENGTH)[..., None]

    colour = np.clip(colour, 0, 255).astype(np.uint8)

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

    draw_glow(frame, cx, cy, r)                  # atmosphere on top
