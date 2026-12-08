"""Procedural, animated golf backdrops: rendered dimpled ball, course, moon, putting green.

Each make_* returns a function bg(t) -> RGBA image of size (W, H).
All heavy work (base paintings, ball sprites) happens once; per-frame work is a crop,
a resize and a few small sprites.
"""
import math, random
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 1080, 1920
BW, BH = 1296, 2304          # base painting, 1.2x the frame so the camera can move


# ---------------------------------------------------------------- utilities
def _np2img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA" if a.shape[2] == 4 else "RGB")


def vgrad(h, w, stops):
    """stops: [(pos0..1, (r,g,b)), ...] -> float array (h, w, 3)"""
    ys = np.linspace(0, 1, h)
    out = np.zeros((h, 3))
    for c in range(3):
        out[:, c] = np.interp(ys, [s[0] for s in stops], [s[1][c] for s in stops])
    return np.repeat(out[:, None, :], w, axis=1)


def fbm(h, w, seed, octaves=5, base=6):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n + 1, int(n * w / h) + 2))
        im = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        out += np.asarray(im, float) / 255 * amp
        tot += amp
        amp *= 0.5
    return out / tot


def soft_blob(size, color, alpha, blur):
    """ellipse of the given size, blurred; the returned image is padded by 2*blur on each side"""
    b = int(blur)
    im = Image.new("RGBA", (int(size[0]) + 4 * b, int(size[1]) + 4 * b), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse([2 * b, 2 * b, 2 * b + int(size[0]), 2 * b + int(size[1])], fill=tuple(color) + (alpha,))
    return im.filter(ImageFilter.GaussianBlur(b)) if b else im


# ---------------------------------------------------------------- the golf ball
def _fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1).astype(np.float32)


_CENTERS = _fib_sphere(330)


@lru_cache(None)
def ball_sprite(R, frame=0, frames=16):
    """Shaded, dimpled ball of radius R; frame selects the spin angle."""
    spin = 2 * math.pi * frame / frames
    s = 2 * R + 4
    xs = (np.arange(s, dtype=np.float32) - s / 2 + 0.5) / R
    X, Y = np.meshgrid(xs, xs)
    r2 = X * X + Y * Y
    inside = r2 < 1.0
    Z = np.sqrt(np.clip(1 - r2, 0, 1))
    n = np.stack([X, -Y, Z], -1)[inside]                      # view-space normals
    cs, sn = math.cos(spin), math.sin(spin)
    ct, st = math.cos(0.45), math.sin(0.45)
    Ry = np.array([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]], np.float32)
    Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]], np.float32)
    M = Rx @ Ry
    nr = n @ M.T
    best = np.empty(len(nr), np.float32); idx = np.empty(len(nr), np.int64)
    for a in range(0, len(nr), 60000):
        d = nr[a:a + 60000] @ _CENTERS.T
        idx[a:a + 60000] = d.argmax(1); best[a:a + 60000] = d.max(1)
    ang = np.arccos(np.clip(best, -1, 1))
    d0 = 0.088
    w = np.clip(1 - (ang / d0) ** 2, 0, 1)
    c = _CENTERS[idx]
    npert = nr + 1.7 * (c - nr) * (w > 0)[:, None] * np.sqrt(w)[:, None]
    npert /= np.linalg.norm(npert, axis=1, keepdims=True)
    nv = npert @ M                                              # back to view space
    L = np.array([-0.45, 0.6, 0.66], np.float32); L /= np.linalg.norm(L)
    Hh = L + np.array([0, 0, 1], np.float32); Hh /= np.linalg.norm(Hh)
    diff = np.clip(nv @ L, 0, 1)
    spec = np.clip(nv @ Hh, 0, 1) ** 70 * 0.55
    ao = 1 - 0.12 * w
    zz = Z[inside]
    shade = (0.26 + 0.78 * diff) * ao * (0.82 + 0.18 * zz)
    rgb = np.stack([248 * shade + 255 * spec, 247 * shade + 255 * spec, 240 * shade + 250 * spec], -1)
    img = np.zeros((s, s, 4), np.float32)
    img[inside, :3] = rgb
    edge = np.clip((1 - np.sqrt(r2)) * R + 0.6, 0, 1)
    img[..., 3] = edge * 255
    return _np2img(img)


def paste_ball(img, cx, cy, R, frame=0, shadow=None):
    R = max(4, int(R))
    if shadow:
        sx, sy, sr = shadow
        sh = soft_blob((int(sr * 2.2), int(sr * 0.6)), (0, 0, 0), 120, max(3, int(sr * 0.12)))
        _paste(img, sh, int(sx - sh.width / 2), int(sy - sh.height / 2))
    base = ball_sprite(64 if R <= 64 else 150 if R <= 150 else 300, frame % 16)
    b = base.resize((2 * R + 4, 2 * R + 4), Image.BICUBIC) if base.width != 2 * R + 4 else base
    _paste(img, b, int(cx - b.width / 2), int(cy - b.height / 2))


def _paste(img, layer, x, y):
    if x >= img.width or y >= img.height or x + layer.width <= 0 or y + layer.height <= 0:
        return
    if 0 <= x and 0 <= y and x + layer.width <= img.width and y + layer.height <= img.height:
        img.alpha_composite(layer, (x, y))
    else:
        tmp = Image.new("RGBA", img.size, (0, 0, 0, 0))
        tmp.paste(layer, (x, y), layer)
        img.alpha_composite(tmp)


# ---------------------------------------------------------------- camera
def camera(base, t, dur, z0=1.0, z1=1.1, pan=(0, 0), focus=(0.5, 0.5)):
    p = min(1.0, t / max(dur, 0.1))
    p = p * p * (3 - 2 * p)
    z = z0 + (z1 - z0) * p
    cw, ch = BW / (1.2 * z) * 1.0, BH / (1.2 * z)
    cx = focus[0] * BW + pan[0] * p
    cy = focus[1] * BH + pan[1] * p
    x0 = min(max(cx - cw / 2, 0), BW - cw); y0 = min(max(cy - ch / 2, 0), BH - ch)
    box = (x0, y0, x0 + cw, y0 + ch)
    return base.resize((W, H), Image.BILINEAR, box=box), box


def to_frame(box, x, y):
    """base coords -> frame coords"""
    return (x - box[0]) * W / (box[2] - box[0]), (y - box[1]) * H / (box[3] - box[1])


def frame_scale(box):
    return W / (box[2] - box[0])


# ---------------------------------------------------------------- course
TOD = {
    "day": dict(sky=[(0, (38, 104, 196)), (0.6, (120, 180, 232)), (1, (196, 226, 244))], sun=(0.78, 0.10, 46),
                sun_c=(255, 250, 225), trees=(26, 70, 40), hill=(78, 150, 70), fair=(70, 158, 72), cloud=(255, 255, 255)),
    "sunset": dict(sky=[(0, (36, 34, 84)), (0.45, (190, 96, 92)), (0.85, (250, 168, 98)), (1, (255, 206, 140))],
                   sun=(0.30, 0.35, 70), sun_c=(255, 220, 150), trees=(28, 34, 38), hill=(66, 104, 58),
                   fair=(62, 120, 60), cloud=(255, 170, 160)),
    "morning": dict(sky=[(0, (70, 130, 200)), (0.6, (170, 200, 225)), (1, (240, 226, 206))], sun=(0.18, 0.28, 52),
                    sun_c=(255, 244, 214), trees=(32, 74, 52), hill=(86, 150, 84), fair=(78, 160, 84), cloud=(255, 245, 240)),
}


@lru_cache(None)
def course_base(tod="day", seed=1):
    c = TOD[tod]
    rng = random.Random(seed)
    hz = int(BH * 0.40)
    sky = vgrad(hz + 200, BW, c["sky"])
    img = Image.new("RGBA", (BW, BH), (0, 0, 0, 255))
    img.paste(_np2img(sky), (0, 0))
    # sun + glow
    sx, sy, sr = int(c["sun"][0] * BW), int(c["sun"][1] * BH), c["sun"][2]
    g_ = soft_blob((sr * 10, sr * 10), c["sun_c"], 90, sr * 2); _paste(img, g_, sx - g_.width // 2, sy - g_.height // 2)
    g_ = soft_blob((sr * 2, sr * 2), c["sun_c"], 255, 3); _paste(img, g_, sx - g_.width // 2, sy - g_.height // 2)
    # clouds
    for _ in range(7):
        w = rng.randint(260, 520); h = int(w * rng.uniform(0.18, 0.3))
        x = rng.randint(-100, BW - 100); y = rng.randint(80, hz - 260)
        for k in range(4):
            _paste(img, soft_blob((w, h), c["cloud"], 95, 22), x + rng.randint(-60, 60), y + rng.randint(-25, 25))
    d = ImageDraw.Draw(img)
    # tree lines (two rows)
    for row, (off, shade) in enumerate([(0, 0.8), (38, 1.0)]):
        nz = fbm(1, BW, seed + row, octaves=4, base=10)[0]
        pts = [(x, hz - 60 + off - 120 * nz[x] - 10 * math.sin(x / 23 + row * 2) - 6 * math.sin(x / 9.0 + row)) for x in range(0, BW, 4)]
        col = tuple(int(v * shade) for v in c["trees"])
        d.polygon(pts + [(BW, hz + 80), (0, hz + 80)], fill=col + (255,))
    # far hill
    pts = [(x, hz + 10 - 40 * math.sin(x / BW * math.pi * 1.3 + 0.4)) for x in range(0, BW + 8, 8)]
    hill = vgrad(BH - hz + 60, BW, [(0, c["hill"]), (1, tuple(int(v * 0.6) for v in c["hill"]))])
    mask = Image.new("L", (BW, BH), 0)
    ImageDraw.Draw(mask).polygon(pts + [(BW, BH), (0, BH)], fill=255)
    layer = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    layer.paste(_np2img(np.dstack([hill, np.full(hill.shape[:2], 255)])), (0, hz - 60))
    img.paste(layer, (0, 0), mask)
    # fairway with perspective mowing stripes
    fy = hz + 150
    top = [(x, fy + 60 * math.sin(x / BW * math.pi * 0.9 + 2.2)) for x in range(0, BW + 8, 8)]
    fmask = Image.new("L", (BW, BH), 0)
    ImageDraw.Draw(fmask).polygon(top + [(BW, BH), (0, BH)], fill=255)
    fair = np.zeros((BH, BW, 3))
    ys = np.arange(BH)[:, None]
    k = np.clip((ys - fy) / (BH - fy), 0, 1)
    band = np.floor(np.sqrt(k) * 11 + (np.arange(BW)[None, :] - BW / 2) / BW * 0.6) % 2
    base_c = np.array(c["fair"], float)
    fair[:] = base_c
    fair *= (0.78 + 0.34 * k)[..., None] * 0 + (0.95 + 0.25 * k)[..., None]
    fair *= (1 + 0.07 * band)[..., None]
    fair *= (0.9 + 0.2 * fbm(BH, BW, seed + 9, octaves=6, base=8))[..., None]
    fl = _np2img(np.dstack([fair, np.full((BH, BW), 255)]))
    img.paste(fl, (0, 0), fmask)
    # rough at the sides
    rough = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rough)
    rc = tuple(int(v * 0.62) for v in c["fair"])
    rd.polygon([(0, fy + 500), (120, BH), (0, BH)], fill=rc + (160,))
    rd.polygon([(BW, fy + 420), (BW - 140, BH), (BW, BH)], fill=rc + (160,))
    img.alpha_composite(rough.filter(ImageFilter.GaussianBlur(60)))
    # putting green + bunker in the lower foreground (kept clear of the text zone)
    gx, gy = int(BW * 0.70), int(BH * 0.80)
    green = tuple(min(255, int(v * 1.25)) for v in c["fair"])
    gl = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gl)
    gd.ellipse([gx - 330, gy - 70, gx + 330, gy + 80], fill=green + (255,))
    gd.ellipse([gx - 640, gy + 60, gx - 380, gy + 150], fill=(222, 200, 150, 255))
    gd.ellipse([gx - 640, gy + 60, gx - 380, gy + 100], fill=(190, 166, 120, 255))
    img.alpha_composite(gl.filter(ImageFilter.GaussianBlur(2)))
    # grain + vignette
    a = np.asarray(img, float)
    a[..., :3] += np.random.default_rng(seed).normal(0, 3.2, (BH, BW, 1))
    yy, xx = np.mgrid[0:BH, 0:BW]
    v = 1 - 0.32 * (((xx - BW / 2) / BW) ** 2 + ((yy - BH / 2) / BH) ** 2) * 2.2
    a[..., :3] *= v[..., None]
    return _np2img(a), (gx, gy)


def draw_flag(img, x, y, scale, t, color=(255, 70, 70)):
    d = ImageDraw.Draw(img)
    h = 150 * scale
    d.line([(x, y), (x, y - h)], fill=(250, 250, 250, 255), width=max(2, int(4 * scale)))
    pts = []
    for i in range(11):
        u = i / 10
        pts.append((x + 70 * scale * u, y - h + 4 * scale + 10 * scale * u * math.sin(t * 6 - u * 5)))
    for i in range(10, -1, -1):
        u = i / 10
        pts.append((x + 70 * scale * u, y - h + 48 * scale - 20 * scale * u + 10 * scale * u * math.sin(t * 6 - u * 5)))
    d.polygon(pts, fill=color + (255,))
    d.ellipse([x - 22 * scale, y - 6 * scale, x + 22 * scale, y + 6 * scale], fill=(20, 30, 20, 255))


def make_course(dur, tod="day", seed=1, ball="rest", z=(1.0, 1.1), pan=(0, -60)):
    base, (gx, gy) = course_base(tod, seed)

    def bg(t):
        f, box = camera(base, t, dur, z[0], z[1], pan=pan, focus=(0.5, 0.52))
        s = frame_scale(box)
        fx, fy = to_frame(box, gx, gy)
        draw_flag(f, fx, fy, s * 1.5, t)
        if ball == "rest":
            bx, by = to_frame(box, BW * 0.47, BH * 0.905)
            paste_ball(f, bx, by - 70 * s, 70 * s, 2, shadow=(bx + 14 * s, by - 6 * s, 70 * s))
        elif ball == "flight":
            T = 2.4
            u = (t % (T + 1.2)) / T
            if u <= 1:
                pts = [(0.12, 1.02, 1.0), (0.62, 0.18, 0.30), (0.80, 0.42, 0.10)]
                def at(uu):
                    a = (1 - uu) ** 2; b = 2 * uu * (1 - uu); c_ = uu * uu
                    return [a * pts[0][i] + b * pts[1][i] + c_ * pts[2][i] for i in range(3)]
                for k in range(14, 0, -1):
                    uu = max(0, u - k * 0.012)
                    x, y, r = at(uu)
                    px, py = to_frame(box, x * BW, y * BH)
                    rr = max(2, 60 * r * s * 0.6)
                    trail = soft_blob((int(rr * 2), int(rr * 2)), (255, 255, 255), int(70 * (1 - k / 15)), 3)
                    _paste(f, trail, int(px - trail.width / 2), int(py - trail.height / 2))
                x, y, r = at(u)
                px, py = to_frame(box, x * BW, y * BH)
                paste_ball(f, px, py, 60 * r * s, int(t * 30))
        return f
    return bg


# ---------------------------------------------------------------- moon
@lru_cache(None)
def moon_base(seed=4):
    rng = np.random.default_rng(seed)
    hz = int(BH * 0.56)
    a = vgrad(BH, BW, [(0, (2, 3, 10)), (0.55, (10, 12, 26)), (1, (10, 12, 26))])
    a = np.dstack([a, np.full((BH, BW), 255.0)])
    for _ in range(700):
        x, y = rng.integers(0, BW), rng.integers(0, hz)
        a[y, x, :3] = rng.uniform(120, 255)
    img = _np2img(a).filter(ImageFilter.GaussianBlur(0.6))
    # Earth
    ex, ey, er = int(BW * 0.74), int(BH * 0.17), 120
    g_ = soft_blob((er * 2.5, er * 2.5), (90, 150, 255), 70, 30); _paste(img, g_, ex - g_.width // 2, ey - g_.height // 2)
    s = 2 * er
    yy, xx = np.mgrid[0:s, 0:s]
    X, Y = (xx - er + 0.5) / er, (yy - er + 0.5) / er
    r2 = X ** 2 + Y ** 2
    inside = r2 < 1
    Z = np.sqrt(np.clip(1 - r2, 0, 1))
    land = fbm(s, s, seed + 3, octaves=5, base=3) > 0.55
    cloud = fbm(s, s, seed + 5, octaves=5, base=4)
    col = np.where(land[..., None], np.array([70, 130, 70]), np.array([30, 80, 190])).astype(float)
    col = col * (1 - np.clip(cloud - 0.5, 0, 1)[..., None] * 2) + 255 * np.clip(cloud - 0.5, 0, 1)[..., None] * 2
    lam = np.clip(-0.75 * X - 0.25 * Y + 0.6 * Z, 0, 1) * 0.95 + 0.05
    col *= lam[..., None]
    e = np.dstack([col, (np.clip((1 - np.sqrt(r2)) * er + 0.5, 0, 1) * 255)])
    e[~inside] = 0
    img.alpha_composite(_np2img(e), (ex - er, ey - er))
    # ground
    g = np.zeros((BH - hz + 40, BW, 3))
    k = np.linspace(0, 1, g.shape[0])[:, None]
    nz = fbm(g.shape[0], BW, seed + 8, octaves=6, base=6)
    g[:] = (95 + 70 * k * 0 + 60 * nz)[..., None] * (0.75 + 0.45 * k)[..., None]
    ground = _np2img(np.dstack([g, np.full(g.shape[:2], 255.0)]))
    mask = Image.new("L", ground.size, 0)
    md = ImageDraw.Draw(mask)
    md.polygon([(x, 30 + 26 * math.sin(x / BW * math.pi)) for x in range(0, BW + 8, 8)] + [(BW, ground.height), (0, ground.height)], fill=255)
    img.paste(ground, (0, hz - 40), mask)
    d = ImageDraw.Draw(img)
    r = random.Random(seed)
    for _ in range(14):
        cx = r.randint(0, BW); cy = r.randint(hz + 30, BH)
        pk = (cy - hz) / (BH - hz)
        cw = r.randint(40, 150) * (0.35 + pk); chh = cw * (0.22 + 0.18 * pk)
        d.ellipse([cx - cw, cy - chh, cx + cw, cy + chh], fill=(88, 88, 90, 255))
        d.ellipse([cx - cw * 0.92, cy - chh * 0.65, cx + cw * 0.96, cy + chh * 1.05], fill=(112, 112, 112, 255))
        d.arc([cx - cw, cy - chh, cx + cw, cy + chh], 200, 340, fill=(160, 160, 158, 255), width=max(2, int(4 * (0.4 + pk))))
    return img.filter(ImageFilter.GaussianBlur(0.8))


def make_moon(dur, ball=True, z=(1.0, 1.12)):
    base = moon_base()
    def bg(t):
        f, box = camera(base, t, dur, z[0], z[1], pan=(0, 40), focus=(0.5, 0.55))
        if ball:
            s = frame_scale(box)
            bx, by = to_frame(box, BW * 0.5, BH * 0.80)
            paste_ball(f, bx, by - 95 * s, 95 * s, 3, shadow=(bx + 40 * s, by - 4 * s, 90 * s))
        return f
    return bg


# ---------------------------------------------------------------- putting green / hole
@lru_cache(None)
def green_base(seed=6):
    a = vgrad(BH, BW, [(0, (30, 70, 40)), (0.3, (58, 132, 66)), (1, (84, 170, 86))])
    yy, xx = np.mgrid[0:BH, 0:BW]
    band = np.floor((xx * 0.8 + yy * 0.6) / 150) % 2
    a *= (1 + 0.055 * band)[..., None]
    a *= (0.88 + 0.24 * fbm(BH, BW, seed, octaves=7, base=12))[..., None]
    a += np.random.default_rng(seed).normal(0, 6, (BH, BW, 1))
    img = _np2img(np.dstack([a, np.full((BH, BW), 255.0)]))
    # soft depth-of-field at the top
    top = img.crop((0, 0, BW, int(BH * 0.36))).filter(ImageFilter.GaussianBlur(10))
    img.paste(top, (0, 0))
    hx, hy, hw, hh = BW // 2, int(BH * 0.72), 150, 54
    d = ImageDraw.Draw(img)
    d.ellipse([hx - hw - 6, hy - hh - 4, hx + hw + 6, hy + hh + 6], fill=(40, 70, 40, 255))
    d.ellipse([hx - hw, hy - hh, hx + hw, hy + hh], fill=(235, 235, 230, 255))        # cup liner
    d.ellipse([hx - hw + 8, hy - hh + 18, hx + hw - 8, hy + hh + 2], fill=(18, 20, 18, 255))  # hole
    return img, (hx, hy, hw, hh)


def make_hole(dur, mode="in", z=(1.0, 1.1)):
    """mode: 'in' ball rolls in, 'lip' ball stops on the lip, 'none' no ball"""
    base, (hx, hy, hw, hh) = green_base()
    roll_t0, roll_t1 = 0.3, 2.6
    def bg(t):
        f, box = camera(base, t, dur, z[0], z[1], pan=(0, -30), focus=(0.5, 0.56))
        s = frame_scale(box)
        d = ImageDraw.Draw(f)
        px, py = to_frame(box, hx + 10, hy)
        d.rectangle([px - 7 * s, 0, px + 7 * s, py], fill=(250, 245, 230, 255))   # flagstick
        d.rectangle([px - 7 * s, 0, px - 2 * s, py], fill=(225, 220, 205, 255))
        if mode == "none":
            return f
        u = min(1, max(0, (t - roll_t0) / (roll_t1 - roll_t0)))
        u = 1 - (1 - u) ** 2.2
        end_y = hy - (hh + 26 if mode == "lip" else 0)
        sx_, sy_ = BW * 0.18, BH * 1.02
        bx = sx_ + (hx - 40 - sx_) * u
        by = sy_ + (end_y - sy_) * u
        R = (110 - 60 * u) * s
        if mode == "in" and u >= 1:
            k = min(1, (t - roll_t1) / 0.25)
            if k >= 1:
                return f
            R *= (1 - 0.5 * k); by += 30 * k
        fx, fy = to_frame(box, bx, by)
        paste_ball(f, fx, fy - R, R, int(u * 40), shadow=(fx + 18 * s, fy - 4 * s, R * 0.9))
        return f
    return bg


# ---------------------------------------------------------------- factory
def make_bg(spec, dur, idx):
    spec = spec or {}
    kind = spec.get("kind", "course")
    if kind == "moon":
        return make_moon(dur, ball=spec.get("ball", True))
    if kind == "hole":
        return make_hole(dur, mode=spec.get("ball", "in"))
    tods = ["day", "sunset", "morning"]
    return make_course(dur, tod=spec.get("tod", tods[idx % 3]), seed=spec.get("seed", 1 + idx % 3),
                       ball=spec.get("ball", "rest"))
