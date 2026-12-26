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
def make_bg(spec, dur, idx, cues=None):
    spec = spec or {}
    kind = spec.get("kind", "course")
    if kind == "replay":
        return make_replay(spec, dur, cues)
    if kind == "bag":
        return make_bag(spec, dur, cues)
    if kind == "putt":
        return make_putt(spec, dur, cues)
    if kind == "cliff":
        return make_cliff(spec, dur, cues)
    if kind == "map":
        return make_map(spec, dur, cues)
    if kind == "cut":
        return make_cut(spec, dur, idx, cues)
    if kind == "moon":
        return make_moon(dur, ball=spec.get("ball", True))
    if kind == "hole":
        return make_hole(dur, mode=spec.get("ball", "in"))
    if kind == "ice":
        return make_ice(spec, dur, cues)
    tods = ["day", "sunset", "morning"]
    return make_course(dur, tod=spec.get("tod", tods[idx % 3]), seed=spec.get("seed", 1 + idx % 3),
                       ball=spec.get("ball", "rest"))


# ---------------------------------------------------------------- replay: the real event, re-created
# A broadcast-style 3D flyover of a hole in real yards, with the actual shot(s) animated
# (ball flight + tracer, bounces, roll, live yardage counter, ball dropping into the cup).
# World coords are yards: x = left(-)/right(+) of the tee, y = distance from the tee, z = height.
import os as _os

def _font_path():
    for p in ("/usr/share/fonts/opentype/inter/InterDisplay-ExtraBold.otf", "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if _os.path.exists(p):
            return p


@lru_cache(None)
def _font(size):
    from PIL import ImageFont
    return ImageFont.truetype(_font_path(), size)


def _tag(img, text, cx, cy, size=40, fg=(255, 255, 255), bg=(10, 28, 16), alpha=1.0):
    """rounded label centred at (cx, cy)"""
    if alpha <= 0.01:
        return
    f = _font(size)
    w = int(f.getlength(text)) + size; h = int(size * 1.45)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=h // 2, fill=bg + (int(200 * alpha),))
    d.text((size // 2, int(size * 0.18)), text, font=f, fill=fg + (int(255 * alpha),))
    _paste(img, lay, int(cx - w / 2), int(cy - h / 2))


RESULT_Y = 1620          # result banner sits low in the frame, clear of the headline (y 400-800)


class _Proj:
    """perspective camera above the tee and a little to one side (broadcast angle), framed so the tee sits at
    (tee_x, bottom) on screen and `far` yards out sits at (far_x, top). The side offset is what makes a ball's
    flight show as an arc above its ground track instead of overlapping it."""
    def __init__(self, far, bottom=1740, top=900, back=0.4, lat=40.0, tee_x=660, far_x=420):
        self.cb = back * far
        ratio = (far + self.cb) / self.cb
        self.hz = (top * ratio - bottom) / (ratio - 1)
        self.A = (bottom - self.hz) * self.cb
        # lateral scale: `lat` yards at the far end span ~ 120 px
        self.f = 120 * (far + self.cb) / lat
        self.H = self.A / self.f            # camera height in yards
        k = 1 / self.cb - 1 / (far + self.cb)
        self.off = (tee_x - far_x) / (self.f * k)          # camera sits `off` yards left of the tee line
        self.cx = tee_x - self.f * self.off / self.cb

    def __call__(self, x, y, z=0.0):
        d = max(1.0, y + self.cb)
        return self.cx + self.f * (x + self.off) / d, self.hz + self.A * (1 - z / self.H) / d

    def inv_x(self, sx, d):
        return (sx - self.cx) * d / self.f - self.off

    def scale(self, y):
        return self.f / max(1.0, y + self.cb)        # px per yard (lateral) at distance y


def _fade(layer, a):
    layer = layer.copy()
    layer.putalpha(layer.getchannel("A").point(lambda v: int(v * a)))
    return layer


def _centerline(pts, y):
    """x of the fairway centreline at distance y (vectorised); pts = [(x, y), ...] sorted by y"""
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return np.interp(y, ys, xs)


def _seg_dist(px, py, pts):
    best = np.full(px.shape, 1e9)
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy or 1e-9
        u = np.clip(((px - x1) * dx + (py - y1) * dy) / L2, 0, 1)
        best = np.minimum(best, np.hypot(px - (x1 + u * dx), py - (y1 + u * dy)))
    return best


def _hole_cfg(spec):
    h = dict(spec.get("hole", {}))
    L = float(h.get("length", 400))
    green = h.get("green", [h.get("dogleg", 0), L])
    h["green"] = [float(green[0]), float(green[1])]
    h["route"] = h.get("route") or [[0, 0], [0, L * 0.55], h["green"]]
    h["fairway_width"] = float(h.get("fairway_width", 42))
    h["green_r"] = float(h.get("green_r", 16))
    shots = spec.get("shots", [])
    far_pts = [L] + [s["to"][1] for s in shots] + [p[1] for s in shots for p in s.get("via", [])]
    for p in h.get("path", []):
        far_pts.append(p[1])
    h["far"] = float(spec.get("far", max(far_pts) * 1.06 + 15))
    return h


def _big_tree(img, P, x, y, height, crown, color, seed=11):
    """one large, detailed tree (trunk, forked limbs, leafy crown) standing at (x, y) yards"""
    rng = random.Random(seed)
    sx, sy = P(x, y); u = P.scale(y)                       # px per yard
    sh = soft_blob((crown * 2.3 * u, crown * 0.7 * u), (0, 0, 0), 110, 8)
    _paste(img, sh, int(sx + crown * 0.3 * u - sh.width / 2), int(sy - sh.height / 2))
    d = ImageDraw.Draw(img)
    cy = sy - (height - crown * 0.9) * u
    def leaves(n, spread, lo, hi, gain):
        for _ in range(n):
            a = rng.uniform(0, 2 * math.pi); q = math.sqrt(rng.random()) * spread
            px, py = sx + math.cos(a) * q * crown * u, cy + math.sin(a) * q * crown * 0.85 * u
            rr = rng.uniform(lo, hi) * crown * u
            lit = gain * (1.15 - 0.45 * (py - cy) / (crown * u) - 0.2 * (px - sx) / (crown * u))
            d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=tuple(max(0, min(255, int(v * lit))) for v in color) + (255,))
    leaves(60, 0.85, 0.18, 0.32, 0.85)
    bark, lite = (84, 60, 40, 255), (122, 92, 62, 255)
    w = max(3, 0.75 * u); fork = sy - height * 0.30 * u
    d.polygon([(sx - w, sy), (sx + w, sy), (sx + w * 0.7, fork), (sx - w * 0.7, fork)], fill=bark)
    for dx, top, ww in ((-0.55, 0.72, 0.9), (0.5, 0.75, 0.9), (0.05, 0.85, 0.6)):
        ex, ey = sx + dx * crown * u, sy - height * top * u
        d.line([(sx, fork + w * 0.5), (sx + dx * 0.45 * crown * u, (fork + ey) / 2 + w), (ex, ey)], fill=bark, width=int(w * ww) + 2, joint="curve")
    d.line([(sx - w * 0.45, sy), (sx - w * 0.3, fork)], fill=lite, width=max(1, int(w * 0.3)))
    leaves(34, 1.0, 0.10, 0.2, 1.25)


def _gull(img, x, y, s, t, flying, face=1):
    """a generic seagull, s = body length in px; (x, y) is the beak tip"""
    lay = Image.new("RGBA", (int(s * 5), int(s * 5)), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay); c = s * 2.5
    bx = c - 0.95 * s                                      # body centre (bird faces right, beak at c, c)
    by = c + 0.30 * s
    if not flying:
        for lx in (-0.08, 0.1):
            d.line([(bx + lx * s, by + 0.2 * s), (bx + lx * s, by + 0.55 * s)], fill=(240, 160, 50, 255), width=max(2, int(s * 0.05)))
    d.polygon([(bx - 0.45 * s, by - 0.05 * s), (bx - 0.85 * s, by - 0.12 * s), (bx - 0.8 * s, by + 0.1 * s)], fill=(60, 64, 72, 255))
    d.ellipse([bx - 0.55 * s, by - 0.22 * s, bx + 0.5 * s, by + 0.26 * s], fill=(248, 248, 250, 255))
    d.ellipse([bx + 0.32 * s, by - 0.5 * s, bx + 0.74 * s, by - 0.1 * s], fill=(255, 255, 255, 255))
    d.polygon([(bx + 0.3 * s, by - 0.3 * s), (bx + 0.2 * s, by + 0.1 * s), (bx + 0.5 * s, by)], fill=(250, 250, 252, 255))
    d.polygon([(bx + 0.7 * s, by - 0.36 * s), (c, c - 0.02 * s), (bx + 0.68 * s, by - 0.2 * s)], fill=(245, 175, 45, 255))
    r_ = max(1.5, 0.035 * s); ex, ey = bx + 0.58 * s, by - 0.36 * s
    d.ellipse([ex - r_, ey - r_, ex + r_, ey + r_], fill=(15, 15, 20, 255))
    if flying:
        a = math.sin(t * 15)
        for side, shade in ((0.18, (176, 184, 196, 255)), (-0.05, (205, 211, 220, 255))):
            ty = by - (0.95 * a + 0.1) * s
            mx, my = bx - 0.1 * s + side * s, by - (0.55 * a + 0.25) * s
            tip = (bx - 0.75 * s + side * s * 2, ty)
            d.polygon([(bx + 0.22 * s, by - 0.08 * s), (mx + 0.15 * s, my), tip, (mx - 0.4 * s, my + 0.28 * s), (bx - 0.3 * s, by)], fill=shade)
            d.polygon([tip, (tip[0] * 0.72 + mx * 0.28, tip[1] * 0.72 + my * 0.28), (tip[0] * 0.75 + (mx - 0.4 * s) * 0.25, tip[1] * 0.75 + (my + 0.28 * s) * 0.25)], fill=(40, 42, 50, 255))
    else:
        d.ellipse([bx - 0.6 * s, by - 0.2 * s, bx + 0.22 * s, by + 0.12 * s], fill=(184, 192, 204, 255))
        d.polygon([(bx - 0.45 * s, by - 0.1 * s), (bx - 0.8 * s, by - 0.02 * s), (bx - 0.4 * s, by + 0.08 * s)], fill=(40, 42, 50, 255))
    if face < 0:
        lay = lay.transpose(Image.FLIP_LEFT_RIGHT)
    _paste(img, lay, int(x - lay.width / 2), int(y - lay.height / 2))


def _fin(img, x, y, s, face):
    """shark fin cutting the surface, s = fin height in px"""
    lay = Image.new("RGBA", (int(s * 5), int(s * 2.4)), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay); cx, cy = s * 2.5, s * 1.6
    d.ellipse([cx - 2.2 * s, cy - 0.28 * s, cx + 1.0 * s, cy + 0.34 * s], fill=(12, 48, 88, 120))
    d.line([(cx + 0.7 * s, cy), (cx - 2.2 * s, cy - 0.3 * s)], fill=(225, 240, 255, 150), width=max(2, int(s * 0.06)))
    d.line([(cx + 0.7 * s, cy), (cx - 2.2 * s, cy + 0.36 * s)], fill=(225, 240, 255, 150), width=max(2, int(s * 0.06)))
    pts = [(cx + 0.62 * s, cy)]
    for k in range(9):                                     # swept-back leading edge
        u = k / 8; pts.append((cx + (0.62 - 1.05 * u ** 1.5) * s, cy - math.sin(u * math.pi / 2) * s))
    for k in range(1, 9):                                  # concave trailing edge
        u = k / 8; pts.append((cx + (-0.43 + 0.30 * math.sin(u * math.pi / 2)) * s - 0.22 * s * u ** 3, cy - (1 - u) * s))
    d.polygon(pts, fill=(74, 84, 98, 255))
    d.line(pts[:10], fill=(128, 140, 156, 255), width=max(2, int(s * 0.07)), joint="curve")
    d.ellipse([cx - 0.6 * s, cy - 0.07 * s, cx + 0.85 * s, cy + 0.1 * s], fill=(225, 240, 255, 170))
    if face < 0:
        lay = lay.transpose(Image.FLIP_LEFT_RIGHT)
    _paste(img, lay, int(x - lay.width / 2), int(y - cy))


# ---- small props for replay scenes: spectators, golf carts, grazing animals, bomb craters, close-up insets
_SHIRTS = [(226, 92, 70), (70, 120, 200), (240, 200, 80), (245, 245, 240), (120, 80, 160), (60, 160, 130)]


def _person(d, x, y, s, k=0, sit=False, cup=False):
    """a faceless spectator, s = standing height in px, feet at (x, y)"""
    shirt = _SHIRTS[k % len(_SHIRTS)]; skin = [(236, 190, 150), (150, 102, 70), (205, 150, 110)][k % 3]
    d.ellipse([x - 0.28 * s, y - 0.06 * s, x + 0.34 * s, y + 0.06 * s], fill=(52, 54, 32, 255))
    if sit:                                                # folding chair
        for lx in (-0.22, 0.24):
            d.line([(x + lx * s, y), (x - lx * 0.6 * s, y - 0.34 * s)], fill=(50, 54, 62, 255), width=max(2, int(s * 0.04)))
        d.rounded_rectangle([x - 0.26 * s, y - 0.74 * s, x + 0.26 * s, y - 0.26 * s], radius=int(s * 0.06), fill=(40, 70, 130, 255))
        d.rectangle([x - 0.17 * s, y - 0.34 * s, x - 0.02 * s, y - 0.02 * s], fill=skin + (255,))
        d.rectangle([x + 0.04 * s, y - 0.34 * s, x + 0.18 * s, y - 0.02 * s], fill=skin + (255,))
        ty, hy = y - 0.72 * s, y - 0.86 * s
        d.rounded_rectangle([x - 0.18 * s, ty, x + 0.18 * s, y - 0.3 * s], radius=int(s * 0.07), fill=shirt + (255,))
    else:
        d.rectangle([x - 0.11 * s, y - 0.24 * s, x - 0.02 * s, y], fill=skin + (255,))
        d.rectangle([x + 0.03 * s, y - 0.24 * s, x + 0.12 * s, y], fill=skin + (255,))
        d.rectangle([x - 0.14 * s, y - 0.50 * s, x + 0.15 * s, y - 0.22 * s], fill=(196, 178, 140, 255))
        ty, hy = y - 0.82 * s, y - 0.93 * s
        d.rounded_rectangle([x - 0.17 * s, ty, x + 0.18 * s, y - 0.46 * s], radius=int(s * 0.07), fill=shirt + (255,))
    if cup:
        d.line([(x - 0.15 * s, ty + 0.1 * s), (x - 0.32 * s, ty + 0.14 * s)], fill=skin + (255,), width=max(2, int(s * 0.07)))
        d.polygon([(x - 0.40 * s, ty - 0.04 * s), (x - 0.25 * s, ty - 0.04 * s), (x - 0.28 * s, ty + 0.16 * s), (x - 0.37 * s, ty + 0.16 * s)], fill=(226, 60, 80, 255))
    r = 0.095 * s
    d.ellipse([x - r, hy - r, x + r, hy + r], fill=skin + (255,))
    d.pieslice([x - 1.15 * r, hy - 1.3 * r, x + 1.15 * r, hy + 0.9 * r], 180, 360, fill=shirt + (255,))


def _cart(d, x, y, s):
    """golf cart, s = length in px, wheels on (x, y); the boot sits on the rear shelf (left)"""
    d.ellipse([x - 0.55 * s, y - 0.05 * s, x + 0.58 * s, y + 0.07 * s], fill=(20, 60, 25, 255))
    d.polygon([(x - 0.5 * s, y - 0.34 * s), (x + 0.3 * s, y - 0.34 * s), (x + 0.5 * s, y - 0.24 * s), (x + 0.5 * s, y - 0.08 * s), (x - 0.5 * s, y - 0.08 * s)], fill=(244, 244, 238, 255))
    d.rectangle([x - 0.16 * s, y - 0.52 * s, x + 0.1 * s, y - 0.32 * s], fill=(70, 60, 52, 255))
    w = max(2, int(0.03 * s))
    d.line([(x - 0.2 * s, y - 0.34 * s), (x - 0.2 * s, y - 0.9 * s)], fill=(60, 64, 70, 255), width=w)
    d.line([(x + 0.34 * s, y - 0.32 * s), (x + 0.22 * s, y - 0.9 * s)], fill=(60, 64, 70, 255), width=w)
    d.rounded_rectangle([x - 0.34 * s, y - 0.96 * s, x + 0.34 * s, y - 0.88 * s], radius=max(2, int(0.03 * s)), fill=(250, 250, 245, 255))
    for wx_ in (-0.32, 0.34):
        for r, c in ((0.12, (28, 28, 30, 255)), (0.055, (190, 194, 200, 255))):
            d.ellipse([x + (wx_ - r) * s, y - 0.11 * s - r * s + 0.03 * s, x + (wx_ + r) * s, y - 0.08 * s + r * s], fill=c)
    d.polygon([(x - 0.47 * s, y - 0.50 * s), (x - 0.38 * s, y - 0.50 * s), (x - 0.38 * s, y - 0.42 * s), (x - 0.28 * s, y - 0.39 * s), (x - 0.28 * s, y - 0.34 * s), (x - 0.47 * s, y - 0.34 * s)], fill=(120, 78, 44, 255))


_CAR_COLS = [(52, 92, 170), (196, 52, 46), (230, 230, 226), (60, 64, 72), (214, 170, 60), (70, 130, 96)]


def _car(d, x, y, s, k=0, face=1):
    """a parked saloon car side-on, s = length in px, wheels on (x, y); face = 1 bonnet right, -1 bonnet left"""
    body = _CAR_COLS[k % len(_CAR_COLS)]; dark = tuple(int(v * 0.72) for v in body)
    X = lambda u: x + face * u * s
    d.ellipse([x - 0.56 * s, y - 0.05 * s, x + 0.56 * s, y + 0.07 * s], fill=(30, 50, 28, 255))
    d.polygon([(X(-0.27), y - 0.30 * s), (X(-0.17), y - 0.47 * s), (X(0.16), y - 0.47 * s), (X(0.29), y - 0.30 * s)], fill=dark + (255,))
    for a, b in ((-0.22, -0.02), (0.02, 0.22)):                # side windows
        d.polygon([(X(a), y - 0.31 * s), (X(a + 0.05 if a < 0 else a), y - 0.44 * s), (X(b if b < 0.2 else b - 0.05), y - 0.44 * s), (X(b), y - 0.31 * s)], fill=(170, 200, 220, 255))
    d.rounded_rectangle([x - 0.5 * s, y - 0.31 * s, x + 0.5 * s, y - 0.1 * s], radius=max(2, int(0.06 * s)), fill=body + (255,))
    d.line([(x - 0.48 * s, y - 0.2 * s), (x + 0.48 * s, y - 0.2 * s)], fill=dark + (255,), width=max(1, int(0.012 * s)))
    d.rectangle([X(0.46) - 0.02 * s, y - 0.27 * s, X(0.46) + 0.02 * s, y - 0.22 * s], fill=(255, 236, 170, 255))
    d.rectangle([X(-0.47) - 0.02 * s, y - 0.27 * s, X(-0.47) + 0.02 * s, y - 0.22 * s], fill=(200, 30, 30, 255))
    for wx_ in (-0.31, 0.31):
        for r, c in ((0.1, (24, 24, 26, 255)), (0.05, (176, 180, 188, 255))):
            d.ellipse([x + (wx_ - r) * s, y - 0.1 * s - r * s, x + (wx_ + r) * s, y - 0.1 * s + r * s], fill=c)


def _stand(d, P, x, y, w, depth, h, seed=4):
    """grandstand facing the tee: front-centre (x, y) yards, w wide, rows rising to h yards over `depth`;
    tiers of faceless spectators and a white front railing (the rail a ball can bounce off)"""
    q = lambda a, b, c: P(x + a, y + b, c)
    hw = w / 2
    d.polygon([q(-hw, depth, 0), q(hw, depth, 0), q(hw, depth, h), q(-hw, depth, h)], fill=(70, 76, 88, 255))      # back wall
    d.polygon([q(-hw, 0, 0), q(-hw, depth, h), q(-hw, depth, 0)], fill=(96, 102, 114, 255))                         # side
    d.polygon([q(hw, 0, 0), q(hw, depth, h), q(hw, depth, 0)], fill=(96, 102, 114, 255))
    rows = max(3, int(h / 1.1))
    rg = random.Random(seed)
    for r in range(rows, 0, -1):
        k0, k1 = (r - 1) / rows, r / rows
        d.polygon([q(-hw, depth * k0, h * k0), q(hw, depth * k0, h * k0), q(hw, depth * k1, h * k1), q(-hw, depth * k1, h * k1)],
                  fill=(150, 156, 166, 255) if r % 2 else (132, 138, 150, 255))
        sx0, sy0 = q(-hw, depth * k1, h * k1); sx1, _ = q(hw, depth * k1, h * k1)
        s = max(2.0, 0.9 * P.scale(y + depth * k1))
        n = int((sx1 - sx0) / max(3, s * 1.1))
        for j in range(n):
            if rg.random() < 0.85:
                cx = sx0 + (j + 0.5) * (sx1 - sx0) / n
                d.ellipse([cx - 0.4 * s, sy0 - 1.3 * s, cx + 0.4 * s, sy0 - 0.2 * s], fill=_SHIRTS[rg.randrange(len(_SHIRTS))] + (255,))
                d.ellipse([cx - 0.25 * s, sy0 - 1.75 * s, cx + 0.25 * s, sy0 - 1.25 * s], fill=(214, 170, 130, 255))
    d.polygon([q(-hw, 0, 0), q(hw, 0, 0), q(hw, 0, 1.0), q(-hw, 0, 1.0)], fill=(56, 92, 60, 255))                  # front skirt
    d.line([q(-hw, 0, 1.0), q(hw, 0, 1.0)], fill=(250, 250, 250, 255), width=max(3, int(0.25 * P.scale(y))))       # railing


def _tent(d, P, x, y, w, depth, h):
    """white hospitality marquee: front-centre (x, y) yards, w wide, `depth` deep, ridge h yards high"""
    q = lambda a, b, c: P(x + a, y + b, c)
    hw, eave = w / 2, h * 0.62
    d.polygon([q(-hw, 0, 0), q(-hw, depth, 0), q(-hw, depth, eave), q(-hw, 0, eave)], fill=(214, 216, 210, 255))
    d.polygon([q(hw, 0, 0), q(hw, depth, 0), q(hw, depth, eave), q(hw, 0, eave)], fill=(214, 216, 210, 255))
    d.polygon([q(-hw, 0, eave), q(hw, 0, eave), q(hw, depth / 2, h), q(-hw, depth / 2, h)], fill=(250, 250, 246, 255))     # roof
    for k in range(1, 6):                                                                                                    # roof seams
        a = -hw + w * k / 6
        d.line([q(a, 0, eave), q(a, depth / 2, h)], fill=(214, 218, 214, 255), width=2)
    d.polygon([q(-hw, 0, 0), q(hw, 0, 0), q(hw, 0, eave), q(-hw, 0, eave)], fill=(240, 240, 234, 255))                     # front wall
    for k in range(6):                                                                                                       # window panels
        a = -hw + w * (k + 0.2) / 6; b = a + w * 0.6 / 6
        d.polygon([q(a, 0, eave * 0.3), q(b, 0, eave * 0.3), q(b, 0, eave * 0.8), q(a, 0, eave * 0.8)], fill=(176, 198, 214, 255))
    d.polygon([q(-hw, 0, eave), q(hw, 0, eave), q(0, 0, h)], fill=(232, 232, 226, 255))                                    # gable
    d.line([q(-hw, 0, eave), q(hw, 0, eave)], fill=(30, 70, 50, 255), width=max(2, int(0.3 * P.scale(y))))


def _animal(img, x, y, s, kind, face, t, ph, graze=True):
    """a grazing cow or a turkey, s = body length in px, feet at (x, y)"""
    lay = Image.new("RGBA", (int(s * 2.6), int(s * 1.9)), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    cx, g = s * 1.2, s * 1.65
    bob = 0.05 * s * math.sin(t * 3 + ph)
    d.ellipse([cx - 0.7 * s, g - 0.07 * s, cx + 0.8 * s, g + 0.09 * s], fill=(0, 0, 0, 80))
    if kind == "turkey":
        d.pieslice([cx - 0.75 * s, g - 1.35 * s, cx + 0.35 * s, g - 0.15 * s], 120, 330, fill=(120, 66, 36, 255))
        d.pieslice([cx - 0.62 * s, g - 1.2 * s, cx + 0.22 * s, g - 0.3 * s], 120, 330, fill=(196, 140, 86, 255))
        d.pieslice([cx - 0.52 * s, g - 1.1 * s, cx + 0.12 * s, g - 0.4 * s], 120, 330, fill=(88, 48, 28, 255))
        for lx in (-0.05, 0.12):
            d.line([(cx + lx * s, g - 0.3 * s), (cx + lx * s, g)], fill=(224, 150, 60, 255), width=max(2, int(s * 0.05)))
        d.ellipse([cx - 0.4 * s, g - 0.75 * s, cx + 0.4 * s, g - 0.2 * s], fill=(74, 42, 26, 255))
        d.line([(cx + 0.28 * s, g - 0.55 * s), (cx + 0.46 * s, g - 0.95 * s + bob)], fill=(206, 72, 60, 255), width=max(3, int(s * 0.12)))
        d.ellipse([cx + 0.36 * s, g - 1.1 * s + bob, cx + 0.58 * s, g - 0.88 * s + bob], fill=(150, 170, 200, 255))
        d.polygon([(cx + 0.56 * s, g - 1.03 * s + bob), (cx + 0.7 * s, g - 0.96 * s + bob), (cx + 0.55 * s, g - 0.93 * s + bob)], fill=(240, 180, 70, 255))
    else:
        coat, patch = [((244, 240, 232), (52, 40, 36)), ((150, 84, 48), (240, 232, 220)), ((60, 46, 42), (240, 236, 228))][int(ph) % 3]
        for lx in (-0.42, -0.28, 0.24, 0.38):
            d.rectangle([cx + (lx - 0.05) * s, g - 0.42 * s, cx + (lx + 0.05) * s, g], fill=tuple(int(v * 0.85) for v in coat) + (255,))
        d.line([(cx - 0.54 * s, g - 0.85 * s), (cx - 0.62 * s, g - 0.35 * s + bob)], fill=patch + (255,), width=max(2, int(s * 0.04)))
        d.rounded_rectangle([cx - 0.56 * s, g - 0.98 * s, cx + 0.5 * s, g - 0.36 * s], radius=int(s * 0.22), fill=coat + (255,))
        d.ellipse([cx - 0.36 * s, g - 0.96 * s, cx + 0.0 * s, g - 0.6 * s], fill=patch + (255,))
        d.ellipse([cx + 0.1 * s, g - 0.74 * s, cx + 0.36 * s, g - 0.44 * s], fill=patch + (255,))
        hx, hy = (cx + 0.82 * s, g - 0.2 * s + bob * 0.6) if graze else (cx + 0.80 * s, g - 1.02 * s + bob)
        d.line([(cx + 0.4 * s, g - 0.8 * s), (hx - 0.06 * s, hy)], fill=coat + (255,), width=int(s * 0.28))
        d.ellipse([hx - 0.2 * s, hy - 0.16 * s, hx + 0.16 * s, hy + 0.16 * s], fill=coat + (255,))
        d.ellipse([hx + 0.0 * s, hy - 0.06 * s, hx + 0.24 * s, hy + 0.15 * s], fill=(236, 172, 160, 255))
        d.ellipse([hx - 0.06 * s, hy - 0.08 * s, hx - 0.01 * s, hy - 0.03 * s], fill=(10, 10, 10, 255))
        d.polygon([(hx - 0.16 * s, hy - 0.08 * s), (hx - 0.32 * s, hy - 0.14 * s), (hx - 0.18 * s, hy + 0.02 * s)], fill=patch + (255,))
    if face < 0:
        lay = lay.transpose(Image.FLIP_LEFT_RIGHT)
        cx = lay.width - cx
    _paste(img, lay, int(x - cx), int(y - g))


def _saguaro(d, x, y, s, k=0.5):
    """saguaro cactus, s = height in px"""
    w = 0.13 * s; c, l = (66, 104, 62, 255), (104, 146, 84, 255)
    d.ellipse([x - 0.3 * s, y - 0.05 * s, x + 0.45 * s, y + 0.05 * s], fill=(150, 112, 74, 255))
    for side, h0, h1 in ((-1, 0.38 + 0.1 * k, 0.72), (1, 0.5 - 0.1 * k, 0.84)):
        ax = x + side * 0.3 * s
        d.line([(x, y - h0 * s), (ax, y - h0 * s)], fill=c, width=max(2, int(w * 0.9)))
        d.rounded_rectangle([ax - w * 0.45, y - h1 * s, ax + w * 0.45, y - h0 * s + w * 0.4], radius=max(1, int(w * 0.4)), fill=c)
    d.rounded_rectangle([x - w * 0.6, y - s, x + w * 0.6, y], radius=max(1, int(w * 0.55)), fill=c)
    d.line([(x - w * 0.2, y - 0.95 * s), (x - w * 0.2, y - 0.03 * s)], fill=l, width=max(1, int(w * 0.25)))


def _boulder(img, x, y, r, ang):
    """a big desert rock resting on (x, y); r = half width in px, ang = how far it has been rolled (radians)"""
    sh = soft_blob((r * 2.7, r * 0.6), (0, 0, 0), 120, 6); _paste(img, sh, int(x - sh.width / 2), int(y - sh.height / 2))
    rg = random.Random(8); n = 13
    rad = [1 + rg.uniform(-0.13, 0.10) for _ in range(n)]
    c = r * 1.4; S = int(2 * c); lay = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    pt = lambda q, k: (c + math.cos(q + ang) * r * k, c + math.sin(q + ang) * r * k * 0.84)
    out = [pt(2 * math.pi * i / n, rad[i]) for i in range(n)]
    d.polygon(out, fill=(150, 104, 74, 255))
    mid = [pt(2 * math.pi * i / n + 0.2, 0.55 * rad[(i * 5) % n]) for i in range(n)]
    for i in range(n):                                     # facets lit from the upper left
        a = 2 * math.pi * (i + 0.5) / n + ang; lit = 0.86 + 0.34 * math.cos(a + 2.2)
        d.polygon([out[i], out[(i + 1) % n], mid[(i + 1) % n], mid[i]], fill=tuple(int(v * lit) for v in (188, 136, 100)) + (255,))
    d.polygon(mid, fill=(204, 154, 116, 255))
    for i in (1, 6, 9):
        d.line([mid[i], pt(2 * math.pi * i / n + 0.5, 0.2)], fill=(134, 92, 66, 255), width=max(2, int(r * 0.05)))
    _paste(img, lay, int(x - c), int(y - r * 0.80 - c))


def _crater(d, P, x, y, r):
    for k, c in ((1.35, (120, 92, 60)), (1.0, (84, 62, 42)), (0.72, (50, 38, 30))):
        d.polygon([P(x + r * k * (1 + 0.10 * math.sin(q * 2.1 + x)) * math.cos(q * math.pi / 14),
                     y + r * k * 0.95 * (1 + 0.08 * math.sin(q * 1.7)) * math.sin(q * math.pi / 14)) for q in range(28)], fill=c + (255,))


def _inset(img, v, k, t):
    """round close-up of where the ball ended up. v: {"kind": pocket | cup | boot, "px": [x, y], "r"}; k = seconds since it opened"""
    R = v.get("r", 235); a = min(1.0, k / 0.25); r = int(R * (0.6 + 0.4 * (1 - (1 - a) ** 3)))
    S = R * 2; lay = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    u = S / 100.0
    def pt(*q):
        return [(a_ * u, b_ * u) for a_, b_ in q]
    d.rectangle([0, 0, S, S], fill=(112, 176, 116, 255)); d.rectangle([0, 0, S, 38 * u], fill=(150, 200, 232, 255))
    drop = v.get("drop", 0.45); q = min(1.0, max(0.0, (k - drop) / 0.4)); e = q * q
    by0, by1 = -8.0, {"pocket": 62.0, "cup": 64.0, "boot": 44.0}[v["kind"]]
    bx, by = 50.0 if v["kind"] != "boot" else 37.0, by0 + (by1 - by0) * e
    if q >= 1:                                             # tiny settle bounce
        by -= 3.5 * math.exp(-(k - drop - 0.4) * 7) * abs(math.sin((k - drop - 0.4) * 11))
    def ball(rr=9.5):
        paste_ball(lay, bx * u, by * u, rr * u, int(min(k, drop + 0.5) * 24))
    if v["kind"] == "pocket":                              # front pocket of a pair of shorts
        d.rectangle([0, 0, S, 24 * u], fill=(70, 120, 200, 255))                       # shirt
        d.rectangle([0, 24 * u, S, S], fill=(198, 178, 136, 255))                      # shorts
        d.rectangle([0, 24 * u, S, 33 * u], fill=(120, 78, 46, 255))                   # belt
        for x_ in (12, 80):
            d.rectangle([x_ * u, 22 * u, (x_ + 6) * u, 35 * u], fill=(176, 156, 116, 255))
        d.ellipse([24 * u, 46 * u, 76 * u, 66 * u], fill=(60, 48, 34, 255))            # open pocket
        ball()
        rim = pt((20, 55), (32, 61.5), (50, 64.5), (68, 61.5), (80, 55))
        d.polygon(rim + pt((81, 80), (77, 91), (68, 95), (32, 95), (23, 91), (19, 80)), fill=(214, 196, 156, 255))
        d.line(rim + pt((81, 80), (77, 91), (68, 95), (32, 95), (23, 91), (19, 80), (20, 55)), fill=(146, 124, 84, 255), width=int(1.3 * u), joint="curve")
        d.line(rim, fill=(120, 98, 62, 255), width=int(1.8 * u), joint="curve")
        st = [(23.5, 62), (33, 66.5), (50, 69), (67, 66.5), (76.5, 62), (77.5, 80), (74, 88.5), (67, 91.5), (33, 91.5), (26, 88.5), (22.5, 80), (23.5, 62)]
        for (xa, ya), (xb, yb) in zip(st[:-1], st[1:]):
            n_ = max(1, int(math.hypot(xb - xa, yb - ya) / 3.2))
            for i_ in range(n_):
                q0, q1 = i_ / n_, (i_ + 0.55) / n_
                d.line(pt((xa + (xb - xa) * q0, ya + (yb - ya) * q0), (xa + (xb - xa) * q1, ya + (yb - ya) * q1)), fill=(250, 238, 206, 255), width=max(2, int(0.8 * u)))
    elif v["kind"] == "cup":                               # plastic cup with a red drink
        d.ellipse([28 * u, 86 * u, 76 * u, 95 * u], fill=(70, 130, 78, 255))
        d.polygon(pt((27, 34), (73, 34), (66, 92), (34, 92)), fill=(236, 244, 250, 255))
        d.polygon(pt((29.5, 52), (70.5, 52), (65, 90), (35, 90)), fill=(214, 44, 74, 255))
        d.ellipse([29.5 * u, 48 * u, 70.5 * u, 56 * u], fill=(236, 84, 108, 255))
        if q > 0: ball(9)
        if by > 45:
            m = Image.new("RGBA", lay.size, (0, 0, 0, 0))
            ImageDraw.Draw(m).polygon(pt((29.5, 56), (70.5, 56), (65, 90), (35, 90)), fill=(214, 44, 74, 120)); lay.alpha_composite(m)
        s_ = (k - drop - 0.28) / 0.7
        if 0 < s_ < 1:
            rg = random.Random(4)
            for _ in range(16):
                vx, vy = rg.uniform(-32, 32), rg.uniform(40, 85)
                x_, y_ = 50 + vx * s_, 50 - vy * s_ + 80 * s_ * s_; w_ = rg.uniform(1, 2.4)
                d.ellipse([(x_ - w_) * u, (y_ - w_) * u, (x_ + w_) * u, (y_ + w_) * u], fill=(226, 52, 84, 255))
        d.line(pt((27, 34), (34, 92)), fill=(255, 255, 255, 255), width=int(1.4 * u)); d.line(pt((73, 34), (66, 92)), fill=(200, 214, 224, 255), width=int(1.4 * u))
        d.ellipse([27 * u, 30.5 * u, 73 * u, 37.5 * u], outline=(255, 255, 255, 255), width=int(1.6 * u))
    else:                                                  # a boot on the back of a cart
        d.rectangle([0, 84 * u, S, S], fill=(240, 240, 234, 255)); d.rectangle([0, 84 * u, S, 87 * u], fill=(190, 192, 190, 255))
        d.ellipse([20 * u, 28 * u, 55 * u, 41 * u], fill=(44, 28, 18, 255))
        ball(8.5)
        d.polygon(pt((20, 35), (26, 39.5), (37, 41.5), (49, 39.5), (55, 35), (55, 56), (64, 62), (82, 66), (89, 73), (89, 80), (20, 80)), fill=(138, 90, 50, 255))
        d.polygon(pt((19, 78), (90, 78), (90, 84), (46, 84), (44, 82), (40, 84), (19, 84)), fill=(50, 38, 30, 255))
        d.line(pt((20, 35), (26, 39.5), (37, 41.5), (49, 39.5), (55, 35)), fill=(206, 152, 96, 255), width=int(2 * u), joint="curve")
        for i_ in range(4):
            d.line(pt((46 + i_ * 3, 46 + i_ * 5), (58 + i_ * 3, 43 + i_ * 5.6)), fill=(240, 226, 196, 255), width=int(1.5 * u))
    m = Image.new("L", (S, S), 0); ImageDraw.Draw(m).ellipse([3, 3, S - 4, S - 4], fill=255); lay.putalpha(m)
    ImageDraw.Draw(lay).ellipse([3, 3, S - 4, S - 4], outline=(255, 255, 255, 255), width=10)
    lay = lay.resize((2 * r, 2 * r), Image.LANCZOS)
    px, py = v.get("px", [770, 1130]); sh = soft_blob((2.2 * r, 2.2 * r), (0, 0, 0), 120, 18)
    _paste(img, _fade(sh, a), int(px - sh.width / 2), int(py - sh.height / 2 + 10))
    _paste(img, _fade(lay, a), int(px - r), int(py - r))


@lru_cache(None)
def _replay_base(key):
    import json as _j
    spec = _j.loads(key)
    h = _hole_cfg(spec)
    cam = spec.get("camera", {})
    P = _Proj(h["far"], lat=float(spec.get("lat", max(40.0, h["far"] * 0.08))),
              tee_x=cam.get("tee_x", 660), far_x=cam.get("far_x", 420))
    tod = TOD[spec.get("tod", "day")]
    img = np.zeros((H, W, 3))
    hz = int(P.hz)
    # sky
    sky_h = max(hz + 40, 2)
    img[:sky_h] = vgrad(sky_h, W, tod["sky"])[:, :, :]
    # ground: inverse projection per pixel
    ys_s = np.arange(hz + 1, H)[:, None].astype(float)
    d = P.A / (ys_s - P.hz)
    wy = d - P.cb
    wx = P.inv_x(np.arange(W)[None, :].astype(float), d)
    wy = np.broadcast_to(wy, wx.shape)
    c_rough = np.array(spec.get("rough", tod["fair"]), float) * 0.72
    c_fair = np.array(tod["fair"], float) * 1.1
    c_green = np.minimum(255, np.array(tod["fair"], float) * 1.38)
    g = np.zeros(wx.shape + (3,)); g[:] = c_rough
    noise = fbm(H - hz - 1, W, 5, octaves=6, base=10)
    g *= (0.88 + 0.22 * noise)[..., None]
    cx = _centerline(h["route"], wy)
    fw = h["fairway_width"]
    fair = (np.abs(wx - cx) < fw / 2) & (wy > (25 if h.get("tee", True) else -1e9)) & (wy < h["green"][1] - h["green_r"] * 0.6)
    stripes = (np.floor(wy / 14) % 2)[..., None]
    gf = c_fair * (0.95 + 0.08 * stripes) * (0.93 + 0.14 * noise)[..., None]
    g = np.where(fair[..., None], gf, g)
    # tee box
    tee = (np.abs(wx) < 9) & (wy > -9) & (wy < 6)
    if h.get("tee", True):
        g = np.where(tee[..., None], c_fair * 1.12, g)
    # extra greens (e.g. other holes the ball rolled past)
    for eg in spec.get("hole", {}).get("other_greens", []):
        m = np.hypot(wx - eg[0], (wy - eg[1]) * 1.15) < eg[2] if len(eg) > 2 else np.hypot(wx - eg[0], wy - eg[1]) < 14
        g = np.where(m[..., None], c_green * 0.94, g)
    # green with fringe
    gd_ = np.hypot(wx - h["green"][0], (wy - h["green"][1]) * 1.1)
    g = np.where((gd_ < h["green_r"] + 3)[..., None], c_fair * 1.18, g)
    g = np.where((gd_ < h["green_r"])[..., None], c_green * (0.97 + 0.06 * noise)[..., None], g)
    # bunkers [x, y, rx, ry]
    for b in spec.get("hole", {}).get("bunkers", []):
        rx, ry = (b[2], b[3]) if len(b) > 3 else (b[2], b[2])
        m = ((wx - b[0]) / rx) ** 2 + ((wy - b[1]) / ry) ** 2
        g = np.where((m < 1.25)[..., None], g * 0.8, g)
        g = np.where((m < 1)[..., None], np.array([228, 208, 160.0]) * (0.92 + 0.1 * noise)[..., None], g)
    # water [x, y, rx, ry]
    for wtr in spec.get("hole", {}).get("water", []):
        m = ((wx - wtr[0]) / wtr[2]) ** 2 + ((wy - wtr[1]) / wtr[3]) ** 2
        g = np.where((m < 1)[..., None], np.array([40, 110, 180.0]) * (0.85 + 0.3 * noise)[..., None], g)
    # island green: redraw the green (with fringe and a thin bulkhead edge) on top of the water
    if spec.get("hole", {}).get("island"):
        g = np.where((gd_ < h["green_r"] + 4.5)[..., None], np.array([150, 120, 80.0]), g)
        g = np.where((gd_ < h["green_r"] + 3)[..., None], c_fair * 1.18, g)
        g = np.where((gd_ < h["green_r"])[..., None], c_green * (0.97 + 0.06 * noise)[..., None], g)
    # a country border painted across the hole at y = border (dashed line), ground beyond it slightly cooler
    if spec.get("hole", {}).get("border") is not None:
        by_ = float(spec["hole"]["border"])
        g = np.where((wy > by_)[..., None], g * np.array([0.82, 0.96, 1.25]), g)
        lw = float(spec["hole"].get("border_w", 0.9))
        g = np.where(((np.abs(wy - by_) < lw) & (np.floor(wx / 4) % 2 == 0))[..., None], np.array([255, 225, 70.0]), g)
    # cart path polyline
    if spec.get("hole", {}).get("path"):
        pd_ = _seg_dist(wx, wy, spec["hole"]["path"])
        g = np.where((pd_ < 2.2)[..., None], np.array([196, 190, 176.0]) * (0.95 + 0.08 * noise)[..., None], g)
    # distance haze
    k = np.clip((wy / (h["far"] * 2.5)), 0, 1)[..., None] ** 1.5
    haze = (np.array(tod["sky"][-1][1], float) + c_rough) / 2
    g = g * (1 - 0.45 * k) + haze * 0.45 * k
    img[hz + 1:] = g
    out = _np2img(np.dstack([img, np.full((H, W), 255.0)]))
    dr = ImageDraw.Draw(out)
    shadows = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sdr = ImageDraw.Draw(shadows)
    # trees along both sides, far to near
    rng = random.Random(spec.get("seed", 3))
    trees = []
    yy = -20.0
    while yy < h["far"] * 1.5 and spec.get("hole", {}).get("trees", True):      # "trees": false = open links land
        for side in (-1, 1):
            off = fw / 2 + rng.uniform(22, 60)
            trees.append((float(_centerline(h["route"], yy)) + side * off + rng.uniform(-8, 8), yy + rng.uniform(-10, 10)))
        yy += rng.uniform(16, 30)
    path_pts = spec.get("hole", {}).get("path", [])
    for tx, ty in sorted(trees, key=lambda p: -p[1]):
        if path_pts and _seg_dist(np.array([tx]), np.array([ty]), path_pts)[0] < 8:
            continue
        if any(((tx - w_[0]) / (w_[2] + 6)) ** 2 + ((ty - w_[1]) / (w_[3] + 6)) ** 2 < 1
               for w_ in spec.get("hole", {}).get("water", [])):
            continue
        sx, sy = P(tx, ty)
        if spec.get("hole", {}).get("cacti"):              # Sonoran desert: saguaros instead of trees
            _saguaro(dr, sx, sy, max(7, 11 * P.scale(ty)), rng.random())
            continue
        r = max(3, 7.5 * P.scale(ty))
        kk = min(1, max(0.0, ty) / (h["far"] * 2.5)) ** 1.5
        base_t = [min(255, int(v * 1.25)) for v in tod["trees"]]
        tc = tuple(int(v * (1 - 0.4 * kk) + tod["sky"][-1][1][i] * 0.4 * kk) for i, v in enumerate(base_t))
        sdr.ellipse([sx - r * 0.9, sy - r * 0.25, sx + r * 1.2, sy + r * 0.25], fill=(0, 0, 0, 255))
        out.alpha_composite(_fade(shadows, 0.28)); shadows.paste((0, 0, 0, 0), (0, 0, W, H))
        dr.ellipse([sx - r, sy - 2.3 * r, sx + r, sy - 0.2 * r], fill=tc + (255,))
        dr.ellipse([sx - r * 0.55, sy - 2.15 * r, sx + r * 0.3, sy - 1.3 * r], fill=tuple(min(255, int(v * 1.35)) for v in tc) + (255,))
    # hero trees a ball can get stuck in: [x, y, height_yd, crown_radius_yd]
    for k_, bt in enumerate(sorted(spec.get("hole", {}).get("big_trees", []), key=lambda b: -b[1])):
        _big_tree(out, P, *bt, color=tod["trees"], seed=k_ + 11)
    # minefield warning signs: [[x, y], ...]
    for mx, my in sorted(spec.get("hole", {}).get("mines", []), key=lambda m: -m[1]):
        sx, sy = P(mx, my); q = max(13, 3.4 * P.scale(my))
        dr.line([(sx, sy), (sx, sy - 1.5 * q)], fill=(120, 110, 95, 255), width=max(3, int(q * 0.14)))
        dr.polygon([(sx - q, sy - 1.2 * q), (sx + q, sy - 1.2 * q), (sx, sy - 2.9 * q)], fill=(214, 40, 36, 255))
        dr.polygon([(sx - 0.62 * q, sy - 1.42 * q), (sx + 0.62 * q, sy - 1.42 * q), (sx, sy - 2.46 * q)], fill=(255, 250, 235, 255))
        dr.line([(sx, sy - 2.1 * q), (sx, sy - 1.75 * q)], fill=(20, 20, 20, 255), width=max(2, int(q * 0.16)))
        dr.ellipse([sx - 0.09 * q, sy - 1.62 * q, sx + 0.09 * q, sy - 1.46 * q], fill=(20, 20, 20, 255))
    # horizon tree line
    for x in range(0, W, 6):
        hgt = 14 + 10 * math.sin(x / 37) + 6 * math.sin(x / 11)
        dr.rectangle([x, hz - hgt, x + 6, hz + 2], fill=tuple(int(v * 0.8) for v in tod["trees"]) + (255,))
    # yardage markers every 100 yd along the left edge of the fairway
    step = 100 if h["far"] < 700 else 200
    for yd in (range(step, int(h["green"][1] - 30), step) if spec.get("markers", True) else []):
        sx, sy = P(float(_centerline(h["route"], yd)) - fw / 2 - 6, yd)
        _tag(out, f"{yd}", sx - 30, sy, size=max(20, int(30 * min(1.3, P.scale(yd) / P.scale(0) * 1.6))),
             fg=(255, 255, 255), bg=(20, 40, 25), alpha=0.75)
    return out.filter(ImageFilter.GaussianBlur(0.5)), P, h


def _shot_pos(s, u):
    """world position of the ball u in [0,1] through shot s"""
    (x0, y0), (x1, y1) = s["from"], s["to"]
    kind = s.get("type", "air")
    if kind == "air":
        x = x0 + (x1 - x0) * u + s.get("curve", 0) * 4 * u * (1 - u)
        y = y0 + (y1 - y0) * u
        hgt = s.get("height", max(8, 0.09 * math.hypot(x1 - x0, y1 - y0)))
        # slightly asymmetric flight: apex at ~55 %
        z = hgt * math.sin(math.pi * u ** 0.85) + s.get("z0", 0) + (s.get("z1", 0) - s.get("z0", 0)) * u
        return x, y, z
    # ground roll (optionally along 'via' points, e.g. a cart path), with optional small hops
    pts = [tuple(s["from"])] + [tuple(p) for p in s.get("via", [])] + [tuple(s["to"])]
    segs = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]
    tot = sum(segs) or 1
    dist = tot * u
    for (a, b), L in zip(zip(pts[:-1], pts[1:]), segs):
        if dist <= L or L == segs[-1]:
            k = dist / L if L else 1
            x, y = a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
            break
        dist -= L
    z = 0.0
    hops = s.get("hops", 0)
    if hops:
        hu = u * hops * 1.6
        if hu < hops:
            n = int(hu)
            z = s.get("hop_height", 5) * (0.5 ** n) * math.sin(math.pi * (hu - n))
    return x, y, z


def make_replay(spec, dur, cues=None):
    import json as _j
    cues = cues or [0.0]
    base, P, h = _replay_base(_j.dumps(spec, sort_keys=True))
    shots = spec.get("shots", [])
    times = []
    for s in shots:
        c = cues[min(s.get("cue", 0), len(cues) - 1)] + s.get("delay", 0.3)
        dflt = 2.4 if s.get("type", "air") == "air" else 1.6
        times.append((c, s.get("dur", dflt)))
    finish = spec.get("finish")              # "hole": ball drops into the cup at the end of the last shot
    counter = spec.get("counter")             # {"unit": "yd", "final": 515} live distance from the tee
    gx, gy = h["green"]
    flag = spec.get("flag", [gx, gy])

    def ball_state(t):
        pos, trail, moving, done_i = None, [], False, -1
        for i, (s, (t0, sd)) in enumerate(zip(shots, times)):
            if t < t0:
                break
            un = s.get("until")                     # {"cue", "delay"}: forget this shot (ball + tracer) from then on
            if un and t >= cues[min(un.get("cue", 0), len(cues) - 1)] + un.get("delay", 0):
                continue
            u = min(1.0, (t - t0) / sd)
            ue = u if s.get("type", "air") == "air" else 1 - (1 - u) ** 2
            n = max(2, int(40 * ue))
            pts = [_shot_pos(s, ue * k / n) for k in range(n + 1)]
            if s.get("fresh"):          # start a clean slate: earlier tracers are hidden from this shot on
                trail = []
            trail.append((pts, s.get("type", "air"), u))
            pos, moving, done_i = pts[-1], u < 1, i
        return pos, trail, moving, done_i

    zkeys = []
    for zk in spec.get("zoom", []):
        t0 = cues[min(zk.get("cue", 0), len(cues) - 1)] + zk.get("delay", 0)
        S = float(zk.get("scale", 1.0))
        if S == 1.0:
            b = (0.0, 0.0)
        else:
            cx_, cy_ = P(*zk["at"])
            tx_, ty_ = zk.get("screen", [W / 2, 1300])
            b = (tx_ - cx_ * S, ty_ - cy_ * S)
            # keep the crop inside the frame (no empty borders)
            b = (min(0.0, max(W - W * S, b[0])), min(0.0, max(H - H * S, b[1])))
        zkeys.append((t0, zk.get("dur", 0.8), S, b))

    def zoom_state(t):
        s_, b_ = 1.0, (0.0, 0.0)
        for t0, zd, S, b in zkeys:
            if t < t0:
                break
            u = 1 - (1 - min(1.0, (t - t0) / zd)) ** 3
            s_, b_ = s_ + (S - s_) * u, (b_[0] + (b[0] - b_[0]) * u, b_[1] + (b[1] - b_[1]) * u)
        return s_, b_

    raft, boat = spec.get("raft"), spec.get("boat")

    def keyed(keys, t):
        ks = [(cues[min(k["cue"], len(cues) - 1)] + k.get("delay", 0), k["at"]) for k in keys]
        if t <= ks[0][0]:
            return list(ks[0][1])
        for (ta, pa), (tb, pb) in zip(ks[:-1], ks[1:]):
            if t <= tb:
                u = (t - ta) / max(1e-6, tb - ta); u = u * u * (3 - 2 * u)
                return [a + (b - a) * u for a, b in zip(pa, pb)]
        return list(ks[-1][1])

    def bg(t):
        f = base.copy()
        d = ImageDraw.Draw(f)
        flag = list(spec.get("flag", [gx, gy]))
        if raft:                                   # floating green that is winched to a new distance
            rx_, ry_ = keyed(raft["keys"], t); r_ = raft.get("r", 14)
            flag = [rx_ + raft.get("pin", [0, 0])[0], ry_ + raft.get("pin", [0, 0])[1]]
            def disc(r, col, dy=0):
                d.polygon([(a, b + dy) for a, b in (P(rx_ + r * math.cos(q * math.pi / 24), ry_ + r * 0.85 * math.sin(q * math.pi / 24))
                                                     for q in range(48))], fill=col + (255,))
            disc(r_ + 5.5, (30, 86, 146)); disc(r_ + 4, (120, 94, 62), 7); disc(r_ + 4, (170, 138, 92)); disc(r_ + 2.6, (66, 140, 66)); disc(r_, (104, 206, 106))
            for bx_, by_ in raft.get("bunkers", []):
                d.polygon([P(rx_ + bx_ + 3 * math.cos(q * math.pi / 12), ry_ + by_ + 2 * math.sin(q * math.pi / 12)) for q in range(24)], fill=(232, 212, 166, 255))
        if boat:
            x_, y_ = keyed(boat["keys"], t); x_, y_ = P(x_, y_); q = boat.get("size", 34); y_ += 2 * math.sin(t * 4)
            d.polygon([(x_ - 1.5 * q, y_ - 0.5 * q), (x_ + 1.7 * q, y_ - 0.5 * q), (x_ + 1.1 * q, y_ + 0.1 * q), (x_ - 1.2 * q, y_ + 0.1 * q)], fill=(150, 84, 44, 255))
            d.line([(x_ - 1.5 * q, y_ - 0.5 * q), (x_ + 1.7 * q, y_ - 0.5 * q)], fill=(250, 240, 220, 255), width=4)
            for px_ in (-0.9, 0.8):
                d.line([(x_ + px_ * q, y_ - 0.5 * q), (x_ + px_ * q, y_ - 1.3 * q)], fill=(240, 240, 235, 255), width=3)
            d.polygon([(x_ - 1.15 * q, y_ - 1.3 * q), (x_ + 1.05 * q, y_ - 1.3 * q), (x_ + 0.85 * q, y_ - 1.55 * q), (x_ - 0.95 * q, y_ - 1.55 * q)], fill=(250, 250, 245, 255))
        # lake being drained: water ellipse shrinks and uncovers the balls on the bottom
        dn = spec.get("drain")
        if dn:
            x0_, y0_, rx0, ry0 = dn["at"]
            el = lambda k_, c_: d.polygon([P(x0_ + rx0 * k_ * math.cos(q * math.pi / 40), y0_ + ry0 * k_ * math.sin(q * math.pi / 40)) for q in range(80)], fill=c_ + (255,))
            t0_ = cues[min(dn.get("cue", 0), len(cues) - 1)] + dn.get("delay", 0)
            k_ = min(1.0, max(0.0, (t - t0_) / dn.get("dur", 3)))
            el(1.06, (110, 86, 56)); el(1.0, (134, 104, 70)); el(0.8, (118, 90, 60))
            rg = random.Random(5)
            for yy_, xx_ in sorted(((rg.uniform(-1, 1), rg.uniform(-1, 1)) for _ in range(dn.get("balls", 500))), reverse=True):
                if xx_ * xx_ + yy_ * yy_ < 0.86:
                    bx_, by_ = P(x0_ + xx_ * rx0, y0_ + yy_ * ry0); r_ = max(3.5, dn.get("ball_yd", 0.9) * P.scale(y0_ + yy_ * ry0))
                    d.ellipse([bx_ - r_, by_ - 0.6 * r_, bx_ + 1.4 * r_, by_ + r_], fill=(84, 64, 44, 255))
                    d.ellipse([bx_ - r_, by_ - r_, bx_ + r_, by_ + r_], fill=(236, 232, 220, 255))
                    d.ellipse([bx_ - 0.6 * r_, by_ - 0.75 * r_, bx_ + 0.2 * r_, by_], fill=(255, 255, 255, 255))
            if k_ < 1:
                q_ = math.sqrt(1 - k_)
                el(q_, (44, 112, 176)); el(q_ * 0.82, (52, 124, 190))
        # bombs: [{"at", "cue", "delay", "px", "crater"}] fall from the sky, explode and leave a crater
        bombs = [(b_, cues[min(b_.get("cue", 0), len(cues) - 1)] + b_.get("delay", 0)) for b_ in spec.get("bombs", [])]
        for x_, y_, r_ in spec.get("hole", {}).get("craters", []):
            _crater(d, P, x_, y_, r_)
        for b_, tb_ in bombs:
            if t >= tb_ + 0.1 and b_.get("crater", 4):
                _crater(d, P, *b_["at"], b_.get("crater", 4))
        for x_, y_ in sorted(spec.get("red_flags", []), key=lambda m_: -m_[1]):
            sx_, sy_ = P(x_, y_); q = max(24, 7 * P.scale(y_)); wv_ = math.sin(t * 7 + x_) * 0.08 * q
            d.line([(sx_, sy_), (sx_, sy_ - 2 * q)], fill=(240, 236, 225, 255), width=max(3, int(q * 0.09)))
            d.polygon([(sx_, sy_ - 2 * q), (sx_ + q, sy_ - 1.9 * q + wv_), (sx_ + q, sy_ - 1.25 * q + wv_), (sx_, sy_ - 1.3 * q)], fill=(222, 32, 32, 255))
        # standing / walking props, far to near: animals, golf carts, spectators
        pr_ = [(a_["at"][1], "a", a_) for a_ in spec.get("animals", [])] + [(c_[1], "c", c_) for c_ in spec.get("carts", [])] + \
              [(p_["at"][1], "p", p_) for p_ in spec.get("people", [])] + \
              [(c_[1], "car", c_) for c_ in spec.get("cars", [])] + \
              [(s_[1], "stand", s_) for s_ in spec.get("stands", [])] + \
              [(s_[1], "tent", s_) for s_ in spec.get("tents", [])]       # cars: [[x, y, length_yd, colour_k, face]]; stands/tents: [[x, y, w, depth, h]]
        # boulder: {"at", "r": yards, "moves": [{"cue", "delay", "dur", "by": [dx, dy]}]}; people with "push": true shove it along
        bo_ = spec.get("boulder"); bdx, bdy, heave = 0.0, 0.0, 0.0
        if bo_:
            for m_ in bo_.get("moves", []):
                k_ = (t - cues[min(m_.get("cue", 0), len(cues) - 1)] - m_.get("delay", 0)) / m_.get("dur", 0.8)
                heave = max(heave, 1.0 if -0.5 < k_ < 1 else 0.0); k_ = min(1.0, max(0.0, k_)); k_ = k_ * k_ * (3 - 2 * k_)
                bdx += m_["by"][0] * k_; bdy += m_["by"][1] * k_
            pr_.append((bo_["at"][1], "b", bo_))
        for _y, kd_, o_ in sorted(pr_, key=lambda m_: -m_[0]):
            if kd_ == "a":
                wk_ = o_.get("walk", 0) * t
                x_, y_ = P(o_["at"][0] + wk_, o_["at"][1]); ph_ = o_.get("ph", 0)
                _animal(f, x_, y_, o_.get("size", 2.6) * P.scale(o_["at"][1]), o_.get("kind", "cow"), o_.get("face", 1), t, ph_, o_.get("graze", True))
            elif kd_ == "b":
                x_, y_ = P(o_["at"][0] + bdx, o_["at"][1] + bdy)
                _boulder(f, x_, y_, o_["r"] * P.scale(o_["at"][1]), bdx / o_["r"]); d = ImageDraw.Draw(f)
            elif kd_ == "c":
                x_, y_ = P(o_[0], o_[1]); _cart(d, x_, y_, o_[2] * P.scale(o_[1]))
            elif kd_ == "stand":
                _stand(d, P, *o_[:5])
            elif kd_ == "tent":
                _tent(d, P, *o_[:5])
            elif kd_ == "car":
                x_, y_ = P(o_[0], o_[1])
                _car(d, x_, y_, o_[2] * P.scale(o_[1]), o_[3] if len(o_) > 3 else 0, o_[4] if len(o_) > 4 else 1)
            else:
                q_ = list(o_["at"]); rn_ = o_.get("run")        # "run": {"cue", "delay", "to": [x, y], "dur"}
                if rn_:
                    k_ = (t - cues[min(rn_.get("cue", 0), len(cues) - 1)] - rn_.get("delay", 0)) / rn_.get("dur", 1.5)
                    k_ = min(1.0, max(0.0, k_)); q_ = [a_ + (b_ - a_) * k_ for a_, b_ in zip(q_, rn_["to"])]
                if o_.get("push"):
                    q_ = [q_[0] + bdx + heave * 0.25 * math.sin(t * 22 + o_.get("k", 0)), q_[1] + bdy]
                x_, y_ = P(*q_)
                if rn_ and 0 < k_ < 1:
                    y_ -= abs(math.sin(t * 16)) * 0.5 * P.scale(q_[1])
                _person(d, x_, y_, o_.get("size", 3.2) * P.scale(o_["at"][1]), o_.get("k", 0), o_.get("sit", False), o_.get("cup", False))
        # throw: [{"from": [x, y, rx, ry], "to": [x, y, rx, ry], "cue", "delay", "dur", "n", "height", "seed"}]
        # a shower of beer cans and paper cups tossed from the crowd area onto the tee / green (celebrations)
        for th_ in spec.get("throw", []):
            t0_ = cues[min(th_.get("cue", 0), len(cues) - 1)] + th_.get("delay", 0)
            if t < t0_:
                continue
            rg_ = random.Random(th_.get("seed", 3)); span_ = th_.get("dur", 3.0)
            fx0, fy0, frx, fry = th_["from"]; tx0, ty0, trx, try_ = th_["to"]
            for j_ in range(th_.get("n", 40)):
                st_ = t0_ + rg_.uniform(0, span_ * 0.7); fl_ = rg_.uniform(0.9, 1.5)
                ax_, ay_ = fx0 + rg_.uniform(-frx, frx), fy0 + rg_.uniform(-fry, fry)
                bx_, by_ = tx0 + rg_.uniform(-trx, trx), ty0 + rg_.uniform(-try_, try_)
                hz_ = th_.get("height", 6) * rg_.uniform(0.6, 1.3); kind_ = rg_.random(); spin_ = rg_.uniform(-14, 14)
                k_ = (t - st_) / fl_
                if k_ < 0:
                    continue
                k_ = min(1.0, k_)
                x_, y_ = P(ax_ + (bx_ - ax_) * k_, ay_ + (by_ - ay_) * k_, hz_ * 4 * k_ * (1 - k_))
                q_ = max(7.0, 0.9 * P.scale(ay_ + (by_ - ay_) * k_))
                a_ = (spin_ * (t - st_)) if k_ < 1 else spin_
                ca_, sa_ = math.cos(a_), math.sin(a_)
                hw_, hh_ = (0.33 * q_, 0.55 * q_)
                poly_ = [(x_ + ca_ * px_ - sa_ * py_, y_ + sa_ * px_ + ca_ * py_) for px_, py_ in ((-hw_, -hh_), (hw_, -hh_), (hw_, hh_), (-hw_, hh_))]
                if kind_ < 0.45:                           # beer can: silver body with a coloured band
                    d.polygon(poly_, fill=(206, 212, 220, 255))
                    mid_ = [(x_ + ca_ * px_ - sa_ * py_, y_ + sa_ * px_ + ca_ * py_) for px_, py_ in ((-hw_, -0.2 * hh_), (hw_, -0.2 * hh_), (hw_, 0.3 * hh_), (-hw_, 0.3 * hh_))]
                    d.polygon(mid_, fill=((30, 80, 170) if j_ % 2 else (200, 40, 40)) + (255,))
                elif kind_ < 0.85:                         # paper cup, slightly tapered
                    cup_ = [(x_ + ca_ * px_ - sa_ * py_, y_ + sa_ * px_ + ca_ * py_) for px_, py_ in ((-1.1 * hw_, -hh_), (1.1 * hw_, -hh_), (0.7 * hw_, hh_), (-0.7 * hw_, hh_))]
                    d.polygon(cup_, fill=(246, 246, 240, 255), outline=(170, 170, 165, 255))
                else:                                      # cap
                    d.pieslice([x_ - 0.6 * q_, y_ - 0.5 * q_, x_ + 0.6 * q_, y_ + 0.5 * q_], 180, 360, fill=_SHIRTS[j_ % len(_SHIRTS)] + (255,))
                    d.line([(x_, y_), (x_ + 0.9 * q_ * ca_, y_ + 0.9 * q_ * sa_ * 0.3)], fill=_SHIRTS[j_ % len(_SHIRTS)] + (255,), width=max(2, int(q_ * 0.18)))
        # reveal: {"at": [x, y, rx, ry], "cue", "delay"}: glowing outline (e.g. a bunker nobody recognised)
        rv = spec.get("reveal")
        if rv:
            k_ = (t - cues[min(rv.get("cue", 0), len(cues) - 1)] - rv.get("delay", 0)) / 0.4
            if k_ > 0:
                x0_, y0_, rx_, ry_ = rv["at"]; k_ = min(1.0, k_)
                pts_ = [P(x0_ + rx_ * k_ * (1 + 0.08 * math.sin(3 * q * math.pi / 30)) * math.cos(q * math.pi / 30), y0_ + ry_ * k_ * math.sin(q * math.pi / 30)) for q in range(61)]
                lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
                ld.line(pts_, fill=(255, 60, 50, 200 + int(55 * math.sin(t * 8))), width=9, joint="curve")
                f.alpha_composite(lay); d = ImageDraw.Draw(f)
        # club: {"at": [x, y], "cue", "delay", "hold", "size": yards}: an iron resting on the ground behind the ball
        cb_ = spec.get("club")
        if cb_:
            k_ = t - cues[min(cb_.get("cue", 0), len(cues) - 1)] - cb_.get("delay", 0)
            if 0 <= k_ < cb_.get("hold", 99):
                x_, y_ = P(*cb_["at"]); q = cb_.get("size", 3) * P.scale(cb_["at"][1]); y_ -= 0.5 * q * (1 - min(1.0, k_ / 0.35)) ** 2
                d.line([(x_, y_ - 0.06 * q), (x_ - 0.42 * q, y_ - 1.0 * q)], fill=(214, 218, 224, 255), width=max(3, int(0.035 * q)))
                d.line([(x_ - 0.32 * q, y_ - 0.78 * q), (x_ - 0.42 * q, y_ - 1.0 * q)], fill=(30, 30, 34, 255), width=max(5, int(0.06 * q)))
                d.polygon([(x_ - 0.05 * q, y_ - 0.1 * q), (x_ + 0.2 * q, y_ - 0.2 * q), (x_ + 0.25 * q, y_), (x_ - 0.02 * q, y_ + 0.02 * q)], fill=(170, 176, 186, 255), outline=(90, 94, 102, 255))
        # flag
        fx, fy = P(flag[0], flag[1])
        sc = P.scale(flag[1])
        hpx = max(26, 9 * sc * 1.8) * spec.get("flag_h", 1.0)
        d.line([(fx, fy), (fx, fy - hpx)], fill=(250, 250, 250, 255), width=3)
        wv = math.sin(t * 6) * 0.15
        d.polygon([(fx, fy - hpx), (fx + hpx * (0.45 + wv * 0.2), fy - hpx * (0.86 + wv * 0.1)), (fx, fy - hpx * 0.72)], fill=(255, 70, 70, 255))
        cp_ = spec.get("cup_px", 4)                 # half width of the cup in px (bigger for close-ups)
        d.ellipse([fx - cp_, fy - 0.45 * cp_, fx + cp_, fy + 0.45 * cp_], fill=(15, 20, 15, 255))
        pos, trail, moving, done_i = ball_state(t)
        if pos is None and not spec.get("no_tee_ball"):
            # ball waiting on the tee
            pos = (*shots[0]["from"], shots[0].get("z0", 0.0)) if shots else None
        # shark fins patrolling an ellipse in the water: [cx, cy, rx, ry, phase, rad_per_s, size_px]
        for fn_ in spec.get("fins", []):
            a = fn_[4] + fn_[5] * t
            x_, y_ = P(fn_[0] + fn_[2] * math.cos(a), fn_[1] + fn_[3] * math.sin(a))
            x2, _y = P(fn_[0] + fn_[2] * math.cos(a + 0.05 * fn_[5]), fn_[1] + fn_[3] * math.sin(a + 0.05 * fn_[5]))
            _fin(f, x_, y_ + 2 * math.sin(t * 3 + fn_[4]), fn_[6], 1 if x2 >= x_ else -1)
        # tracer(s)
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gdr = ImageDraw.Draw(glow)
        core = ImageDraw.Draw(f)
        for pts, kind, u in trail:
            sp = [P(*p) for p in pts]
            if len(sp) > 1:
                colr = (255, 214, 60) if kind == "air" else (255, 255, 255)
                gdr.line(sp, fill=colr + (150,), width=16, joint="curve")
                core.line(sp, fill=colr + (255,), width=5, joint="curve")
        f.alpha_composite(glow.filter(ImageFilter.GaussianBlur(6)))
        f.alpha_composite(Image.new("RGBA", (W, H), (0, 0, 0, 0)))
        core = ImageDraw.Draw(f)
        for pts, kind, u in trail:
            sp = [P(*p) for p in pts]
            if len(sp) > 1:
                core.line(sp, fill=((255, 230, 120) if kind == "air" else (255, 255, 255)) + (255,), width=5, joint="curve")
        # rest_balls: another player's ball already on the green, shown from its first key on; later keys
        # nudge it (e.g. knocked aside by a ricochet), "hide": {"cue", "delay"} removes it again
        for rb in spec.get("rest_balls", []):
            ks = [(cues[min(k.get("cue", 0), len(cues) - 1)] + k.get("delay", 0), k["at"], k.get("dur", 0.3)) for k in rb["keys"]]
            hd = rb.get("hide")
            if t < ks[0][0] or (hd and t >= cues[min(hd.get("cue", 0), len(cues) - 1)] + hd.get("delay", 0)):
                continue
            q = list(ks[0][1])
            for (ta, pa, _da), (tb, pb, db) in zip(ks[:-1], ks[1:]):
                if t >= tb:
                    q = list(pb)
                elif t >= tb - db:
                    u = (t - (tb - db)) / max(1e-6, db); u = 1 - (1 - u) ** 2
                    q = [a_ + (b_ - a_) * u for a_, b_ in zip(pa, pb)]
            rsx, rsy = P(q[0], q[1], 0)
            rR = max(7, min(26, 1.6 * P.scale(q[1]))) * rb.get("scale", 1.0)
            sh = soft_blob((int(rR * 2.2), int(rR * 0.7)), (0, 0, 0), 110, 2)
            _paste(f, sh, int(rsx - sh.width / 2), int(rsy - sh.height / 2))
            paste_ball(f, rsx, rsy - rR * 0.2, rR, 0)
            if rb.get("tag") and t < ks[0][0] + rb.get("tag_hold", 99):
                _tag(f, rb["tag"], rsx, rsy - rR - 46, size=34, bg=(70, 40, 10))
        # ball (+ shadow), unless it has dropped in the cup
        last_t_end = times[-1][0] + times[-1][1] if times else 0
        holed = finish == "hole" and t >= last_t_end
        # splash: a shot with "splash": true ends in water -> ripple rings, ball gone until the next shot starts
        sunk = False
        for i, (s, (t0, sd)) in enumerate(zip(shots, times)):
            if not s.get("splash") or t < t0 + sd:
                continue
            k = (t - t0 - sd) / 0.9
            if k < 1:
                wx_, wy_ = s["to"]
                cxs, cys = P(wx_, wy_)
                sc_ = max(0.6, P.scale(wy_) / max(1e-6, P.scale(0)) * 3)
                ring = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                rd = ImageDraw.Draw(ring)
                for j in range(2):
                    kk = k - j * 0.25
                    if 0 <= kk < 1:
                        r = (10 + 60 * kk) * sc_
                        rd.ellipse([cxs - r, cys - r * 0.35, cxs + r, cys + r * 0.35], outline=(235, 245, 255, int(230 * (1 - kk))), width=5)
                if k < 0.35:
                    rd.ellipse([cxs - 9 * sc_, cys - 26 * sc_ * (1 - k), cxs + 9 * sc_, cys], fill=(235, 245, 255, int(200 * (1 - k / 0.35))))
                f.alpha_composite(ring)
            if i == done_i and not moving and not s.get("floats"):   # "floats": ball stays visible in the shallows
                sunk = True
        for s, (t0, sd) in zip(shots, times):
            if (s.get("blast") or s.get("caught")) and t >= t0 + sd and shots[done_i] is s:
                sunk = True                          # "caught": the ball vanished into a pocket, cup, boot...
        if sunk:
            pos = None
        if pos is not None and not (holed and t > last_t_end + 0.25):
            bx, by, bz = pos
            sx, sy = P(bx, by, 0)
            px, py = P(bx, by, bz)
            R = max(7, min(26, 1.6 * P.scale(by)))
            if holed:
                R *= max(0.0, 1 - (t - last_t_end) / 0.25)
            if R > 1:
                sh = soft_blob((int(R * 2.2), int(R * 0.7)), (0, 0, 0), 110, 2)
                _paste(f, sh, int(sx - sh.width / 2), int(sy - sh.height / 2))
                paste_ball(f, px, py - R * 0.2, R, int(t * 30))
        # blast: a shot with "blast": true sets something off where it lands (flash, fireball, smoke)
        for b_, tb_ in bombs:                        # the falling bomb itself
            k = (t - tb_ + 0.55) / 0.55
            if 0 <= k < 1:
                x_, y_ = P(*b_["at"]); y_ -= (1 - k) * 1100; x_ += (1 - k) * 160; d = ImageDraw.Draw(f); q = b_.get("px", 70) * 0.28
                d.line([(x_ + 26, y_ - 180), (x_, y_)], fill=(255, 255, 255, 90), width=4)
                d.polygon([(x_ - 0.5 * q, y_ - 2.2 * q), (x_ + 1.1 * q, y_ - 2.2 * q), (x_ + 0.3 * q, y_ - 1.2 * q)], fill=(40, 44, 48, 255))
                d.ellipse([x_ - 0.5 * q, y_ - 1.8 * q, x_ + 0.6 * q, y_ + 0.4 * q], fill=(52, 58, 62, 255))
        for s, (t0, sd) in list(zip(shots, times)) + [({"blast": True, "to": b_["at"], "blast_px": b_.get("px", 70), "bomb": True}, (tb_, 0)) for b_, tb_ in bombs]:
            k = (t - t0 - sd) / 1.3
            if s.get("blast") and 0 <= k < 1:
                cxs, cys = P(*s["to"]); lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
                q = s.get("blast_px", 70); rg = random.Random(7)
                for _ in range(26):
                    a, v = rg.uniform(math.pi * 1.05, math.pi * 1.95), rg.uniform(0.4, 1.7)
                    e = 1 - (1 - k) ** 2.5
                    x_, y_ = cxs + math.cos(a) * v * q * e, cys + math.sin(a) * v * 1.5 * q * e
                    r_ = q * rg.uniform(0.18, 0.42) * (0.5 + k)
                    hot = k < rg.uniform(0.2, 0.5)
                    ld.ellipse([x_ - r_, y_ - r_, x_ + r_, y_ + r_], fill=((255, rg.randint(130, 220), 50) if hot else (74, 68, 62)) + (int(235 * (1 - k) ** 0.7),))
                f.alpha_composite(lay.filter(ImageFilter.GaussianBlur(3)))
                sunk = sunk or not s.get("bomb")
            if s.get("blast") and k >= 0 and done_i >= 0 and shots[done_i] is s:
                pos = None
        # gulls: [{"size": px, "keys": [{"cue", "delay", "at": [x, y, z]}, ...]}]; the beak follows the keys
        for bd in spec.get("birds", []):
            ks = [(cues[min(k["cue"], len(cues) - 1)] + k.get("delay", 0), k["at"]) for k in bd["keys"]]
            if not ks[0][0] <= t <= ks[-1][0]:
                continue
            for (ta, pa), (tb, pb) in zip(ks[:-1], ks[1:]):
                if ta <= t <= tb:
                    u = (t - ta) / max(1e-6, tb - ta)
                    q = [a_ + (b_ - a_) * u for a_, b_ in zip(pa, pb)]
                    x_, y_ = P(*q); xb, _y = P(*pb); xa, _y = P(*pa)
                    fly = max(pa[2], pb[2]) > 0.3
                    if abs(xb - xa) > 1:
                        bd["_face"] = 1 if xb > xa else -1
                    walk = 0 if fly or pa == pb else 2 * abs(math.sin(t * 14))
                    _gull(f, x_, y_ - walk, bd.get("size", 40), t, fly, bd.get("_face", bd.get("face", 1)))
                    break
        # camera zoom: keyframes [{"cue", "delay", "dur", "at": [x, y], "scale": s}] (scale 1 = back to full view)
        zs, zb = zoom_state(t)
        if zs != 1.0 or zb != (0.0, 0.0):
            f = f.transform((W, H), Image.AFFINE, (1 / zs, 0, -zb[0] / zs, 0, 1 / zs, -zb[1] / zs), resample=Image.BILINEAR)

        def Z(px_, py_):
            return px_ * zs + zb[0], py_ * zs + zb[1]
        fx, fy = Z(fx, fy)
        # live distance counter
        c0 = counter.get("from_shot", 0) if counter else 0      # only count from this shot on (e.g. the holed one)
        if counter and pos is not None and (trail or t > 0) and done_i >= c0:
            ox, oy = shots[c0]["from"] if shots else (0, 0)
            dist = math.hypot(pos[0] - ox, pos[1] - oy) * counter.get("mult", 1.0)   # mult 3 -> feet
            final = counter.get("final")
            all_done = done_i == len(shots) - 1 and not moving
            val = final if (all_done and final) else min(dist, final or dist)
            lx, ly = Z(*P(pos[0], pos[1], pos[2]))
            if trail:
                _tag(f, f"{int(round(val)):,} {counter.get('unit', 'yd')}", lx, ly - 58, size=46,
                     fg=(12, 30, 18), bg=(222, 255, 90))
        # hole-in-one flash
        if holed:
            k = (t - last_t_end) / 0.8
            if 0 <= k < 1:
                r = 20 + 160 * k
                ring = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                ImageDraw.Draw(ring).ellipse([fx - r, fy - r * 0.45, fx + r, fy + r * 0.45], outline=(255, 255, 255, int(230 * (1 - k))), width=8)
                f.alpha_composite(ring)
            if spec.get("result"):
                a = min(1.0, max(0.0, (t - last_t_end - 0.1) / 0.3))
                _tag(f, spec["result"], W / 2, RESULT_Y, size=58, fg=(12, 30, 18), bg=(222, 255, 90), alpha=a)
        elif spec.get("result") and times and t >= last_t_end + 0.2:
            a = min(1.0, (t - last_t_end - 0.2) / 0.3)
            _tag(f, spec["result"], W / 2, RESULT_Y, size=54, fg=(12, 30, 18), bg=(222, 255, 90), alpha=a)
        # stroke tally: shots with "stroke": n -> pill above the caption strip showing the latest count
        tally = spec.get("tally")
        if tally and done_i >= 0:
            n = None
            for s in shots[:done_i + 1]:
                n = s.get("stroke", n)
            if n is not None:
                _tag(f, f"{tally.get('prefix', 'STROKE')} {n}", W / 2, tally.get("y", 1745), size=48,
                     fg=(255, 255, 255), bg=tuple(tally.get("bg", (150, 30, 30))))
        # per-shot tag (e.g. "Ball 3") above the ball / splash point while that shot is the latest one
        if done_i >= 0 and shots[done_i].get("tag"):
            s = shots[done_i]
            bx, by, bz = _shot_pos(s, 1.0) if not moving else ball_state(t)[0]
            lx, ly = Z(*P(bx, by, bz))
            _tag(f, s["tag"], lx + s.get("tag_dx", 0), ly - 60 + s.get("tag_dy", 0), size=38)
        if raft and raft.get("show_yd"):
            lx, ly = Z(*P(*flag))
            _tag(f, f"{int(round(keyed(raft['keys'], t)[1]))} yd", lx + 190, ly - 40, size=44, fg=(12, 30, 18), bg=(222, 255, 90))
        # world-pinned labels
        for m in spec.get("labels", []):
            at = cues[min(m.get("cue", 0), len(cues) - 1)] + m.get("delay", 0)
            if at <= t < at + m.get("hold", 99):
                lx, ly = Z(*P(*m["at"]))
                _tag(f, m["text"], lx + m.get("dx", 0), ly + m.get("dy", -40), size=m.get("size", 36),
                     alpha=min(1.0, (t - at) / 0.3))
        # close-up insets: [{"kind": pocket | cup | boot, "cue", "delay", "hold", "px", "at": world point it belongs to}]
        for v in spec.get("insets", []):
            k = t - cues[min(v.get("cue", 0), len(cues) - 1)] - v.get("delay", 0)
            if 0 <= k < v.get("hold", 99):
                if v.get("at"):
                    lx, ly = Z(*P(*v["at"])); ox, oy = v.get("px", [770, 1130])
                    ImageDraw.Draw(f).line([(lx, ly), (ox, oy)], fill=(255, 255, 255, 235), width=6)
                    ImageDraw.Draw(f).ellipse([lx - 12, ly - 12, lx + 12, ly + 12], outline=(255, 255, 255, 255), width=5)
                _inset(f, v, k, t)
        # caption strip (e.g. "5th hole · 450-yd par 4")
        if h.get("label"):
            _tag(f, h["label"], W / 2, 1850, size=38, fg=(255, 255, 255), bg=(10, 28, 16))
        return f
    return bg


# ---------------------------------------------------------------- bag: how many clubs someone actually carried
# Golf bag(s) on the course; clubs pop in (or fly out) one by one to match real counts, timed to voice cues.
@lru_cache(None)
def _bag_body(w, h, color=(28, 72, 44), band=(222, 255, 90)):
    img = Image.new("RGBA", (w + 40, h + 60), (0, 0, 0, 0))
    a = np.zeros((h, w, 4))
    xs = np.linspace(-1, 1, w)
    shade = 0.45 + 0.75 * np.clip(np.sqrt(1 - xs ** 2) * 0.9 + 0.25 * (-xs), 0, 1)
    a[..., :3] = np.array(color, float)[None, None, :] * shade[None, :, None]
    a[..., 3] = 255
    # accent band and a darker base
    a[int(h * 0.10):int(h * 0.16), :, :3] = np.array(band, float)[None, None, :] * shade[None, :, None]
    a[int(h * 0.88):, :, :3] *= 0.55
    body = _np2img(a)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=w // 5, fill=255)
    body.putalpha(mask)
    d = ImageDraw.Draw(body)
    # pocket + strap
    d.rounded_rectangle([int(w * 0.18), int(h * 0.42), int(w * 0.82), int(h * 0.72)], radius=24,
                        fill=tuple(int(v * 0.75) for v in color) + (255,), outline=(255, 255, 255, 60), width=3)
    d.line([(int(w * 0.5), int(h * 0.42)), (int(w * 0.5), int(h * 0.72))], fill=(255, 255, 255, 50), width=3)
    img.alpha_composite(body, (20, 20))
    return img


def _club_layer(kind, length, cover=None):
    """one club pointing up, grip at the bottom of the layer; returns (image, grip anchor y)"""
    wdt = 120
    im = Image.new("RGBA", (wdt, length + 90), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx = wdt // 2
    d.line([(cx, 90), (cx, length + 90)], fill=(205, 210, 215, 255), width=7)        # shaft
    d.line([(cx - 2, 90), (cx - 2, length + 90)], fill=(245, 248, 250, 255), width=2)
    if kind == "wood":
        c = cover or (222, 255, 90)
        d.rounded_rectangle([cx - 38, 0, cx + 38, 110], radius=34, fill=c + (255,))
        d.rounded_rectangle([cx - 38, 80, cx + 38, 110], radius=10, fill=tuple(int(v * 0.7) for v in c) + (255,))
        d.ellipse([cx - 12, -6, cx + 12, 16], fill=tuple(int(v * 0.8) for v in c) + (255,))     # pom-pom
    elif kind == "putter":
        d.rounded_rectangle([cx - 36, 72, cx + 30, 98], radius=8, fill=(60, 64, 70, 255))
    else:  # iron / wedge
        d.polygon([(cx - 6, 66), (cx + 40, 74), (cx + 44, 104), (cx - 6, 100)], fill=(190, 196, 204, 255))
        d.line([(cx + 2, 80), (cx + 38, 84)], fill=(140, 146, 154, 255), width=2)
    return im


def make_bag(spec, dur, cues=None):
    cues = cues or [0.0]
    course = make_course(dur, tod=spec.get("tod", "day"), seed=spec.get("seed", 2), ball="none")
    stages = spec.get("stages", [{"n": 14, "cue": 0}])
    times = [cues[min(s.get("cue", 0), len(cues) - 1)] + s.get("delay", 0.3) for s in stages]
    rng = random.Random(7)
    N = max(s["n"] for s in stages)
    covers = [(222, 255, 90), (255, 92, 92), (120, 200, 255), (255, 210, 63), (180, 140, 255)]
    clubs = []
    for i in range(N):
        kind = "wood" if i % 7 in (0, 3) else "putter" if i % 13 == 12 else "iron"
        clubs.append(dict(kind=kind, cover=covers[i % len(covers)], jit=rng.uniform(-1, 1), len_j=rng.uniform(0.9, 1.1)))
    BWD, BHT, TOPY = 290, 540, 1290

    def count_at(t):
        """(clubs shown as float with pop progress per club, bags, stage index)"""
        n_prev, cur = 0, -1
        for i, (s, t0) in enumerate(zip(stages, times)):
            if t >= t0:
                cur = i
        if cur < 0:
            return [], 1, -1
        s = stages[cur]
        t0 = times[cur]
        n_prev = stages[cur - 1]["n"] if cur > 0 else 0
        n = s["n"]
        step = min(0.06, 1.2 / max(1, abs(n - n_prev)))
        vis = []
        for i in range(max(n, n_prev)):
            if i < min(n, n_prev):
                vis.append((i, 1.0))
            elif n > n_prev:                 # popping in
                vis.append((i, max(0.0, min(1.0, (t - t0 - (i - n_prev) * step) / 0.25))))
            else:                            # flying out
                vis.append((i, -max(0.0, min(1.0, (t - t0 - (n_prev - 1 - i) * step) / 0.35))))
        return vis, s.get("bags", 1), cur

    def bg(t):
        f = course(t)
        vis, nb, cur = count_at(t)
        prev_nb = stages[cur - 1].get("bags", 1) if cur > 0 else (stages[0].get("bags", 1) if cur >= 0 else 1)
        if cur < 0:
            nb = stages[0].get("bags", 1)
        k = 1.0
        if cur >= 0 and nb != prev_nb:
            k = min(1.0, max(0.0, (t - times[cur]) / 0.5))
            k = 1 - (1 - k) ** 3
        centers = [W / 2] if nb == 1 else [W / 2 - 210 * k, W / 2 + 210 * k + (1 - k) * 700]
        # shadows
        sh_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for cx in centers:
            ImageDraw.Draw(sh_layer).ellipse([cx - BWD * 0.75, TOPY + BHT - 30, cx + BWD * 0.75, TOPY + BHT + 40], fill=(0, 0, 0, 255))
        f.alpha_composite(_fade(sh_layer.filter(ImageFilter.GaussianBlur(18)), 0.45))
        # clubs behind the bag rim
        per_bag = [[] for _ in centers]
        for i, p in vis:
            per_bag[i % len(centers)].append((i, p))
        for b, cx in enumerate(centers):
            items = per_bag[b]
            m = max(1, len(items))
            spread = min(0.62, 0.16 + 0.028 * m)
            for j, (i, p) in enumerate(items):
                if p == 0:
                    continue
                c = clubs[i]
                ang = (-spread + 2 * spread * (j + 0.5) / m) + 0.04 * c["jit"]
                L = int(380 * c["len_j"] * (1.0 if c["kind"] == "wood" else 0.86 if c["kind"] == "iron" else 0.8))
                lay = _club_layer(c["kind"], L, c["cover"])
                rise = (1 - ease_out_(p)) * 260 if p > 0 else 0
                fly = -p if p < 0 else 0
                lay = lay.rotate(-math.degrees(ang) + fly * 70 * (1 if c["jit"] > 0 else -1), resample=Image.BICUBIC, expand=True)
                gx = cx + math.sin(ang) * (L + 45) * 0.5 + fly * 500 * (1 if c["jit"] > 0 else -1)
                gy = TOPY + 30 - math.cos(ang) * (L + 45) * 0.5 + rise - fly * 700
                if fly:
                    lay = _fade(lay, max(0.0, 1 - fly))
                _paste(f, lay, int(gx - lay.width / 2), int(gy - lay.height / 2))
            body = _bag_body(BWD, BHT)
            _paste(f, body, int(cx - body.width / 2), TOPY - 20)
            # rim + shoulder strap
            dd = ImageDraw.Draw(f)
            dd.ellipse([cx - BWD / 2, TOPY - 16, cx + BWD / 2, TOPY + 36], outline=(16, 40, 24, 255), width=10)
            dd.arc([cx + BWD * 0.25, TOPY + 60, cx + BWD * 0.85, TOPY + BHT * 0.75], 270, 90, fill=(12, 30, 18, 255), width=14)
        # counter + label
        if cur >= 0:
            shown = sum(1 for _, p in vis if p > 0.5 or (p < 0 and p > -0.5))
            s = stages[cur]
            txt = f"{shown} CLUBS" if not s.get("label") else f"{shown} CLUBS · {s['label']}"
            _tag(f, txt, W / 2, 1855, size=50, fg=(12, 30, 18), bg=(222, 255, 90))
        return f
    return bg


def ease_out_(p):
    return 1 - (1 - p) ** 3


# ---------------------------------------------------------------- putt: true-scale close-up of a (short) putt
# World coords are inches, origin = centre of the 4.25-inch cup, x right, y away from the viewer. Everything (cup, 1.68-inch
# ball, putter head, distance) is drawn at the same scale, so "one inch" really looks like one inch.
PUTT_SQ = 0.55                # vertical squash of the ground plane


@lru_cache(None)
def _putt_base(seed=6, tod="day"):
    c = {"day": ((58, 136, 68), (104, 204, 106)), "sunset": ((66, 116, 56), (128, 190, 92)), "morning": ((62, 136, 80), (116, 208, 122))}[tod]
    a = vgrad(H, W, [(0, tuple(v * 0.55 for v in c[0])), (0.35, c[0]), (1, c[1])])
    yy, xx = np.mgrid[0:H, 0:W]
    a *= (1 + 0.05 * (np.floor((xx * 0.9 + yy * 0.6) / 210) % 2))[..., None]
    a *= (0.88 + 0.24 * fbm(H, W, seed, octaves=7, base=12))[..., None]
    a += np.random.default_rng(seed).normal(0, 6, (H, W, 1))
    return _np2img(np.dstack([a, np.full((H, W), 255.0)]))


def _path_at(pts, u):
    segs = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]
    dist = sum(segs) * u
    for (a, b), L in zip(zip(pts[:-1], pts[1:]), segs):
        if dist <= L:
            k = dist / L if L else 1
            return a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
        dist -= L
    return tuple(pts[-1])


def _putter(img, G, ppi, x, y, z, ang, alpha):
    """putter head (box) whose face is at (x, y), swinging along heading `ang`; shaft fades out above the head"""
    if alpha <= 0.02:
        return
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    dx, dy = math.cos(ang), math.sin(ang); nx, ny = -dy, dx
    def C(a, n, h):                                        # a = along swing, n = along the blade, h = height
        return G(x + dx * a + nx * n, y + dy * a + ny * n, z + h)
    sh = soft_blob((4.6 * ppi, 1.6 * ppi), (0, 0, 0), 95, max(3, int(0.15 * ppi)))
    gx_, gy_ = G(x - dx * 0.5, y - dy * 0.5, 0)
    _paste(img, _fade(sh, alpha * max(0.3, 1 - z / 5)), int(gx_ - sh.width / 2), int(gy_ - sh.height / 2))
    hgt, wd, hl = 1.0, 1.1, 2.3
    faces = [([(0, -hl), (0, hl)], (150, 156, 166)), ([(-wd, -hl), (-wd, hl)], (120, 126, 136)), ([(-wd, -hl), (0, -hl)], (96, 102, 112)), ([(-wd, hl), (0, hl)], (96, 102, 112))]
    faces.sort(key=lambda q: -sum(y + dy * a + ny * n for a, n in q[0]))
    for (p, q), colr in faces:
        d.polygon([C(*p, 0), C(*q, 0), C(*q, hgt), C(*p, hgt)], fill=colr + (255,))
    d.polygon([C(0, -hl, hgt), C(0, hl, hgt), C(-wd, hl, hgt), C(-wd, -hl, hgt)], fill=(206, 212, 220, 255))
    d.line([C(-0.15, 0, hgt), C(-wd + 0.15, 0, hgt)], fill=(255, 80, 70, 255), width=max(3, int(0.12 * ppi)))
    top = min(14.0, 470 / (ppi * 0.83)); n0 = 1.3 if ny < 0 else -1.3
    for k in range(24):
        h0, h1 = hgt + (top - hgt) * k / 24, hgt + (top - hgt) * (k + 1) / 24
        a_ = int(255 * min(1, 1.6 * (1 - k / 24)))
        d.line([C(-wd / 2, n0 * (1 + h0 * 0.12), h0), C(-wd / 2, n0 * (1 + h1 * 0.12), h1)], fill=(214, 220, 228, a_), width=max(5, int(0.42 * ppi)))
    img.alpha_composite(_fade(lay, alpha))


def make_putt(spec, dur, cues=None):
    cues = cues or [0.0]
    base = _putt_base(spec.get("seed", 6), spec.get("tod", "day"))
    ppi = float(spec.get("ppi", 45)); ox, oy = spec.get("cup", [400, 1250])
    def G(x, y, z=0.0):
        return ox + x * ppi, oy - y * ppi * PUTT_SQ - z * ppi * 0.83
    at = lambda m: cues[min(m.get("cue", 0), len(cues) - 1)] + m.get("delay", 0)
    shots = spec.get("shots", []); R = 0.84 * ppi

    def bg(t):
        f = base.copy(); d = ImageDraw.Draw(f)
        rx, ry = 2.125 * ppi, 2.125 * ppi * PUTT_SQ
        e = max(3, ppi * 0.1)
        d.ellipse([ox - rx - e, oy - ry - e, ox + rx + e, oy + ry + e], fill=(38, 74, 40, 255))
        d.ellipse([ox - rx, oy - ry, ox + rx, oy + ry], fill=(236, 236, 230, 255))
        d.ellipse([ox - rx * 0.96, oy - ry * 0.68, ox + rx * 0.96, oy + ry * 0.99], fill=(17, 20, 17, 255))
        pos, cur, u = (shots[0]["pts"][0] if shots else None), None, 0.0
        for s in shots:
            if t < at(s):
                break
            cur = s; u = min(1.0, (t - at(s)) / s.get("dur", 1.2)); pos = None if s.get("whiff") else s["pts"][0]
        rest = None
        for s in shots:                                         # last resting place before `cur`
            if s is cur:
                break
            if not s.get("whiff"):
                rest = s["pts"][-1]
        gone, rr = False, 1.0
        if cur is not None and cur.get("whiff"):
            pos = rest
        elif cur is not None:
            ue = 1 - (1 - u) ** cur.get("ease", 2.0)
            pos = _path_at(cur["pts"], ue)
            tr = [_path_at(cur["pts"], ue * k / 60) for k in range(61)]
            lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(lay).line([G(*p) for p in tr], fill=(255, 255, 255, 130), width=max(5, int(ppi * 0.16)), joint="curve")
            f.alpha_composite(lay)
            if cur.get("holed") and u >= 1:
                k = (t - at(cur) - cur.get("dur", 1.2)) / 0.22
                gone = k >= 1; rr = 1 - 0.45 * max(0, min(1, k))
        if spec.get("measure"):
            m = spec["measure"]
            if at(m) <= t < at(m) + m.get("hold", 99):
                a_, b_ = G(*m["from"]), G(*m["to"]); b_ = (b_[0], a_[1]); off = m.get("dy", 1.6 * R)
                d.line([(a_[0], a_[1] + off), (b_[0], b_[1] + off)], fill=(222, 255, 90, 255), width=7)
                for q in (a_, b_):
                    d.line([(q[0], q[1] + off - 22), (q[0], q[1] + off + 22)], fill=(222, 255, 90, 255), width=7)
                _tag(f, m["text"], (a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2 + off + 30 + 0.75 * m.get("size", 50), size=m.get("size", 50), fg=(12, 30, 18), bg=(222, 255, 90))
        bx = by = None
        if pos is not None and not gone:
            bx, by = G(*pos)
            sh = soft_blob((R * 2.1, R * 0.8), (0, 0, 0), 120, max(2, int(R * 0.12)))
            over_cup = math.hypot(*pos) < 1.9
            if not over_cup:
                _paste(f, sh, int(bx + R * 0.3 - sh.width / 2), int(by - sh.height / 2))
            drop = (1 - rr) * R * 1.6
            paste_ball(f, bx, by - R * 0.8 + drop, max(4, R * rr), int((pos[0] + pos[1]) * 2.2))
        # putter: for every shot with "club": true (contact at the shot's start) and for whiffs
        for s in shots:
            if not (s.get("club") or s.get("whiff")):
                continue
            t0 = at(s); i = shots.index(s)
            if s.get("whiff"):
                p0 = [q for q in shots[:i] if not q.get("whiff")][-1]["pts"][-1]; ang = math.radians(s["heading"]); sd = s.get("dur", 0.7)
                v = (t - t0) / sd
                if -1.2 < v < 2.2:
                    k = max(0.0, min(1.0, v)); along = -4.6 + 9.2 * k
                    hop = 3.0 * max(0.0, 1 - ((along + 0.1) / 2.6) ** 2)
                    _putter(f, G, ppi, p0[0] + math.cos(ang) * along, p0[1] + math.sin(ang) * along, hop, ang, min(1, (v + 1.2) * 4, max(0, (2.2 - v) * 2)))
            else:
                a_, b_ = s["pts"][0], s["pts"][1]; ang = math.atan2(b_[1] - a_[1], b_[0] - a_[0]); v = t - t0
                bk = s.get("back", 3.0)
                if -0.9 < v < 0.8:
                    if v < -0.25: along = -bk * min(1.0, (v + 0.9) / 0.6)
                    elif v < 0: along = -bk * (1 - ((v + 0.25) / 0.25) ** 1.5)
                    else: along = bk * 0.6 * (1 - (1 - min(1, v / 0.3)) ** 2)
                    _putter(f, G, ppi, a_[0] + math.cos(ang) * (along - 0.9), a_[1] + math.sin(ang) * (along - 0.9), 0.15 + abs(along) * 0.08, ang, min(1, (v + 0.9) * 5, max(0, (0.8 - v) * 3)))
        for m in spec.get("labels", []):
            if at(m) <= t < at(m) + m.get("hold", 99):
                lx, ly = G(*m["at"])
                _tag(f, m["text"], lx + m.get("dx", 0), ly + m.get("dy", 0), size=m.get("size", 42), alpha=min(1.0, (t - at(m)) / 0.2),
                     **({"fg": (255, 255, 255), "bg": (190, 34, 34)} if m.get("red") else {}))
        if spec.get("tally"):
            n = None
            for s in shots:
                if t >= at(s) + (s.get("dur", 0.7) * 0.5 if s.get("whiff") else 0):
                    n = s.get("stroke", n)
            if n:
                _tag(f, f"STROKE {n}", W / 2, 1745, size=48, bg=(150, 30, 30))
        r = spec.get("result")
        if r:
            t1 = at(r)
            if t >= t1:
                _tag(f, r["text"], W / 2, RESULT_Y, size=54, fg=(12, 30, 18), bg=(222, 255, 90), alpha=min(1.0, (t - t1) / 0.3))
        if spec.get("label"):
            _tag(f, spec["label"], W / 2, 1850, size=38, bg=(10, 28, 16))
        return f
    return bg


# ---------------------------------------------------------------- cliff: side view of a tee on top of a mountain (true 1:1 scale)
_AFRICA = [(0.30, 0.02), (0.48, 0.00), (0.56, 0.07), (0.70, 0.08), (0.80, 0.11), (0.86, 0.27), (0.93, 0.37), (1.06, 0.36), (0.98, 0.50),
           (0.86, 0.62), (0.87, 0.74), (0.77, 0.82), (0.74, 0.91), (0.62, 1.00), (0.54, 0.99), (0.50, 0.85), (0.46, 0.72), (0.49, 0.60),
           (0.42, 0.49), (0.40, 0.42), (0.22, 0.43), (0.10, 0.38), (0.02, 0.28), (0.05, 0.17), (0.17, 0.07)]


def _heli(img, x, y, s, t):
    d = ImageDraw.Draw(img)
    d.polygon([(x + 0.4 * s, y - 0.22 * s), (x + 1.9 * s, y - 0.3 * s), (x + 1.9 * s, y - 0.16 * s), (x + 0.4 * s, y + 0.12 * s)], fill=(196, 58, 44, 255))
    d.polygon([(x + 1.75 * s, y - 0.2 * s), (x + 2.05 * s, y - 0.75 * s), (x + 2.12 * s, y - 0.7 * s), (x + 1.95 * s, y - 0.15 * s)], fill=(150, 40, 32, 255))
    d.ellipse([x - 0.85 * s, y - 0.45 * s, x + 0.75 * s, y + 0.42 * s], fill=(220, 72, 54, 255))
    d.pieslice([x - 0.82 * s, y - 0.42 * s, x + 0.3 * s, y + 0.36 * s], 150, 275, fill=(168, 214, 240, 255))
    d.line([(x, y - 0.4 * s), (x, y - 0.68 * s)], fill=(60, 60, 66, 255), width=6)
    w = s * (1.5 + 0.35 * math.sin(t * 47)); d.line([(x - w, y - 0.68 * s), (x + w, y - 0.68 * s)], fill=(40, 42, 50, 255), width=5)
    d.line([(x - 0.75 * s, y + 0.62 * s), (x + 0.65 * s, y + 0.62 * s)], fill=(60, 60, 66, 255), width=6)
    for q in (-0.35, 0.3):
        d.line([(x + q * s, y + 0.38 * s), (x + q * s, y + 0.62 * s)], fill=(60, 60, 66, 255), width=5)


@lru_cache(None)
def _cliff_base():
    img = np.zeros((H, W, 3))
    img[:] = vgrad(H, W, [(0, (44, 98, 176)), (0.45, (136, 184, 224)), (0.72, (244, 220, 178)), (1, (244, 220, 178))])
    g0 = 1470
    img[g0:] = vgrad(H - g0, W, [(0, (150, 146, 84)), (0.25, (126, 138, 66)), (1, (92, 116, 50))]) * (0.86 + 0.28 * fbm(H - g0, W, 9, octaves=6, base=9))[..., None]
    out = _np2img(np.dstack([img, np.full((H, W), 255.0)])); d = ImageDraw.Draw(out)
    d.polygon([(0, g0)] + [(x, g0 - 46 - 30 * math.sin(x / 170) - 12 * math.sin(x / 43)) for x in range(0, W + 1, 12)] + [(W, g0)], fill=(128, 140, 136, 255))
    rg = random.Random(4)
    for _ in range(70):                                     # bushveld
        y = g0 + 8 + 330 * rg.random() ** 1.6; x = rg.uniform(340, W); r = 5 + 24 * (y - g0) / 400
        if ((x - 800) / 270) ** 2 + ((y - 1650) / 105) ** 2 < 1: continue
        d.line([(x, y), (x, y - r * 1.1)], fill=(84, 66, 44, 255), width=max(2, int(r * 0.2)))
        d.ellipse([x - r * 1.5, y - r * 1.9, x + r * 1.5, y - r * 0.9], fill=(66, 92, 44, 255))
    # sandstone mountain
    edge = [(0, 905), (285, 905), (300, 930), (292, 1010), (318, 1080), (306, 1180), (340, 1260), (345, 1360), (410, 1450), (470, 1560), (560, 1690), (0, 1920)]
    mask = Image.new("L", (W, H), 0); ImageDraw.Draw(mask).polygon(edge, fill=255)
    n = fbm(H, W, 21, octaves=6, base=5); yy, xx = np.mgrid[0:H, 0:W]
    rock = np.array([196, 124, 82.0])[None, None] * (0.62 + 0.5 * n)[..., None] * (1 + 0.10 * np.sin(yy / 21 + 5 * n))[..., None] * (1 + 0.07 * np.sin(xx / 13 + 9 * n))[..., None]
    out.paste(_np2img(np.dstack([rock, np.full((H, W), 255.0)])), (0, 0), mask)
    d = ImageDraw.Draw(out)
    d.polygon([(0, 892), (290, 892), (298, 914), (0, 922)], fill=(86, 150, 70, 255))
    # green shaped like Africa, ringed with sand
    for grow, col in ((1.22, (232, 208, 156)), (1.0, (104, 204, 100))):
        pts = [(800 + (px - 0.53) * 360 * grow, 1650 + (py - 0.5) * 200 * grow) for px, py in _AFRICA]
        d.polygon(pts, fill=col + (255,))
        if grow > 1: d.line(pts + pts[:1], fill=col + (255,), width=26, joint="curve")
    return out


def make_cliff(spec, dur, cues=None):
    """{"kind": "cliff", "heli": {...}, "shot": {"cue", "delay", "dur"}, "drop_ft": 1300, "labels": [{"px": [x, y], ...}]}"""
    cues = cues or [0.0]; base = _cliff_base()
    at = lambda m: cues[min(m.get("cue", 0), len(cues) - 1)] + m.get("delay", 0)
    s = spec.get("shot"); tee, end = (262, 888), (812, 1655)
    def path(u):
        v = 340
        return tee[0] + (end[0] - tee[0]) * (1 - (1 - u) ** 1.5), tee[1] - v * u + (end[1] - tee[1] + v) * u * u
    def bg(t):
        f = base.copy(); d = ImageDraw.Draw(f)
        d.line([(816, 1652), (816, 1570)], fill=(250, 250, 250, 255), width=4)
        d.polygon([(816, 1570), (856, 1583 + 3 * math.sin(t * 6)), (816, 1597)], fill=(255, 60, 60, 255))
        hl = spec.get("heli")
        if hl:
            k = min(1, max(0, (t - at(hl)) / hl.get("dur", 2.2))); k = 1 - (1 - k) ** 2
            _heli(f, 1200 - 1080 * k, 1010 - 158 * math.sin(k * math.pi / 2) + 4 * math.sin(t * 5) * (1 - k), 54, t)
        if s:
            t0, sd = at(s), s.get("dur", 4.0); u = min(1, max(0, (t - t0) / sd))
            if u > 0:
                pts = [path(u * k / 50) for k in range(51)]
                gl = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ImageDraw.Draw(gl).line(pts, fill=(255, 214, 60, 160), width=18, joint="curve")
                f.alpha_composite(gl.filter(ImageFilter.GaussianBlur(6))); d = ImageDraw.Draw(f)
                d.line(pts, fill=(255, 230, 120, 255), width=6, joint="curve")
            x, y = path(u)
            paste_ball(f, x, y - 8, 15, int(t * 30) if 0 < u < 1 else 0)
            if u > 0 and spec.get("drop_ft"):
                v = int(round(max(0, (y - tee[1]) / (end[1] - tee[1])) * spec["drop_ft"], -1))
                _tag(f, f"{'~' if u >= 1 else ''}{v:,} ft down", min(x + 40, 860), y - 70, size=46, fg=(12, 30, 18), bg=(222, 255, 90))
        for m in spec.get("labels", []):
            if at(m) <= t < at(m) + m.get("hold", 99):
                _tag(f, m["text"], *m["px"], size=m.get("size", 38), alpha=min(1.0, (t - at(m)) / 0.25))
        r = spec.get("result")
        if r and t >= at(r):
            _tag(f, r["text"], W / 2, r.get("y", 1765), size=52, fg=(12, 30, 18), bg=(222, 255, 90), alpha=min(1.0, (t - at(r)) / 0.3))
        if spec.get("label"):
            _tag(f, spec["label"], W / 2, 1850, size=38, bg=(10, 28, 16))
        return f
    return bg


# ---------------------------------------------------------------- cut: switch between backdrops inside one scene
def make_cut(spec, dur, idx, cues=None):
    """{"kind": "cut", "parts": [{"bg": {...}}, {"cue": 2, "delay": -0.1, "bg": {...}}]} - quick crossfade at each cue"""
    cues = cues or [0.0]
    parts = [(-9.0 if i == 0 else cues[min(p.get("cue", 0), len(cues) - 1)] + p.get("delay", 0), make_bg(p["bg"], dur, idx, cues))
             for i, p in enumerate(spec["parts"])]
    def bg(t):
        i = max(k for k, (t0, _) in enumerate(parts) if t >= t0)
        f = parts[i][1](t); u = (t - parts[i][0]) / 0.25
        return Image.blend(parts[i - 1][1](t), f, u) if i and u < 1 else f
    return bg


# ---------------------------------------------------------------- map: golf played across a whole country
# Raised-relief map of a real country (outlines from Natural Earth, public domain, in outlines.json) with a ball hopping
# along the real route. Coordinates are [lon, lat].
@lru_cache(None)
def _outlines():
    import json as _j
    return _j.load(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "outlines.json")))


def _map_proj(spec):
    v = spec["view"]; lon0, lat0 = v["center"]; k = v["ppd"]; cx, cy = v.get("screen", [540, 1230])
    ky = k / math.cos(math.radians(lat0)) * v.get("tilt", 0.9)
    return lambda lon, lat: (cx + (lon - lon0) * k, cy - (lat - lat0) * ky)


@lru_cache(None)
def _map_base(key):
    import json as _j
    spec = _j.loads(key); G = _map_proj(spec)
    around = spec.get("around", [30, 96, 150])
    img = vgrad(H, W, [(0, tuple(v * 0.55 for v in around)), (0.5, tuple(around)), (1, tuple(v * 0.62 for v in around))])
    n = fbm(H, W, 4, octaves=6, base=7)
    img = img * (0.92 + 0.16 * n)[..., None]
    out = _np2img(np.dstack([img, np.full((H, W), 255.0)])); d = ImageDraw.Draw(out)
    polys = [[G(*p) for p in r] for r in _outlines()[spec["country"]]]
    th = spec.get("thickness", 34)
    mask = Image.new("L", (W, H), 0); md = ImageDraw.Draw(mask)
    for p in polys: md.polygon(p, fill=255)
    m0 = np.asarray(mask, float) / 255
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0)); sd = ImageDraw.Draw(sh)
    for p in polys: sd.polygon([(x + 16, y + th + 22) for x, y in p], fill=(0, 0, 0, 130))
    out.alpha_composite(sh.filter(ImageFilter.GaussianBlur(16))); d = ImageDraw.Draw(out)
    for k in range(th, 0, -2):                             # extruded edge
        c = (124, 86, 54) if (k // 8) % 2 else (142, 100, 64)
        for p in polys: d.polygon([(x, y + k) for x, y in p], fill=c + (255,))
    grass, sand, hill = np.array([98, 164, 82.0]), np.array([206, 178, 118.0]), np.array([124, 150, 92.0])
    yy, xx = np.mgrid[0:H, 0:W]
    dry = np.clip((fbm(H, W, 15, octaves=4, base=4) - spec.get("green", 0.55)) * 5 + 0.5, 0, 1)[..., None]
    if spec.get("dry_south"):                              # screen y where the desert starts
        dry = np.clip(dry * 0.5 + (yy - spec["dry_south"]) / 160.0, 0, 1)[..., None] if dry.ndim == 2 else np.clip(dry * 0.5 + ((yy - spec["dry_south"]) / 160.0)[..., None], 0, 1)
    rel = fbm(H, W, 31, octaves=7, base=9)
    gx = np.gradient(rel, axis=1) + np.gradient(rel, axis=0)
    land = (grass * (1 - dry) + sand * dry) * (0.9 + 0.2 * n)[..., None] * np.clip(1 - gx * 16, 0.72, 1.3)[..., None]
    out.paste(_np2img(np.dstack([land, np.full((H, W), 255.0)])), (0, 0), mask); d = ImageDraw.Draw(out)
    for p in polys: d.line(p + p[:1], fill=(236, 246, 214, 255), width=4, joint="curve")
    for lon, lat, q in sorted(spec.get("peaks", []), key=lambda m: -m[1]):          # little mountains
        x, y = G(lon, lat)
        d.polygon([(x - q, y), (x, y - 1.25 * q), (x + q, y)], fill=(118, 108, 100, 255))
        d.polygon([(x, y - 1.25 * q), (x + q, y), (x + 0.15 * q, y)], fill=(88, 80, 78, 255))
        d.polygon([(x, y - 1.25 * q), (x - 0.36 * q, y - 0.8 * q), (x - 0.1 * q, y - 0.88 * q), (x + 0.1 * q, y - 0.72 * q), (x + 0.36 * q, y - 0.8 * q)], fill=(250, 250, 252, 255))
    return out


def _critter(img, x, y, s, kind, face=1, t=0.0, moving=True):
    """dog, sheep, crow or jeep; s = body length in px, feet / wheels on (x, y)"""
    lay = Image.new("RGBA", (int(s * 3), int(s * 2.4)), (0, 0, 0, 0)); d = ImageDraw.Draw(lay); c, g = s * 1.5, s * 1.9
    R = lambda a, b, a2, b2: [c + a * s, g + b * s, c + a2 * s, g + b2 * s]
    Q = lambda *p: [(c + a * s, g + b * s) for a, b in p]
    d.ellipse(R(-0.6, -0.06, 0.65, 0.08), fill=(0, 0, 0, 90))
    sw = 0.12 * math.sin(t * 16) if moving else 0.0; w = max(2, int(0.1 * s))
    if kind == "jeep":
        d.polygon(Q((-0.62, -0.5), (0.24, -0.5), (0.3, -0.42), (0.66, -0.38), (0.68, -0.14), (-0.62, -0.14)), fill=(92, 112, 74, 255))
        d.polygon(Q((-0.58, -0.86), (0.1, -0.86), (0.26, -0.5), (-0.58, -0.5)), fill=(110, 130, 90, 255))
        d.polygon(Q((-0.16, -0.8), (0.06, -0.8), (0.18, -0.52), (-0.16, -0.52)), fill=(186, 220, 236, 255)); d.rectangle(R(-0.5, -0.8, -0.22, -0.54), fill=(186, 220, 236, 255))
        for wx in (-0.36, 0.42):
            d.ellipse(R(wx - 0.17, -0.3, wx + 0.17, 0.04), fill=(26, 26, 28, 255)); d.ellipse(R(wx - 0.07, -0.2, wx + 0.07, -0.06), fill=(180, 184, 190, 255))
    elif kind == "crow":
        k, a = (24, 24, 30, 255), math.sin(t * 15)
        d.polygon(Q((-0.35, -0.72), (-0.85, -0.62), (-0.8, -0.8)), fill=k); d.ellipse(R(-0.45, -0.95, 0.35, -0.6), fill=k); d.ellipse(R(0.2, -1.08, 0.5, -0.78), fill=k)
        d.polygon(Q((0.46, -1.0), (0.78, -0.88), (0.46, -0.84)), fill=(70, 70, 76, 255)); d.ellipse(R(0.33, -1.0, 0.39, -0.94), fill=(250, 250, 250, 255))
        d.polygon(Q((0.15, -0.82), (-0.3, -0.8), (-0.55, -0.85 - 0.75 * a)), fill=(48, 48, 58, 255))
    else:
        body = (244, 242, 234, 255) if kind == "sheep" else (176, 122, 70, 255); leg = (60, 54, 50, 255) if kind == "sheep" else (150, 100, 56, 255)
        for lx, q in ((-0.34, sw), (-0.24, -sw), (0.24, -sw), (0.34, sw)):
            d.line(Q((lx, -0.35), (lx + q, 0)), fill=leg, width=w)
        if kind == "sheep":
            for ex, ey, r in ((-0.32, -0.55, 0.24), (0, -0.66, 0.28), (0.28, -0.56, 0.24), (0, -0.46, 0.27), (-0.18, -0.42, 0.2), (0.18, -0.42, 0.2)):
                d.ellipse(R(ex - r, ey - r, ex + r, ey + r), fill=body)
            d.ellipse(R(0.42, -0.86, 0.78, -0.52), fill=(60, 54, 50, 255)); d.ellipse(R(0.62, -0.75, 0.68, -0.69), fill=(255, 255, 255, 255))
        else:
            d.line(Q((-0.42, -0.58), (-0.72, -0.86 + sw)), fill=body, width=w); d.rounded_rectangle(R(-0.46, -0.66, 0.42, -0.32), radius=int(0.15 * s), fill=body)
            d.line(Q((0.34, -0.55), (0.52, -0.82)), fill=body, width=int(0.2 * s)); d.ellipse(R(0.36, -1.02, 0.72, -0.7), fill=body); d.rounded_rectangle(R(0.6, -0.9, 0.9, -0.74), radius=int(0.06 * s), fill=body)
            d.ellipse(R(0.84, -0.9, 0.92, -0.82), fill=(20, 20, 20, 255)); d.polygon(Q((0.4, -0.98), (0.34, -0.7), (0.5, -0.86)), fill=(110, 72, 40, 255)); d.ellipse(R(0.58, -0.94, 0.64, -0.88), fill=(20, 20, 20, 255))
    if face < 0: lay = lay.transpose(Image.FLIP_LEFT_RIGHT); c = lay.width - c
    _paste(img, lay, int(x - c), int(y - g))


def make_map(spec, dur, cues=None):
    """{"kind": "map", "country", "view": {"center", "ppd", "screen"}, "route": [[lon, lat]...], "trek": {"cue", "delay", "dur", "hops",
    "hop_px"}, "pins": 18 (flags spread along the route), "places": [{"at", "text", "dx", "dy", "cue"}], "stats": [{"text": "{:,} strokes",
    "to", "with_trek" | "cue"/"delay"/"dur", "y"}], "follow": {"kind": "dog"|"jeep", "from": 0..1}, "critters": [{"kind", "at", "size", "cue", "carry"}]}"""
    import json as _j
    cues = cues or [0.0]; G = _map_proj(spec)
    base = _map_base(_j.dumps({k: spec.get(k) for k in ("country", "view", "around", "thickness", "green", "dry_south", "peaks") if spec.get(k) is not None}, sort_keys=True))
    at = lambda m: cues[min(m.get("cue", 0), len(cues) - 1)] + m.get("delay", 0)
    pts = [G(*p) for p in spec["route"]]
    seg = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]; tot = sum(seg)
    def along(u):
        dist = tot * min(1.0, max(0.0, u))
        for (a, b), L in zip(zip(pts[:-1], pts[1:]), seg):
            if dist <= L: return a[0] + (b[0] - a[0]) * dist / L, a[1] + (b[1] - a[1]) * dist / L
            dist -= L
        return pts[-1]
    tr = spec["trek"]; t0, sd, hops, hp = at(tr), tr.get("dur", 4.0), tr.get("hops", 18), tr.get("hop_px", 60)
    def ball(u):
        x, y = along(u); return x, y - hp * math.sin(math.pi * ((u * hops) % 1.0)) if 0 < u < 1 else y
    def bg(t):
        f = base.copy(); d = ImageDraw.Draw(f)
        u = min(1.0, max(0.0, (t - t0) / sd))
        for i in range(0, int(tot / 13)):                  # dotted route
            x, y = along(i * 13 / tot); d.ellipse([x - 3, y - 2, x + 3, y + 3], fill=(255, 255, 255, 150))
        n = spec.get("pins", 1)
        for i in range(n):
            v = (i + 1) / n; x, y = along(v); q = 58 if i == n - 1 else 34; hit = u >= v - 1e-6
            d.line([(x, y), (x, y - q)], fill=(250, 250, 250, 255), width=4)
            d.polygon([(x, y - q), (x + 0.62 * q, y - 0.8 * q + 2 * math.sin(t * 6 + i)), (x, y - 0.6 * q)], fill=(222, 255, 90, 255) if hit else (255, 70, 70, 255))
        if u > 0:                                          # tracer: every hop is an arc
            m = max(2, int(hops * 14 * u)); tp = [ball(u * k / m) for k in range(m + 1)]
            gl = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ImageDraw.Draw(gl).line(tp, fill=(255, 214, 60, 150), width=14, joint="curve")
            f.alpha_composite(gl.filter(ImageFilter.GaussianBlur(5))); d = ImageDraw.Draw(f); d.line(tp, fill=(255, 230, 120, 255), width=5, joint="curve")
        for c in spec.get("critters", []):
            tc = at(c); k = (t - tc) / c.get("dur", 1.0)
            if k < 0 and c.get("carry"): continue
            x, y = G(*c["at"])
            if c.get("carry"):                             # crow swoops onto the ball and flies off with it
                ex, ey = along(1.0) if u >= 1 else along(u)
                x, y = (1200 - (1200 - ex) * min(1, k), 1000 + (ey + 30 - 1000) * min(1, k)) if k < 1 else (ex - 900 * (k - 1), ey + 30 - 420 * (k - 1))
                _critter(f, x, y, c.get("size", 90), c["kind"], -1, t)
            else:
                _critter(f, x, y - (abs(math.sin(min(1, k) * math.pi)) * 46 if 0 < k < 1 else 0), c.get("size", 60), c["kind"], c.get("face", 1), t, False)
        fo = spec.get("follow")
        if fo and u >= fo.get("from", 0) and (u > 0 or fo.get("from", 0) == 0):
            v = max(0.0, u - fo.get("gap", 0.07)); x, y = along(v); x2, _ = along(min(1, v + 0.01))
            _critter(f, x, y + fo.get("dy", 34), fo.get("size", 70), fo["kind"], 1 if x2 >= x else -1, t, 0 < u < 1)
        stolen = [at(c) + c.get("dur", 1.0) for c in spec.get("critters", []) if c.get("carry")]
        x, y = ball(u)
        if stolen and t >= stolen[0]:
            k = t - stolen[0]; ex, ey = along(1.0); x, y = ex - 900 * k / spec["critters"][0].get("dur", 1.0) - 70, ey - 420 * k / spec["critters"][0].get("dur", 1.0) - 52
        if x > -40:
            gx_, gy_ = along(u)
            if not (stolen and t >= stolen[0]): d = ImageDraw.Draw(f); d.ellipse([gx_ - 14, gy_ - 4, gx_ + 14, gy_ + 5], fill=(0, 0, 0, 90))
            paste_ball(f, x, y - 8, spec.get("ball", 17), int(t * 30) if 0 < u < 1 else 0)
        for m in spec.get("places", []):
            if at(m) <= t < at(m) + m.get("hold", 99):
                x, y = G(*m["at"]); _tag(f, m["text"], x + m.get("dx", 0), y + m.get("dy", 60), size=m.get("size", 36), alpha=min(1.0, (t - at(m)) / 0.25))
        for i, m in enumerate(spec.get("stats", [])):
            a0, ad = (t0, sd) if m.get("with_trek") else (at(m), m.get("dur", 1.2))
            if t < (at(m) if "cue" in m else a0): continue
            k = min(1.0, max(0.0, (t - a0) / ad)); v = int(round(m.get("from", 0) + (m["to"] - m.get("from", 0)) * k)) if "to" in m else 0
            hot = m.get("hot", False)
            _tag(f, m["text"].format(v), W / 2 + m.get("dx", 0), m.get("y", 1600 + 90 * i), size=m.get("size", 54), fg=(12, 30, 18) if hot else (255, 255, 255), bg=(222, 255, 90) if hot else (10, 28, 16),
                 alpha=min(1.0, (t - (at(m) if "cue" in m else a0)) / 0.25 + 0.01))
        if spec.get("label"): _tag(f, spec["label"], W / 2, 1850, size=38)
        return f
    return bg


# ---------------------------------------------------------------- ice: golf on a frozen fjord / polar sea ice (2026-12-24)
# {"kind": "ice", "seed": 3, "polar": false, "ball": "rest" | "flight" | "none" | "skua" (waits on the ice, the skua carries it off), "ball_color": [235, 60, 40],
#  "snow": true, "skua": {"cue": 1, "delay": 0.5, "dur": 4.0}, "bergs": 5}
# polar=false: Greenland fjord (icebergs, glacier mountains); polar=true: flat Antarctic sea ice, volcano on the horizon.
@lru_cache(None)
def ice_base(seed=3, polar=False, bergs=5):
    rng = random.Random(seed)
    hz = int(BH * 0.42)
    sky = vgrad(hz + 220, BW, [(0, (34, 62, 120)), (0.55, (128, 170, 214)), (0.9, (226, 214, 222)), (1, (248, 226, 212))])
    img = Image.new("RGBA", (BW, BH), (0, 0, 0, 255))
    img.paste(_np2img(sky), (0, 0))
    sx, sy = int(BW * 0.24), int(hz - 90)
    g_ = soft_blob((560, 560), (255, 214, 180), 90, 120); _paste(img, g_, sx - 280, sy - 280)
    g_ = soft_blob((90, 90), (255, 240, 220), 255, 3); _paste(img, g_, sx - 45, sy - 45)
    for _ in range(5):
        w = rng.randint(300, 560); h = int(w * rng.uniform(0.12, 0.2))
        _paste(img, soft_blob((w, h), (250, 236, 240), 80, 26), rng.randint(-100, BW - 150), rng.randint(90, hz - 380))
    d = ImageDraw.Draw(img)
    if not polar:                                          # snowy fjord mountains with glacier tongues
        for row, (amp, base_y, col) in enumerate([(330, hz - 30, (150, 172, 204)), (200, hz + 10, (214, 226, 242))]):
            nz = fbm(1, BW, seed + 20 + row, octaves=4, base=5)[0]
            pts = [(x, base_y - amp * nz[x] - 40 * math.sin(x / 140 + row)) for x in range(0, BW, 4)] + [(BW, hz + 60), (0, hz + 60)]
            d.polygon(pts, fill=col + (255,))
    else:                                                  # distant volcano and flat ice shelf
        d.polygon([(BW * 0.52, hz - 230), (BW * 0.58, hz - 250), (BW * 0.95, hz + 10), (BW * 0.15, hz + 10)], fill=(196, 208, 226, 255))
        d.polygon([(BW * 0.52, hz - 230), (BW * 0.58, hz - 250), (BW * 0.66, hz - 150), (BW * 0.50, hz - 160)], fill=(244, 248, 252, 255))
        d.rectangle([0, hz - 20, BW, hz + 20], fill=(222, 232, 244, 255))
    # sea ice under a thin layer of powder
    gh = BH - hz
    k = np.linspace(0, 1, gh)[:, None]
    nz = fbm(gh, BW, seed + 8, octaves=6, base=7)
    snow = np.zeros((gh, BW, 3))
    snow[:] = np.array([206, 222, 240], float)
    snow *= (0.92 + 0.12 * k)[..., None]
    snow *= (0.93 + 0.1 * nz)[..., None]
    sl = _np2img(np.dstack([snow, np.full((gh, BW), 255.0)]))
    img.paste(sl, (0, hz))
    d = ImageDraw.Draw(img)
    # wind ridges / sastrugi
    for _ in range(46):
        y = rng.randint(hz + 40, BH); pk = (y - hz) / gh
        x = rng.randint(-100, BW); w = rng.randint(60, 220) * (0.4 + pk)
        d.arc([x - w, y - 8 * (0.4 + pk), x + w, y + 8 * (0.4 + pk)], 190, 350, fill=(244, 249, 255, 255), width=max(2, int(4 * pk + 1)))
        d.arc([x - w, y - 6 * (0.4 + pk) + 4, x + w, y + 6 * (0.4 + pk) + 4], 200, 340, fill=(170, 190, 216, 255), width=max(1, int(2 * pk + 1)))
    # icebergs (up to 'ten storeys' tall)
    slots = [(0.10, 1.25), (0.86, 1.0), (0.40, 0.55), (0.66, 0.45), (0.98, 0.6), (0.24, 0.4)][:bergs]
    for i, (bx, size) in enumerate(slots):
        cx = int(bx * BW); by = hz + int(26 + 50 * size)
        w = int(260 * size * rng.uniform(0.85, 1.2)); h = int((420 if not polar else 180) * size * rng.uniform(0.8, 1.15))
        n = 9; top = []
        for j in range(n + 1):
            u = j / n
            top.append((cx - w / 2 + w * u, by - h * (math.sin(u * math.pi) ** 0.6) * rng.uniform(0.78, 1.0)))
        poly = [(cx - w / 2 - 20, by)] + top + [(cx + w / 2 + 20, by)]
        d.polygon(poly, fill=(236, 244, 252, 255))
        peak = max(top, key=lambda p: -p[1])
        d.polygon([peak] + [p for p in top if p[0] >= peak[0]] + [(cx + w / 2 + 20, by), (peak[0] + w * 0.08, by)], fill=(150, 196, 228, 255))
        d.polygon([peak, (peak[0] + w * 0.08, by), (peak[0] - w * 0.06, by)], fill=(190, 222, 244, 255))
        d.line([(cx - w / 2 - 30, by + 4), (cx + w / 2 + 30, by + 4)], fill=(150, 175, 205, 255), width=5)
    # packed-snow fairway and the 'white' (smooth ice green)
    fy = hz + 170
    fw = Image.new("RGBA", (BW, BH), (180, 198, 222, 0)); fd = ImageDraw.Draw(fw)
    fd.polygon([(BW * 0.60, fy), (BW * 0.78, fy), (BW * 0.98, BH), (BW * 0.06, BH)], fill=(180, 198, 222, 110))
    img.alpha_composite(fw.filter(ImageFilter.GaussianBlur(30)))
    gx, gy = int(BW * 0.70), int(BH * 0.80)
    gl = Image.new("RGBA", (BW, BH), (0, 0, 0, 0)); gd = ImageDraw.Draw(gl)
    gd.ellipse([gx - 340, gy - 74, gx + 340, gy + 84], fill=(150, 196, 226, 255))
    gd.ellipse([gx - 320, gy - 66, gx + 320, gy + 74], fill=(184, 222, 244, 255))
    gd.ellipse([gx - 260, gy - 52, gx + 40, gy - 8], fill=(232, 246, 255, 200))       # glare on the ice
    img.alpha_composite(gl.filter(ImageFilter.GaussianBlur(2)))
    a = np.asarray(img, float)
    a[..., :3] += np.random.default_rng(seed).normal(0, 2.6, (BH, BW, 1))
    yy, xx = np.mgrid[0:BH, 0:BW]
    v = 1 - 0.26 * (((xx - BW / 2) / BW) ** 2 + ((yy - BH / 2) / BH) ** 2) * 2.2
    a[..., :3] *= v[..., None]
    return _np2img(a), (gx, gy)


def _tinted_ball(img, cx, cy, R, frame, col, shadow=None):
    R = max(4, int(R))
    if shadow:
        sx, sy, sr = shadow
        sh = soft_blob((int(sr * 2.2), int(sr * 0.6)), (20, 40, 80), 110, max(3, int(sr * 0.12)))
        _paste(img, sh, int(sx - sh.width / 2), int(sy - sh.height / 2))
    base = ball_sprite(64 if R <= 64 else 150 if R <= 150 else 300, frame % 16)
    b = base.resize((2 * R + 4, 2 * R + 4), Image.BICUBIC) if base.width != 2 * R + 4 else base
    a = np.asarray(b, float).copy()
    lum = a[..., :3].mean(-1, keepdims=True) / 248.0
    spec = np.clip(lum - 1.0, 0, 1)
    a[..., :3] = np.clip(np.array(col, float)[None, None, :] * np.clip(lum, 0, 1) * 1.05 + 255 * spec * 2, 0, 255)
    _paste(img, _np2img(a), int(cx - b.width / 2), int(cy - b.height / 2))


def _skua(img, x, y, s, t, face=1):
    """a brown skua in flight: the generic gull, re-coloured"""
    lay = Image.new("RGBA", (int(s * 5), int(s * 5)), (0, 0, 0, 0))
    _gull(lay, lay.width / 2, lay.height / 2, s, t, True, face)
    a = np.asarray(lay, float).copy()
    rgb = a[..., :3]
    orange = (rgb[..., 0] > 200) & (rgb[..., 2] < 120)
    lum = rgb.mean(-1, keepdims=True) / 255.0
    brown = np.array([118, 84, 56], float) * (0.45 + 0.75 * lum)
    rgb[:] = np.where(orange[..., None], np.array([40, 36, 34], float), brown)
    _paste(img, _np2img(a), int(x - lay.width / 2), int(y - lay.height / 2))


def make_ice(spec, dur, cues=None):
    cues = cues or [0.0]
    base, (gx, gy) = ice_base(spec.get("seed", 3), bool(spec.get("polar", False)), spec.get("bergs", 5))
    col = tuple(spec.get("ball_color", [236, 64, 40]))
    mode = spec.get("ball", "rest")
    flakes = random.Random(7)
    fl = [(flakes.uniform(0, W), flakes.uniform(0, H), flakes.uniform(2, 7), flakes.uniform(0.6, 1.4)) for _ in range(140)]
    sk = spec.get("skua")

    def cue_t(c, delay=0.0):
        return (cues[c] if c < len(cues) else cues[-1]) + delay

    def bg(t):
        f, box = camera(base, t, dur, 1.0, 1.1, pan=(0, -60), focus=(0.5, 0.52))
        s = frame_scale(box)
        fx, fy = to_frame(box, gx, gy)
        d = ImageDraw.Draw(f)
        d.ellipse([fx - 34 * s, fy - 10 * s, fx + 34 * s, fy + 10 * s], fill=(16, 30, 50, 255))   # oversized cup
        draw_flag(f, fx, fy, s * 1.5, t)
        if mode == "rest":
            bx, by = to_frame(box, BW * 0.47, BH * 0.905)
            _tinted_ball(f, bx, by - 70 * s, 70 * s, 2, col, shadow=(bx + 14 * s, by - 6 * s, 70 * s))
        elif mode == "flight":
            T = 2.4
            u = (t % (T + 1.2)) / T
            if u <= 1:
                pts = [(0.12, 1.02, 1.0), (0.62, 0.18, 0.30), (0.80, 0.42, 0.10)]
                def at(uu):
                    a_ = (1 - uu) ** 2; b_ = 2 * uu * (1 - uu); c_ = uu * uu
                    return [a_ * pts[0][i] + b_ * pts[1][i] + c_ * pts[2][i] for i in range(3)]
                for k in range(14, 0, -1):
                    x, y, r = at(max(0, u - k * 0.012))
                    px, py = to_frame(box, x * BW, y * BH)
                    rr = max(2, 60 * r * s * 0.6)
                    trail = soft_blob((int(rr * 2), int(rr * 2)), col, int(80 * (1 - k / 15)), 3)
                    _paste(f, trail, int(px - trail.width / 2), int(py - trail.height / 2))
                x, y, r = at(u)
                px, py = to_frame(box, x * BW, y * BH)
                _tinted_ball(f, px, py, 60 * r * s, int(t * 30), col)
        if sk:
            t0 = cue_t(sk.get("cue", 0), sk.get("delay", 0.5)); dd = sk.get("dur", 4.0)
            u = (t - t0) / dd
            if 0 <= u <= 1:                                # swoops in from the right, down to the ball, off to the left with it
                x = W * (1.15 - 1.4 * u)
                y = H * (0.30 + 0.48 * math.sin(min(1, u * 1.6) * math.pi / 2) - 0.55 * max(0, u - 0.62) ** 1.4)
                size = 150
                if u > 0.5:
                    _tinted_ball(f, x + 0.62 * size, y + 0.62 * size, 24, 3, col)
                _skua(f, x, y, size, t, face=-1)
            if mode == "skua" and u < 0.5:                 # ball waits on the ice until the skua grabs it
                px_, py_ = W * 0.45 + 0.62 * 150, H * (0.30 + 0.48 * math.sin(0.8 * math.pi / 2)) + 0.62 * 150
                _tinted_ball(f, px_, py_, 24, 3, col, shadow=(px_ + 6, py_ + 22, 22))
        if spec.get("snow"):
            for (x0, y0, r, sp) in fl:
                y = (y0 + t * 120 * sp) % H
                x = x0 + 30 * math.sin(t * 0.9 * sp + y0)
                d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 200))
        return f
    return bg
