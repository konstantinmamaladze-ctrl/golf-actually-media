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
    if kind == "moon":
        return make_moon(dur, ball=spec.get("ball", True))
    if kind == "hole":
        return make_hole(dur, mode=spec.get("ball", "in"))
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
    while yy < h["far"] * 1.5:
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

    def bg(t):
        f = base.copy()
        d = ImageDraw.Draw(f)
        # flag
        fx, fy = P(flag[0], flag[1])
        sc = P.scale(flag[1])
        hpx = max(26, 9 * sc * 1.8)
        d.line([(fx, fy), (fx, fy - hpx)], fill=(250, 250, 250, 255), width=3)
        wv = math.sin(t * 6) * 0.15
        d.polygon([(fx, fy - hpx), (fx + hpx * (0.45 + wv * 0.2), fy - hpx * (0.86 + wv * 0.1)), (fx, fy - hpx * 0.72)], fill=(255, 70, 70, 255))
        d.ellipse([fx - 4, fy - 2, fx + 4, fy + 2], fill=(15, 20, 15, 255))
        pos, trail, moving, done_i = ball_state(t)
        if pos is None:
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
        # world-pinned labels
        for m in spec.get("labels", []):
            at = cues[min(m.get("cue", 0), len(cues) - 1)] + m.get("delay", 0)
            if t >= at:
                lx, ly = Z(*P(*m["at"]))
                _tag(f, m["text"], lx + m.get("dx", 0), ly + m.get("dy", -40), size=m.get("size", 36),
                     alpha=min(1.0, (t - at) / 0.3))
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
