#!/usr/bin/env python3
"""Spec in, finished vertical short out.

usage: make_short.py SPEC.json OUT_DIR [--stills]

Pipeline: Kokoro voiceover (line by line, timings recorded) -> animated scenes
(PIL frames piped to ffmpeg, one file per scene) -> synth music + SFX ducked
under the voice -> concat, mux, loudness-normalise to -14 LUFS.
See ../SKILL.md for the spec format.
"""
import json, math, os, random, subprocess, sys, wave
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenes3d

W, H, FPS = 1080, 1920, 30
MODEL_DIR = os.path.expanduser(os.environ.get("KOKORO_DIR", "~/.cache/kokoro"))
MODEL_URLS = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}

# ---------------------------------------------------------------- fonts
def _find(cands):
    for c in cands:
        if os.path.exists(c):
            return c
    raise SystemExit(f"font not found: {cands}")

INTER = "/usr/share/fonts/opentype/inter/"
BLACK = _find([INTER + "InterDisplay-Black.otf", INTER + "Inter-Black.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"])
XBOLD = _find([INTER + "InterDisplay-ExtraBold.otf", INTER + "Inter-ExtraBold.otf", BLACK])
SEMI = _find([INTER + "Inter-SemiBold.otf", INTER + "Inter-Bold.otf", XBOLD])

# ---------------------------------------------------------------- themes
THEMES = {
    "golf": dict(bg_top=(8, 30, 20), bg_bot=(14, 52, 34), glow=(170, 255, 120), glow_a=30,
                 accent=(222, 255, 90), red=(255, 92, 92), text=(255, 255, 255), grey=(165, 190, 175),
                 dim=(95, 125, 108), alt=(120, 200, 255), chip_fg=(12, 30, 18), ball=True),
    "night": dict(bg_top=(14, 13, 24), bg_bot=(24, 17, 46), glow=(255, 190, 60), glow_a=38,
                  accent=(255, 210, 63), red=(255, 77, 77), text=(255, 255, 255), grey=(150, 150, 170),
                  dim=(90, 90, 110), alt=(140, 160, 255), chip_fg=(20, 20, 30), ball=False),
}
T = None  # active theme


def col(name):
    if isinstance(name, (list, tuple)):
        return tuple(name)
    return {"accent": T["accent"], "red": T["red"], "white": T["text"], "grey": T["grey"],
            "alt": T["alt"], "green": (110, 220, 140)}.get(name, T["accent"])


# ---------------------------------------------------------------- easing / helpers
def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def prog(t, s, d): return clamp((t - s) / d)
def ease_out(p): return 1 - (1 - p) ** 3
def ease_back(p, s=1.9):
    p -= 1
    return p * p * ((s + 1) * p + s) + 1


@lru_cache(None)
def font(path, size): return ImageFont.truetype(path, size)


@lru_cache(None)
def text_layer(line, path, size, shadow=True):
    f = font(path, size)
    widths = [f.getlength(t) for t, _ in line]
    asc, desc = f.getmetrics()
    pad = 16 if shadow else 4
    img = Image.new("RGBA", (int(sum(widths)) + 2 * pad, asc + desc + 2 * pad), (0, 0, 0, 0))
    if shadow:
        m = Image.new("L", img.size, 0)
        md = ImageDraw.Draw(m)
        x = pad
        for (t, c), w in zip(line, widths):
            md.text((x, pad + 5), t, font=f, fill=255, stroke_width=2)
            x += w
        m = m.filter(ImageFilter.GaussianBlur(7)).point(lambda v: int(v * 0.85))
        img.putalpha(m)
    d = ImageDraw.Draw(img)
    x = pad
    for (t, c), w in zip(line, widths):
        d.text((x, pad), t, font=f, fill=tuple(c) + (255,))
        x += w
    return img


def fit_size(line, path, size, maxw=920):
    while text_layer(line, path, size).width > maxw and size > 30:
        size -= 4
    return size


def paste(frame, layer, cx, cy, alpha=1.0, scale=1.0, anchor="center"):
    if alpha <= 0.003:
        return
    if abs(scale - 1) > 0.002:
        layer = layer.resize((max(1, int(layer.width * scale)), max(1, int(layer.height * scale))), Image.BICUBIC)
    if alpha < 0.999:
        layer = layer.copy()
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    x = int(cx - layer.width / 2) if anchor == "center" else int(cx)
    y = int(cy - layer.height / 2)
    if 0 <= x and 0 <= y and x + layer.width <= W and y + layer.height <= H:
        frame.alpha_composite(layer, (x, y))
    else:
        tmp = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        tmp.paste(layer, (x, y), layer)
        frame.alpha_composite(tmp)


def parse_markup(s, base):
    """'Sharks are *OLDER*' -> segments; *...* is accent."""
    segs, hot = [], False
    for i, part in enumerate(s.split("*")):
        if part:
            segs.append((part, T["accent"] if hot else base))
        hot = not hot
    return tuple(segs)


# ---------------------------------------------------------------- background
@lru_cache(None)
def background(gx, gy):
    bg = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    d = ImageDraw.Draw(bg)
    a, b = T["bg_top"], T["bg_bot"]
    for y in range(H):
        k = y / H
        d.line([(0, y), (W, y)], fill=tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3)) + (255,))
    g = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(g).ellipse([gx - 500, gy - 500, gx + 500, gy + 500], fill=T["glow"] + (T["glow_a"],))
    bg.alpha_composite(g.filter(ImageFilter.GaussianBlur(160)))
    return bg


@lru_cache(None)
def ball_layer():
    R = 330
    img = Image.new("RGBA", (2 * R + 4, 2 * R + 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([2, 2, 2 * R + 2, 2 * R + 2], fill=(255, 255, 255, 22), outline=(255, 255, 255, 46), width=4)
    rng = random.Random(3)
    for r in range(18, R - 10, 34):
        n = max(1, int(2 * math.pi * r / 36))
        off = rng.random()
        for k in range(n):
            a = 2 * math.pi * (k + off) / n
            x, y = R + 2 + r * math.cos(a), R + 2 + r * math.sin(a)
            s = 11 * (1 - (r / R) ** 2) ** 0.35 + 3
            d.ellipse([x - s, y - s, x + s, y + s], fill=(255, 255, 255, 20))
    return img


def decor(frame, gt):
    if not T.get("ball"):
        return
    b = ball_layer().rotate(gt * 9, resample=Image.BICUBIC)
    tmp = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    tmp.paste(b, (W - b.width // 2 - 30, H - b.height // 2 - 260), b)
    frame.alpha_composite(tmp)


@lru_cache(None)
def legibility_overlay():
    a = np.interp(np.arange(H), [0, 300, 700, 1150, 1500, H], [175, 150, 110, 95, 70, 40])
    arr = np.zeros((H, 1, 4), np.uint8)
    arr[:, 0, 3] = a.astype(np.uint8)
    arr[:, 0, :3] = (4, 14, 8)
    return Image.fromarray(arr, "RGBA").resize((W, H))


def frosted_panel(frame, y0, y1, alpha=1.0):
    if alpha <= 0.01:
        return
    y0, y1 = int(max(30, y0)), int(min(H - 30, y1))
    box = (50, y0, W - 50, y1)
    region = frame.crop(box).filter(ImageFilter.GaussianBlur(16))
    tint = Image.new("RGBA", region.size, (6, 20, 12, int(120 * alpha)))
    region.alpha_composite(tint)
    mask = Image.new("L", region.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, region.width - 1, region.height - 1], radius=42, fill=int(255 * alpha))
    frame.paste(region, box[:2], mask)
    ImageDraw.Draw(frame).rounded_rectangle(box, radius=42, outline=(255, 255, 255, int(40 * alpha)), width=2)


def progress_bar(frame, gt, total):
    d = ImageDraw.Draw(frame)
    d.rectangle([0, 0, W, 10], fill=(255, 255, 255, 40))
    d.rectangle([0, 0, int(W * gt / total), 10], fill=T["accent"] + (255,))


# ---------------------------------------------------------------- components
def headline(frame, t, lines, y0, size=None, start=0.1, stagger=0.13):
    segs = [parse_markup(l, T["text"]) for l in lines]
    size = size or {1: 130, 2: 120, 3: 100}.get(len(lines), 88)
    size = min(fit_size(s, BLACK, size) for s in segs)
    lh = text_layer(segs[0], BLACK, size).height * 0.92
    for i, s in enumerate(segs):
        p = ease_out(prog(t, start + i * stagger, 0.35))
        paste(frame, text_layer(s, BLACK, size), W / 2, y0 + i * lh + (1 - p) * 40, alpha=p)
    return y0 + len(segs) * lh


def chip(frame, t, text, cy, start=0.0):
    p = prog(t, start, 0.3)
    if p <= 0:
        return
    lay = text_layer(((text, T["chip_fg"]),), XBOLD, 54, False)
    w, h = lay.width + 56, lay.height + 18
    c = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(c).rounded_rectangle([0, 0, w - 1, h - 1], radius=h // 2, fill=T["accent"] + (255,))
    c.alpha_composite(lay, (28, 9))
    paste(frame, c, W / 2, cy, alpha=ease_out(p), scale=0.6 + 0.4 * ease_back(p))


def v_timeline(frame, t, v, cue, axis_y):
    lo, hi = v["min"], v["max"]
    rev = v.get("reverse", False)       # e.g. "millions of years ago": bigger = further left
    x_of = lambda x: 90 + ((hi - x) if rev else (x - lo)) / (hi - lo) * 900
    start = cue(v.get("cue", 1), v.get("delay", 0))
    pa = ease_out(prog(t, start, 0.6))
    if pa <= 0:
        return
    d = ImageDraw.Draw(frame)
    d.line([(90, axis_y), (90 + 900 * pa, axis_y)], fill=(255, 255, 255, 110), width=6)
    for s in v.get("spans", []):
        at = cue(s["cue"], s.get("delay", 0.1))
        p = ease_out(prog(t, at, 0.55))
        if p <= 0:
            continue
        x1, x2 = x_of(s["from"]), x_of(s["to"])
        xe = x1 + (x2 - x1) * p
        c = col(s.get("color", "accent"))
        ImageDraw.Draw(frame).rounded_rectangle([min(x1, xe), axis_y - 9, max(x1, xe), axis_y + 9], radius=9, fill=c + (255,))
        lp = ease_out(prog(t, at + 0.4, 0.35))
        ly = axis_y - 70 if s.get("side") == "above" else axis_y + 270
        lay = text_layer(((s["label"], c),), XBOLD, fit_size(((s["label"], c),), XBOLD, 48, 900))
        paste(frame, lay, clamp((x1 + x2) / 2, 90 + lay.width / 2, 990 - lay.width / 2), ly + (1 - lp) * 20, alpha=lp)
    for m in v.get("markers", []):
        p = prog(t, cue(m["cue"], m.get("delay", 0.3)), 0.35)
        if p <= 0:
            continue
        x, c = x_of(m["value"]), col(m.get("color", "accent"))
        r = 20 * ease_back(p)
        d = ImageDraw.Draw(frame)
        d.ellipse([x - r - 6, axis_y - r - 6, x + r + 6, axis_y + r + 6], fill=T["bg_top"] + (255,))
        d.ellipse([x - r, axis_y - r, x + r, axis_y + r], fill=c + (255,))
        a = ease_out(p)
        if m.get("top"):
            paste(frame, text_layer(((m["top"], c),), BLACK, 60), clamp(x, 150, 930), axis_y - 80, alpha=a)
        for i, txt in enumerate([m.get("label", ""), m.get("sub", "")]):
            if txt:
                lay = text_layer(((txt, T["text"] if i == 0 else T["grey"]),), XBOLD if i == 0 else SEMI, 46 if i == 0 else 38)
                paste(frame, lay, clamp(x, 40 + lay.width / 2, 1040 - lay.width / 2), axis_y + 95 + i * 54, alpha=a)


def v_bars(frame, t, v, cue, y0):
    for i, b in enumerate(v["items"]):
        y = y0 + i * 200
        at = cue(b["cue"], b.get("delay", 0.2))
        p = prog(t, at, 0.7)
        if p <= 0:
            continue
        a = ease_out(prog(t, at, 0.3))
        c = col(b.get("color", "accent" if i == 0 else "alt"))
        paste(frame, text_layer(((b["label"], T["text"]),), XBOLD, 50), 90, y, alpha=a, anchor="left")
        w = 880 * b["frac"] * ease_out(p)
        ImageDraw.Draw(frame).rounded_rectangle([90, y + 50, 90 + max(w, 40), y + 140], radius=22, fill=c + (255,))
        full = 880 * b["frac"]
        vl = text_layer(((b["value"], T["chip_fg"]),), BLACK, 52, False)
        if full > vl.width + 48:
            if w > vl.width + 40:
                paste(frame, vl, 90 + w - vl.width - 24, y + 95, alpha=a, anchor="left")
        else:
            vl = text_layer(((b["value"], c),), BLACK, 52)
            paste(frame, vl, 90 + max(w, 40) + 22, y + 95, alpha=ease_out(prog(t, at + 0.4, 0.3)), anchor="left")
    note = v.get("note")
    if note:
        p = ease_out(prog(t, cue(note["cue"], note.get("delay", 0.1)), 0.35))
        lay = text_layer(((note["text"], T["grey"]),), XBOLD, fit_size(((note["text"], T["grey"]),), XBOLD, 46))
        paste(frame, lay, W / 2, y0 + len(v["items"]) * 200 + 40 + (1 - p) * 20, alpha=p)


def v_stat(frame, t, v, cue, y0):
    p = prog(t, cue(v.get("cue", 1), v.get("delay", 0.2)), 0.45)
    if p > 0:
        seg = parse_markup(v["value"], T["accent"])
        lay = text_layer(seg, BLACK, fit_size(seg, BLACK, 190, 960))
        paste(frame, lay, W / 2, y0 + 90, alpha=clamp(p * 3), scale=1.5 - 0.5 * ease_back(p))
        if v.get("label"):
            a = ease_out(prog(t, cue(v.get("cue", 1), v.get("delay", 0.2) + 0.3), 0.35))
            for i, ln in enumerate(v["label"].split("\n")):
                paste(frame, text_layer(((ln, T["text"]),), XBOLD, 50), W / 2, y0 + 250 + i * 64, alpha=a)
    note = v.get("note")
    if note:
        p = ease_out(prog(t, cue(note["cue"], note.get("delay", 0.1)), 0.35))
        lay = text_layer(((note["text"], T["grey"]),), XBOLD, fit_size(((note["text"], T["grey"]),), XBOLD, 46))
        paste(frame, lay, W / 2, y0 + 420 + (1 - p) * 20, alpha=p)


def v_list(frame, t, v, cue, y0):
    d = ImageDraw.Draw(frame)
    for i, it in enumerate(v["items"]):
        y = y0 + i * 120
        p = prog(t, cue(it["cue"], it.get("delay", 0.15)), 0.35)
        if p <= 0:
            continue
        a, c = ease_out(p), col(it.get("color", "accent"))
        r = 26 * ease_back(p)
        d.ellipse([120 - r, y - r, 120 + r, y + r], fill=c + (255,))
        mark = text_layer(((it.get("mark", str(i + 1)), T["chip_fg"]),), BLACK, 34, False)
        paste(frame, mark, 120, y, alpha=a)
        seg = parse_markup(it["text"], T["text"])
        lay = text_layer(seg, XBOLD, fit_size(seg, XBOLD, 54, 840))
        paste(frame, lay, 170 + (1 - a) * 30, y, alpha=a, anchor="left")


VISUALS = {"timeline": (v_timeline, 0), "bars": (v_bars, -150), "stat": (v_stat, -170), "list": (v_list, -110)}


# ---------------------------------------------------------------- voiceover
def ensure_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for f, url in MODEL_URLS.items():
        p = os.path.join(MODEL_DIR, f)
        if not os.path.exists(p) or os.path.getsize(p) < 1_000_000:
            subprocess.run(["curl", "-sSfL", "-o", p + ".part", url], check=True)
            os.replace(p + ".part", p)


def synth_vo(spec, out):
    import soundfile as sf
    from kokoro_onnx import Kokoro
    ensure_models()
    k = Kokoro(os.path.join(MODEL_DIR, "kokoro-v1.0.onnx"), os.path.join(MODEL_DIR, "voices-v1.0.bin"))
    voice, speed = spec.get("voice", "am_michael"), spec.get("speed", 1.2)
    LEAD, GAP, TAIL, SR = 0.1, 0.1, 0.32, 24000
    timing, chunks, clock = [], [], 0.0
    for sc in spec["scenes"]:
        t, cues, parts = LEAD, [], [np.zeros(int(LEAD * SR))]
        for i, line in enumerate(sc["lines"]):
            a, sr = k.create(line, voice=voice, speed=speed, lang="en-us")
            idx = np.where(np.abs(a) > 0.01)[0]
            a = a[max(0, idx[0] - 240): idx[-1] + 2400]
            cues.append(round(t, 3)); parts.append(a); t += len(a) / SR
            if i < len(sc["lines"]) - 1:
                parts.append(np.zeros(int(GAP * SR))); t += GAP
        parts.append(np.zeros(int(TAIL * SR)))
        a = np.concatenate(parts)
        dur = math.ceil(len(a) / SR * FPS) / FPS
        a = np.pad(a, (0, int(round(dur * SR)) - len(a)))
        chunks.append(a)
        timing.append({"start": clock, "dur": dur, "cues": cues})
        clock += dur
    vo = np.concatenate(chunks)
    vo = vo / np.max(np.abs(vo)) * 0.89
    sf.write(f"{out}/vo.wav", vo, SR)
    json.dump({"scenes": timing, "total": clock}, open(f"{out}/timing.json", "w"), indent=1)


# ---------------------------------------------------------------- scenes
GLOWS = [(540, 900), (200, 1300), (900, 1250), (300, 1200), (880, 1300), (220, 1250)]


def build_scene(sc, idx, tm, sfx):
    cues = tm["cues"]
    def cue(i, delay=0.0):
        i = min(i, len(cues) - 1)
        tt = cues[i] + delay
        return tt
    kind = sc["type"]
    if kind == "hook":
        FAKE = sc.get("punch_at", 0.7)
        sfx.append((tm["start"] + FAKE + 0.3, "impact"))
        if len(cues) > 1: sfx.append((tm["start"] + cues[1], "pop"))
        def draw(f, t):
            top = parse_markup(sc["top"], T["text"])
            p1 = prog(t, 0, 0.18)
            paste(f, text_layer(top, BLACK, fit_size(top, BLACK, 128)), W / 2, 760, alpha=clamp(0.4 + p1), scale=1.2 - 0.2 * ease_out(p1))
            p2 = prog(t, FAKE, 0.32)
            sh = 10 * math.sin(t * 90) * (FAKE + 0.53 - t) / 0.25 if FAKE + 0.28 < t < FAKE + 0.53 else 0
            pun = ((sc["punch"], T["red"]),)
            if p2 > 0:
                paste(f, text_layer(pun, BLACK, fit_size(pun, BLACK, 170)), W / 2 + sh, 930, alpha=clamp(p2 * 3), scale=1.7 - 0.7 * ease_back(p2))
            if sc.get("sub"):
                p3 = ease_out(prog(t, cue(1), 0.35))
                sub = ((sc["sub"], T["accent"]),)
                paste(f, text_layer(sub, XBOLD, fit_size(sub, XBOLD, 62)), W / 2, 1110 + (1 - p3) * 30, alpha=p3)
        return draw
    if kind == "end":
        sfx += [(tm["start"] + 0.6, "pop"), (tm["start"] + cue(1), "pop")]
        def draw(f, t):
            headline(f, t, sc["headline"], 720, 120, start=0.0, stagger=0.12)
            if sc.get("chip"): chip(f, t, sc["chip"], 1010, start=0.6)
            p = ease_out(prog(t, cue(1), 0.4))
            for i, ln in enumerate(sc.get("notes", [])):
                seg = parse_markup(ln, T["grey"] if i == 0 else T["accent"])
                paste(f, text_layer(seg, XBOLD, fit_size(seg, XBOLD, 54)), W / 2, 1160 + i * 70 + (1 - p) * 25, alpha=p)
        return draw
    # fact / tip scene
    v = sc.get("visual") or {}
    sfx.append((tm["start"] + 0.02, "chip"))
    for key in ("markers", "items"):
        for m in v.get(key, []):
            sfx.append((tm["start"] + cue(m["cue"], m.get("delay", 0.3 if key == "markers" else 0.2)), "pop"))
    for s in v.get("spans", []):
        sfx.append((tm["start"] + cue(s["cue"], s.get("delay", 0.1)), "pop"))
    if v.get("kind") == "stat":
        sfx.append((tm["start"] + cue(v.get("cue", 1), v.get("delay", 0.2)) + 0.25, "impact_small"))
    nlines = len(sc["headline"])
    def draw(f, t):
        if sc.get("chip"): chip(f, t, sc["chip"], 410)
        y_end = headline(f, t, sc["headline"], 560 if nlines <= 3 else 530)
        if v.get("kind") in VISUALS:
            fn, _ = VISUALS[v["kind"]]
            y = {"timeline": 1170, "bars": 900, "stat": 1000, "list": 1040}[v["kind"]]
            y = max(y, int(y_end) + 130)
            k = v["kind"]
            n = len(v.get("items", []))
            span = {"timeline": (y - 150, y + 330), "bars": (y - 50, y + n * 200 + (80 if v.get("note") else 0)),
                    "stat": (y - 50, y + (470 if v.get("note") else 360)), "list": (y - 80, y + n * 120 - 40)}[k]
            if k == "stat" and "\n" in v.get("label", ""):
                span = (span[0], span[1] + 50)
            first = cue(v.get("cue", 1), v.get("delay", 0)) if k in ("timeline", "stat") else min(
                cue(i_["cue"], i_.get("delay", 0.2)) for i_ in v["items"])
            frosted_panel(f, span[0], span[1], ease_out(prog(t, first - 0.25, 0.35)))
            fn(f, t, v, cue, y)
    return draw


# ---------------------------------------------------------------- audio
def make_audio(spec, timing, sfx_events, out):
    from scipy.signal import butter, lfilter, resample_poly
    import soundfile as sf
    SR = 44100
    N = int(SR * timing["total"])
    rng = np.random.default_rng(spec.get("seed", 7))
    def env(n, a, d):
        tt = np.arange(n) / SR
        return np.minimum(1, tt / a) * np.exp(-tt / d)
    def add(buf, sig, t, g=1.0):
        i = int(t * SR)
        if 0 <= i < N:
            n = min(len(sig), N - i); buf[i:i + n] += sig[:n] * g
    def kick():
        n = int(0.35 * SR); tt = np.arange(n) / SR
        return np.sin(2 * np.pi * np.cumsum(45 + 110 * np.exp(-tt * 30)) / SR) * env(n, 0.001, 0.14)
    def hat():
        n = int(0.05 * SR); b, a = butter(2, 7000 / (SR / 2), "high")
        return lfilter(b, a, rng.standard_normal(n)) * env(n, 0.0005, 0.012)
    def clap():
        n = int(0.25 * SR); b, a = butter(2, [900 / (SR / 2), 3500 / (SR / 2)], "band")
        return lfilter(b, a, rng.standard_normal(n)) * env(n, 0.001, 0.06)
    def bass(fq, d):
        n = int(d * SR); tt = np.arange(n) / SR
        s = np.sin(2 * np.pi * fq * tt) + 0.3 * np.sin(4 * np.pi * fq * tt)
        return np.tanh(1.5 * s) * np.minimum(1, tt / 0.005) * np.minimum(1, (d - tt) / 0.03)
    def pluck(fq, d=0.4):
        n = int(d * SR); tt = np.arange(n) / SR
        return sum(np.sin(2 * np.pi * fq * k * tt) / k for k in (1, 2, 3)) * env(n, 0.003, 0.18)
    def whoosh(d=0.45):
        n = int(d * SR); noise = rng.standard_normal(n); o = np.zeros(n)
        for i in range(0, n, 1024):
            b, a = butter(2, (400 + 6000 * (i / n) ** 2) / (SR / 2), "low"); o[i:i + 1024] = lfilter(b, a, noise[i:i + 1024])
        return o * (np.arange(n) / n) ** 2
    def pop():
        n = int(0.08 * SR); tt = np.arange(n) / SR
        return np.sin(2 * np.pi * np.cumsum(1400 - 700 * tt / 0.08) / SR) * env(n, 0.001, 0.025)
    def impact(g=1.0):
        n = int(0.9 * SR); k = kick(); b, a = butter(2, 2500 / (SR / 2), "low")
        return (np.pad(k, (0, n - len(k))) * 1.3 + lfilter(b, a, rng.standard_normal(n)) * env(n, 0.001, 0.18) * 0.7) * g

    progs = [  # (roots, chords)
        ([55.0, 43.65, 65.41, 49.0], [[220, 261.6, 329.6], [174.6, 220, 261.6], [261.6, 329.6, 392], [196, 246.9, 293.7]]),
        ([49.0, 41.2, 55.0, 43.65], [[196, 246.9, 293.7], [164.8, 196, 246.9], [220, 261.6, 329.6], [174.6, 220, 261.6]]),
        ([65.41, 55.0, 43.65, 49.0], [[261.6, 329.6, 392], [220, 261.6, 329.6], [174.6, 220, 261.6], [196, 246.9, 293.7]]),
    ]
    roots, chords = progs[spec.get("seed", 0) % len(progs)]
    bpm = 104 + (spec.get("seed", 0) * 7) % 16
    beat = 60 / bpm
    sc = timing["scenes"]
    d0, d1 = sc[1]["start"] if len(sc) > 1 else 0, sc[-1]["start"]
    music = np.zeros(N)
    for b in range(int(timing["total"] / beat) + 1):
        t = b * beat; bar = (b // 4) % 4; on = d0 - 0.01 <= t < d1
        if on:
            if b % 4 in (0, 2) or b % 8 == 7: add(music, kick(), t, 0.9)
            if b % 4 in (1, 3): add(music, clap(), t, 0.35)
            add(music, hat(), t + beat / 2, 0.18); add(music, hat(), t, 0.10)
            add(music, bass(roots[bar], beat * 0.9), t, 0.22)
        for k in range(2):
            add(music, pluck(chords[bar][(b * 2 + k) % 3] * 2), t + k * beat / 2, 0.07 if on else 0.05)
    music /= np.max(np.abs(music))
    fx = np.zeros(N)
    for s in sc[1:]:
        add(fx, whoosh(), s["start"] - 0.45, 0.22)
    for t, kind in sfx_events:
        if kind == "impact": add(fx, impact(), t - 0.05, 0.8)
        elif kind == "impact_small": add(fx, impact(0.5), t - 0.05, 0.8)
        else: add(fx, pop(), t, 0.34 if kind == "chip" else 0.28)
    vo, vsr = sf.read(f"{out}/vo.wav")
    vo = resample_poly(vo, SR, vsr)[:N]; vo = np.pad(vo, (0, N - len(vo)))
    b, a = butter(1, 4 / (SR / 2), "low")
    envl = np.clip(lfilter(b, a, np.abs(vo)) * 12, 0, 1)
    mix = vo + music * 0.30 * (1 - 0.55 * envl) + fx * 0.55
    f = int(0.6 * SR); mix[-f:] *= np.linspace(1, 0, f)
    mix /= np.max(np.abs(mix)) * 1.05
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(f"{out}/audio.wav", "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(np.repeat(pcm[:, None], 2, axis=1).tobytes())


# ---------------------------------------------------------------- main
_RENDER = None
def _render_index(i):
    return _RENDER(i)


def big_text(text, size, color, stroke=10):
    f = font(BLACK, size)
    w = int(f.getlength(text)) + 2 * stroke + 40
    asc, desc = f.getmetrics()
    img = Image.new("RGBA", (w, asc + desc + 2 * stroke + 40), (0, 0, 0, 0))
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).text((20 + stroke, 20 + stroke + 10), text, font=f, fill=255, stroke_width=stroke)
    img.putalpha(m.filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * 0.8)))
    ImageDraw.Draw(img).text((20 + stroke, 20 + stroke), text, font=f, fill=tuple(color) + (255,),
                             stroke_width=stroke, stroke_fill=(8, 18, 10, 255))
    return img


def make_thumbnail(spec, out):
    th = spec.get("thumbnail")
    if not th:
        return
    bg = scenes3d.make_bg(th.get("bg", {"kind": "course"}), 6.0, 0)
    f = bg(th.get("t", 3.0))
    ov = legibility_overlay().copy()
    ov.putalpha(ov.getchannel("A").point(lambda v: int(v * 0.8)))
    f.alpha_composite(ov)
    hb = th.get("ball")
    if hb:
        glow = scenes3d.soft_blob((hb["r"] * 2.6, hb["r"] * 2.6), T["accent"], 70, 40)
        scenes3d._paste(f, glow, int(hb["x"] - glow.width / 2), int(hb["y"] - glow.height / 2))
        scenes3d.paste_ball(f, hb["x"], hb["y"], hb["r"], 1, shadow=(hb["x"] + hb["r"] * 0.25, hb["y"] + hb["r"] * 0.95, hb["r"] * 0.9))
    y = th.get("y", 330)
    for ln in th.get("lines", []):
        txt, colr, size = ln["text"], col(ln.get("color", "white")), ln.get("size", 150)
        lay = big_text(txt, size, colr)
        while lay.width > 1040 and size > 50:
            size -= 6; lay = big_text(txt, size, colr)
        scenes3d._paste(f, lay, int(W / 2 - lay.width / 2), int(y))
        y += lay.height - 40
    if th.get("chip"):
        lay = text_layer(((th["chip"], T["chip_fg"]),), XBOLD, 60, False)
        w_, h_ = lay.width + 70, lay.height + 26
        c = Image.new("RGBA", (w_, h_), (0, 0, 0, 0))
        ImageDraw.Draw(c).rounded_rectangle([0, 0, w_ - 1, h_ - 1], radius=h_ // 2, fill=T["accent"] + (255,))
        c.alpha_composite(lay, (35, 13))
        scenes3d._paste(f, c, int(W / 2 - w_ / 2), int(th.get("chip_y", 1520)))
    name = os.path.join(out, spec.get("filename", "short") + " - cover.png")
    f.convert("RGB").save(name)
    print(name)


def main():
    global T
    spec_path, out = sys.argv[1], sys.argv[2]
    stills = "--stills" in sys.argv
    spec = json.load(open(spec_path))
    T = THEMES[spec.get("theme", "golf")]
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(f"{out}/timing.json") or os.path.getmtime(f"{out}/timing.json") < os.path.getmtime(spec_path):
        synth_vo(spec, out)
    timing = json.load(open(f"{out}/timing.json"))
    sfx, draws = [], []
    for i, (sc, tm) in enumerate(zip(spec["scenes"], timing["scenes"])):
        draws.append(build_scene(sc, i, tm, sfx))
    total = timing["total"]

    bgs = []
    for i, (sc, tm) in enumerate(zip(spec["scenes"], timing["scenes"])):
        bspec = sc.get("bg")
        if bspec is None:
            bspec = {"kind": "course", "ball": "flight"} if sc["type"] == "hook" else \
                    {"kind": "course", "tod": "sunset"} if sc["type"] == "end" else {"kind": "course"}
        bgs.append(scenes3d.make_bg(bspec, tm["dur"], i, tm["cues"]))

    def frame(i, t):
        tm = timing["scenes"][i]
        f = bgs[i](t)
        f.alpha_composite(legibility_overlay())
        draws[i](f, t)
        progress_bar(f, tm["start"] + t, total)
        return f

    if "--thumb" in sys.argv:
        make_thumbnail(spec, out)
        return
    if stills:
        for i, tm in enumerate(timing["scenes"]):
            frame(i, tm["dur"] - 0.05).convert("RGB").save(f"{out}/still_{i}.png")
        ims = [Image.open(f"{out}/still_{i}.png").resize((270, 480)) for i in range(len(draws))]
        sheet = Image.new("RGB", (280 * len(ims), 480), "white")
        for i, im in enumerate(ims): sheet.paste(im, (i * 280, 0))
        sheet.save(f"{out}/contact.png")
        print(f"{out}/contact.png")
        return

    def render_one(i):
        tm = timing["scenes"][i]
        n = round(tm["dur"] * FPS)
        tmp, dst = f"{out}/scene{i}.tmp.mp4", f"{out}/scene{i}.mp4"
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                              "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                              "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
        for k in range(n):
            p.stdin.write(frame(i, k / FPS).convert("RGB").tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise SystemExit(f"ffmpeg failed on scene {i}")
        os.replace(tmp, dst)
        return dst

    import multiprocessing as mp
    global _RENDER
    _RENDER = render_one
    with mp.get_context("fork").Pool(min(len(timing["scenes"]), os.cpu_count() or 2)) as pool:
        files = pool.map(_render_index, range(len(timing["scenes"])))
    make_thumbnail(spec, out)
    make_audio(spec, timing, sfx, out)
    with open(f"{out}/list.txt", "w") as fh:
        fh.writelines(f"file '{os.path.abspath(x)}'\n" for x in files)
    run = lambda *a: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True)
    run("-f", "concat", "-safe", "0", "-i", f"{out}/list.txt", "-c", "copy", f"{out}/video.mp4")
    final = os.path.join(out, spec.get("filename", "short") + ".mp4")
    run("-i", f"{out}/video.mp4", "-i", f"{out}/audio.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", f"{out}/final.tmp.mp4")
    os.replace(f"{out}/final.tmp.mp4", final)
    print(final, round(total, 1), "s")


if __name__ == "__main__":
    main()
