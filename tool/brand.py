"""Channel profile picture (800x800) and banner (2560x1440) for 'Golf, Actually'."""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_short as ms
import scenes3d as s3

ms.T = ms.THEMES["golf"]
ACC = ms.T["accent"]
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)


def green_field(w, h, seed=5):
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.zeros((h, w, 3))
    a[:] = (34, 92, 48)
    band = np.floor((xx * 0.8 + yy * 0.6) / (w / 11)) % 2
    a *= (1 + 0.06 * band)[..., None]
    a *= (0.88 + 0.24 * s3.fbm(h, w, seed, octaves=6, base=6))[..., None]
    r = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2)
    a *= (1.15 - 0.9 * r)[..., None]
    a += np.random.default_rng(seed).normal(0, 3, (h, w, 1))
    return s3._np2img(np.dstack([a, np.full((h, w), 255.0)]))


def badge(text, size, pad=26):
    lay = ms.text_layer(((text, ms.T["chip_fg"]),), ms.BLACK, size, False)
    w = h = max(lay.width, lay.height) + pad * 2
    c = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sh = Image.new("RGBA", (w + 40, h + 40), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([20, 28, w + 20, h + 28], fill=(0, 0, 0, 120))
    sh = sh.filter(ImageFilter.GaussianBlur(10))
    ImageDraw.Draw(c).ellipse([0, 0, w - 1, h - 1], fill=ACC + (255,), outline=(8, 30, 16, 255), width=8)
    c.alpha_composite(lay, ((w - lay.width) // 2, (h - lay.height) // 2 - 4))
    sh.alpha_composite(c, (20, 20))
    return sh


# ---------------- profile picture
S = 800
pfp = green_field(S, S)
glow = s3.soft_blob((560, 560), ACC, 60, 50)
s3._paste(pfp, glow, S // 2 - glow.width // 2 - 20, S // 2 - glow.height // 2 + 10)
s3.paste_ball(pfp, 375, 415, 250, 1, shadow=(420, 650, 220))
b = badge("?!", 120)
s3._paste(pfp, b, 520, 92)
pfp.convert("RGB").save(f"{OUT}/Golf Actually - profile picture.png")

# circle preview at real-world sizes
prev = Image.new("RGB", (560, 260), (255, 255, 255))
mask = Image.new("L", (S, S), 0); ImageDraw.Draw(mask).ellipse([0, 0, S - 1, S - 1], fill=255)
circ = pfp.copy(); circ.putalpha(mask)
x = 20
for sz in (220, 120, 64, 40):
    prev.paste(circ.resize((sz, sz), Image.LANCZOS), (x, (260 - sz) // 2), circ.resize((sz, sz), Image.LANCZOS))
    x += sz + 30
prev.save(f"{OUT}/pfp_preview.png")

# ---------------- banner (safe area for all devices: 1546x423, centred)
BW_, BH_ = 2560, 1440
ban = green_field(BW_, BH_, seed=8)
dark = Image.new("RGBA", (BW_, BH_), (4, 16, 8, 90))
ban.alpha_composite(dark)
cx, cy = BW_ // 2, BH_ // 2
s3.paste_ball(ban, cx - 610, cy + 5, 140, 3, shadow=(cx - 575, cy + 145, 130))
b = badge("?!", 64, 18)
s3._paste(ban, b, cx - 575, cy - 200)
title = ms.big_text("GOLF, ACTUALLY", 120, (255, 255, 255), stroke=7)
s3._paste(ban, title, cx - 445, cy - 140)
tag = ms.text_layer((("Golf facts that sound fake. ", (255, 255, 255)), ("All true.", ACC)), ms.XBOLD, 54)
s3._paste(ban, tag, cx - 445 + 14, cy + 25)
sub = ms.text_layer((("New shorts every day", ms.T["grey"]),), ms.SEMI, 44)
s3._paste(ban, sub, cx - 445 + 14, cy + 100)
ban.convert("RGB").save(f"{OUT}/Golf Actually - channel banner.png")

# banner preview with safe-area guide (for checking only)
g = ban.copy(); d = ImageDraw.Draw(g)
d.rectangle([cx - 773, cy - 211, cx + 773, cy + 211], outline=(255, 0, 0, 255), width=6)
g.convert("RGB").resize((1280, 720)).save(f"{OUT}/banner_guide.png")
print("ok")
