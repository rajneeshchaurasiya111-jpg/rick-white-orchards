"""Generate painted 2D world signs, sack stencils, spray labels & build rig parts for 04-white-orchards.
Runs outside Blender before baking:
    python -I wo_assets.py
"""
import os
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "tex")
os.makedirs(TEX, exist_ok=True)


def _font(size, bold=True):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/system/fonts/Roboto-Bold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _centered(draw, box, text, font, fill="#1a1410"):
    x0, y0, x1, y1 = box
    bb = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=10)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    draw.multiline_text(((x0 + x1 - w) / 2, (y0 + y1 - h) / 2), text, font=font, fill=fill, align="center", spacing=10)


def make_orchard_sign():
    im = Image.new("RGBA", (1024, 380), (236, 224, 196, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([14, 14, 1010, 366], outline="#1b1510", width=12)
    d.rectangle([30, 30, 994, 350], outline="#7a5430", width=5)
    _centered(d, (40, 38, 984, 215), "APPLE GROVE", _font(86), "#8a221c")
    _centered(d, (40, 215, 984, 340), "FRESH HARVEST", _font(54), "#1f5a2a")
    im.save(os.path.join(TEX, "orchard_sign.png"))


def make_kaolin_sack():
    im = Image.new("RGBA", (768, 768), (242, 240, 234, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([28, 28, 740, 740], outline="#24201c", width=12)
    d.rectangle([62, 160, 706, 610], fill="#f8f7f2", outline="#285888", width=10)
    _centered(d, (70, 180, 698, 410), "POTTERY\nCLAY", _font(96), "#1e3a5c")
    _centered(d, (70, 430, 698, 590), "KAOLIN POWDER", _font(48), "#6e2820")
    im.save(os.path.join(TEX, "kaolin_bag.png"))


def make_spray_label():
    im = Image.new("RGBA", (640, 480), (222, 198, 128, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([16, 16, 624, 464], outline="#1b1410", width=12)
    d.rectangle([40, 40, 600, 175], fill="#a82020", outline="#1b1410", width=8)
    _centered(d, (40, 40, 600, 175), "SPRAY", _font(88), "#f8f4e8")
    _centered(d, (40, 200, 600, 420), "HARSH BUG\nCHEMICAL", _font(56), "#1b1410")
    im.save(os.path.join(TEX, "spray_label.png"))


def make_crate_sign():
    im = Image.new("RGBA", (720, 260), (156, 108, 62, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([12, 12, 708, 248], outline="#1b1410", width=10)
    _centered(d, (20, 20, 700, 240), "CRISP APPLES", _font(74), "#f8edd4")
    im.save(os.path.join(TEX, "crate_sign.png"))


def build_parts():
    toonparts = os.path.join(HERE, "rig", "toonparts.py")
    roles = ["wfarmer", "orch_n1", "orch_n2", "orch_g3"]
    subprocess.run([sys.executable, "-I", toonparts, "parts"] + roles, check=True)


if __name__ == "__main__":
    make_orchard_sign()
    make_kaolin_sack()
    make_spray_label()
    make_crate_sign()
    build_parts()
    print("wo_assets DONE ->", TEX, flush=True)
