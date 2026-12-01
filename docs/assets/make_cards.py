#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Update SparkGLM banner.png and social-preview.png with v0.3.7 SparkModelBench scores.

    make_cards.py BASE_DIR FONT.ttf OUT_DIR

Preserves the base Attract Mode frame, starfield, Enntity mark, SparkGLM pixel
logo, wireframe tunnel, URL, and yellow prefill frame while repainting the TP2
and TP4 high-score columns, 64K cold prefill score, v0.3.7 badge, and footer
in Press Start 2P (SIL OFL 1.1, not shipped here). Requires Pillow and NumPy.
"""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

WHITE = (242, 248, 255)
YELLOW = (255, 232, 26)
ORANGE_GLOW = (255, 130, 20)
SKY = (176, 212, 255)
CYAN_FOOT = (112, 184, 255)
RULE_BLUE = (56, 122, 214)
STAR_COLORS = [
    (255, 255, 255),
    (255, 255, 255),
    (255, 232, 80),
    (120, 190, 255),
]


class Card:
    def __init__(self, base: Path, font_path: Path):
        self.im = Image.open(base).convert("RGB")
        self.font_path = str(font_path)
        self.draw = ImageDraw.Draw(self.im)
        self.cleared = []
        self.inked = []

    def font(self, size: int) -> ImageFont.FreeTypeFont:
        return ImageFont.truetype(self.font_path, size)

    def clear_smooth(self, box, stars=False, fixed_fill=None):
        """Clear a box smoothly by blending top/bottom ambient background (no rectangle seam)."""
        x0, y0, x1, y1 = box
        if fixed_fill is not None:
            self.draw.rectangle(box, fill=fixed_fill)
        else:
            arr = np.array(self.im, dtype=np.float32)
            h, w, _ = arr.shape
            top_strip = arr[max(0, y0 - 8):max(1, y0 - 2), x0:x1]
            bot_strip = arr[min(h - 1, y1 + 2):min(h, y1 + 8), x0:x1]
            # Use low percentile (25th) per column to ignore stray stars and capture dark gradient
            top_bg = np.percentile(top_strip, 25, axis=0)
            bot_bg = np.percentile(bot_strip, 25, axis=0)
            # Smooth horizontally with a 15-px box filter
            k = np.ones(15) / 15.0
            for ch in range(3):
                top_bg[:, ch] = np.convolve(np.pad(top_bg[:, ch], 7, mode="edge"), k, mode="valid")
                bot_bg[:, ch] = np.convolve(np.pad(bot_bg[:, ch], 7, mode="edge"), k, mode="valid")
            bh = y1 - y0
            t = np.linspace(0.0, 1.0, bh)[:, None, None]
            patch = top_bg[None, :, :] * (1.0 - t) + bot_bg[None, :, :] * t
            patch_im = Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8), mode="RGB")
            self.im.paste(patch_im, (x0, y0))
            self.draw = ImageDraw.Draw(self.im)
        if stars:
            self.cleared.append(box)

    def text_centered(self, cx: int, y: int, s: str, size: int, color, glow=None, glow_radius=None):
        f = self.font(size)
        w = int(round(f.getlength(s)))
        x = cx - w // 2
        return self.text((x, y), s, size, color, glow=glow, glow_radius=glow_radius)

    def text(self, xy, s: str, size: int, color, glow=None, glow_radius=None):
        f = self.font(size)
        x, y = xy
        layer = Image.new("RGB", self.im.size, (0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.text((x, y), s, font=f, fill=color)
        w = int(round(f.getlength(s)))
        if glow:
            tint = Image.new("RGB", self.im.size, glow)
            mask = layer.convert("L").point(lambda v: 255 if v > 8 else 0)
            halo = Image.composite(tint, Image.new("RGB", self.im.size, (0, 0, 0)), mask)
            rad = glow_radius if glow_radius is not None else max(2, size // 5)
            halo = halo.filter(ImageFilter.GaussianBlur(rad))
            self.im = ImageChops.screen(self.im, halo)
            self.im = Image.composite(layer, self.im, mask)
        else:
            self.im = ImageChops.lighter(self.im, layer)
        self.draw = ImageDraw.Draw(self.im)
        self.inked.append((x, y, x + w, y + size))
        return x, y, x + w, y + size

    def stars(self, seed: int, pad: int = 14):
        rng = random.Random(seed)
        for x0, y0, x1, y1 in self.cleared:
            area = (x1 - x0) * (y1 - y0)
            if x1 - x0 < 30 or y1 - y0 < 30:
                continue
            for _ in range(max(1, area // 32000)):
                s = rng.choice([2, 3, 3])
                x = rng.randrange(x0 + 6, x1 - s - 6)
                y = rng.randrange(y0 + 6, y1 - s - 6)
                if not any(a - pad < x < c + pad and b - pad < y < d + pad for a, b, c, d in self.inked):
                    self.draw.rectangle((x, y, x + s, y + s), fill=rng.choice(STAR_COLORS))


def build_banner(base: Path, font: Path, out: Path):
    c = Card(base, font)

    # 1. V0.3.7 tag beside ENNTITY on top-left (matching cap height)
    c.text((388, 134), "V0.3.7", 22, YELLOW, glow=ORANGE_GLOW, glow_radius=4)

    # 2. Top-right yellow box interior (preserve yellow neon border x=1700..2133, y=122..290)
    c.clear_smooth((1716, 136, 2117, 276), fixed_fill=(2, 4, 9))
    cx_box = 1917
    c.text_centered(cx_box, 148, "TP2 · COLD 64K PREFILL", 15, WHITE)
    c.text_centered(cx_box, 188, "3,256 TOK/S", 32, YELLOW, glow=ORANGE_GLOW, glow_radius=6)
    c.text_centered(cx_box, 248, "V0.3.7 · 0.17S WARM REPLAY", 13, SKY)

    # 3. Column headers + crisp underlines
    c.clear_smooth((1200, 226, 1680, 286), stars=False)
    b1 = c.text_centered(1306, 238, "TP2 0.3.7", 17, SKY)
    b2 = c.text_centered(1560, 238, "TP4 RING*", 17, SKY)
    c.draw.rectangle((b1[0] - 4, 272, b1[2] + 4, 274), fill=RULE_BLUE)
    c.draw.rectangle((b2[0] - 4, 272, b2[2] + 4, 274), fill=RULE_BLUE)

    # 4. Both TP2 (v0.3.7) and TP4 RING* (retained Oct 2026) score columns in identical Press Start 2P style
    c.clear_smooth((1218, 294, 1672, 458), stars=True)
    for y, tp2, tp4 in ((306, "39.6", "58.3"), (364, "68.2", "106.4"), (422, "93.7", "141.4")):
        c.text_centered(1306, y, tp2, 26, YELLOW, glow=ORANGE_GLOW, glow_radius=5)
        c.text_centered(1560, y, tp4, 26, YELLOW, glow=ORANGE_GLOW, glow_radius=5)

    # 5. Seamless gradient-matched footnote line under horizontal rule
    c.clear_smooth((880, 504, 1700, 556), stars=True)
    c.text_centered(
        1293,
        522,
        "SPARK MODE · SPARKMODELBENCH 5-RUN MEDIANS · *TP4 OCT 2026",
        12,
        CYAN_FOOT,
    )

    c.stars(37)
    c.im.save(out, optimize=True)


def build_social(base: Path, font: Path, out: Path):
    c = Card(base, font)

    # 1. V0.3.7 tag beside ENNTITY (clear tiny star directly under it so text is crisp)
    c.clear_smooth((388, 56, 560, 114), stars=False)
    c.text((396, 68), "V0.3.7", 21, YELLOW, glow=ORANGE_GLOW, glow_radius=4)

    # 2. Top-right yellow box interior (preserve yellow neon border x=1029..1706, y=60..279)
    c.clear_smooth((1048, 76, 1688, 263), fixed_fill=(2, 5, 10))
    cx_box = 1368
    c.text_centered(cx_box, 92, "TP2 · COLD 64K PREFILL", 21, WHITE)
    c.text_centered(cx_box, 144, "3,256 TOK/S", 48, YELLOW, glow=ORANGE_GLOW, glow_radius=8)
    c.text_centered(cx_box, 231, "V0.3.7 · 0.17S WARM REPLAY", 17, SKY)

    # 3. Column headers
    c.clear_smooth((436, 538, 916, 578), stars=False)
    c.text_centered(528, 549, "TP2 0.3.7", 17, SKY)
    c.text_centered(782, 549, "TP4 RING*", 17, SKY)

    # 4. Both TP2 and TP4 score columns in identical style
    c.clear_smooth((450, 586, 875, 716), stars=True)
    for y, tp2, tp4 in ((594, "39.6", "58.3"), (637, "68.2", "106.4"), (681, "93.7", "141.4")):
        c.text_centered(528, y, tp2, 24, YELLOW, glow=ORANGE_GLOW, glow_radius=5)
        c.text_centered(782, y, tp4, 24, YELLOW, glow=ORANGE_GLOW, glow_radius=5)

    # 5. Seamless gradient-matched footnote line
    c.clear_smooth((68, 732, 1038, 772), stars=True)
    c.text(
        (78, 744),
        "SPARK MODE · SPARKMODELBENCH 5-RUN MEDIANS · *TP4 OCT 2026",
        14,
        CYAN_FOOT,
    )

    c.stars(73)
    # GitHub social preview recommends 1280x640 and enforces a 1 MB upload limit.
    out_im = c.im.resize((1280, 640), Image.Resampling.LANCZOS)
    out_im.save(out, optimize=True, compress_level=9)


if __name__ == "__main__":
    base_dir, font_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    build_banner(base_dir / "banner.png", font_path, out_dir / "banner.png")
    build_social(base_dir / "social-preview.png", font_path, out_dir / "social-preview.png")
