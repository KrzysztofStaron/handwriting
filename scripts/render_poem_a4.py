"""Render an animated MP4 of the model writing a poem onto an A4 sheet on an oak desk."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from serve.model_np import NumpyHandwritingModel
from training.rl import TrocrScorer, cer, strokes_to_image

POEM_LINES = [
    "The brain is wider than the sky,",
    "For, put them side by side,",
    "The one the other will include",
    "With ease, and you beside.",
    "The brain is deeper than the sea,",
    "For, hold them, blue to blue,",
    "The one the other will absorb,",
    "As sponges, buckets do.",
    "The brain is just the weight of God,",
    "For, lift them, pound for pound,",
    "And they will differ, if they do,",
    "As syllable from sound.",
]
AUTHOR_LINE = "- Emily Dickinson"


def sample_line_np(model, text, stoi, temperature, seed):
    u, v = len(text), len(stoi)
    c = np.zeros((u, v), np.float32)
    c[np.arange(u), [stoi[ch] for ch in text]] = 1.0
    pts = list(model.sample_iter(c, np.ones(u, np.float32), temperature=temperature, rng=np.random.default_rng(seed)))
    return np.array([[p[0], p[1], p[2]] for p in pts], dtype=np.float32)


def line_tilt(seq, std):
    xs, ys = np.cumsum(seq[:, 0] * std), np.cumsum(seq[:, 1] * std)
    h = max(float(np.percentile(ys, 90) - np.percentile(ys, 10)), 1.0)
    return abs(float(np.median(ys[xs >= np.percentile(xs, 75)])) - float(np.median(ys[xs <= np.percentile(xs, 25)]))) / h


def curate_poem(cache_path: Path, candidates: int = 8):
    os.environ["HF_HUB_OFFLINE"] = "1"
    stoi = json.loads(Path("stoi.json").read_text())
    std = float(json.loads(Path("std.json").read_text())["std"])
    model = NumpyHandwritingModel.from_npz("weights.npz")
    scorer = TrocrScorer("cpu")
    all_lines = POEM_LINES + [AUTHOR_LINE]
    temps = [0.22, 0.25, 0.28, 0.30, 0.32, 0.35, 0.26, 0.30]
    chosen, hyps_out, cers_out = [], [], []
    for li, text in enumerate(all_lines):
        seqs = [sample_line_np(model, text, stoi, temps[k % len(temps)], 1000 + li * 100 + k * 7) for k in range(candidates)]
        hyps = [h.strip() for h in scorer.read([strokes_to_image(s, std) for s in seqs])]
        bi = min(range(len(seqs)), key=lambda k: cer(text, hyps[k]) + 0.08 * line_tilt(seqs[k], std))
        chosen.append(seqs[bi]); hyps_out.append(hyps[bi]); cers_out.append(cer(text, hyps[bi]))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    obj = np.empty(len(chosen), dtype=object)
    for i, s in enumerate(chosen): obj[i] = s
    np.savez(cache_path, seqs=obj, lines=np.array(all_lines, dtype=object),
             hyps=np.array(hyps_out, dtype=object), cers=np.array(cers_out, dtype=np.float32), std=np.float32(std))


def make_a4_desk_background(W: int = 1080, H: int = 1440):
    rng = np.random.default_rng(2026)
    yg, xg = np.mgrid[0:H, 0:W].astype(np.float32)
    wave = 14.0 * np.sin(xg * 0.0045 + 0.7) + 6.0 * np.sin(xg * 0.011 + yg * 0.003)
    noise = np.repeat(np.repeat(rng.normal(0, 1.0, (H // 2, W // 2)).astype(np.float32), 2, 0), 2, 1)
    grain = 0.55 * (np.sin((yg + wave) * 0.22) * 0.5 + 0.5) + 0.30 * (np.sin((yg * 0.55 + wave * 0.8) * 0.48) * 0.5 + 0.5) + 0.08 * noise
    r, g, b = 166.0 + 26.0 * grain, 126.0 + 21.0 * grain, 88.0 + 15.0 * grain
    for py in range(260, H, 290):
        seam = np.exp(-((yg - py) ** 2) / 3.5)
        r -= 28.0 * seam; g -= 22.0 * seam; b -= 16.0 * seam
        sh = float(rng.uniform(-7.0, 7.0)) * (yg >= py)
        r += sh; g += sh * 0.8; b += sh * 0.6
    light = 1.08 - 0.24 * np.hypot(xg / W - 0.18, yg / H - 0.12)
    img = Image.fromarray(np.stack([r * light, g * light, b * light], -1).clip(0, 255).astype(np.uint8), "RGB")

    pw = int(W * 0.78)
    ph = min(int(round(pw * 297.0 / 210.0)), int(H * 0.86))
    pw = int(round(ph * 210.0 / 297.0))
    px0, py0 = (W - pw) // 2, (H - ph) // 2
    px1, py1 = px0 + pw, py0 + ph

    for box, alpha, rad in [([px0 + 10, py0 + 14, px1 + 16, py1 + 20], 95, 18),
                            ([px0 + 2, py0 + 3, px1 + 4, py1 + 5], 90, 4)]:
        sh_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(sh_img).rectangle(box, fill=(26, 17, 9, alpha))
        img = Image.alpha_composite(img.convert("RGBA"), sh_img.filter(ImageFilter.GaussianBlur(rad))).convert("RGB")

    arr = np.asarray(img, dtype=np.float32)
    py_g, px_g = np.mgrid[0:ph, 0:pw].astype(np.float32)
    fiber = rng.normal(0, 1.8, (ph, pw)).astype(np.float32)
    pl = 1.015 - 0.045 * ((px_g / pw) * 0.6 + (py_g / ph) * 0.4)
    for ch, base in enumerate((250.0, 247.0, 240.0)):
        arr[py0:py1, px0:px1, ch] = (base * pl + fiber).clip(0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGB"), (px0, py0, px1, py1)


def render_video(bg_path: Path, cache_path: Path, out_mp4: Path, preview_png: Path,
                 fps: int = 60, steps_per_frame: int = 5, speed: float = 1.0):
    d = np.load(cache_path, allow_pickle=True)
    seqs, std = list(d["seqs"]), float(d["std"])
    W, H = 1080, 1440
    if bg_path.exists():
        bg = Image.open(bg_path).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        arr = np.asarray(bg, dtype=np.float32)
        paper = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2] > 185) & ((arr.max(2) - arr.min(2)) < 45)
        ys, xs = np.flatnonzero(paper.mean(1) > 0.35), np.flatnonzero(paper.mean(0) > 0.35)
        px0, py0, px1, py1 = (int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])) if len(ys) > H * 0.3 else (int(W * 0.12), int(H * 0.08), int(W * 0.88), int(H * 0.92))
    else:
        bg, (px0, py0, px1, py1) = make_a4_desk_background(W, H)
        bg_path.parent.mkdir(parents=True, exist_ok=True)
        bg.save(bg_path)
    pw, ph = px1 - px0, py1 - py0

    line_polys, max_w = [], 1.0
    for seq in seqs:
        xs, ys, ups = np.cumsum(seq[:, 0] * std), np.cumsum(seq[:, 1] * std), seq[:, 2]
        xs -= xs.min()
        ys = -(ys - (np.polyval(np.polyfit(xs, ys, 1), xs) if len(xs) > 20 and xs.max() > 10 else np.median(ys)))
        max_w = max(max_w, float(xs.max()))
        line_polys.append((xs, ys, ups))

    mx, mt, mb = int(pw * 0.10), int(ph * 0.10), int(ph * 0.09)
    has_author = len(line_polys) > len(POEM_LINES)
    step_y = (ph - mt - mb) / (15.2 if has_author else 13.0)
    scale = min((pw - 2 * mx) / max_w, (step_y * 0.50) / 14.0)

    screen_lines, cur_y = [], py0 + mt + step_y * 0.5
    stanza_breaks = {4, 8}
    for li, (xs, ys, ups) in enumerate(line_polys):
        if li in stanza_breaks: cur_y += step_y * 0.70
        elif has_author and li == len(POEM_LINES): cur_y += step_y * 0.85
        x0 = max(px0 + mx, px1 - mx - float(xs.max()) * scale - pw * 0.04) if (has_author and li == len(POEM_LINES)) else px0 + mx
        screen_lines.append((x0 + xs * scale, cur_y + ys * scale, ups))
        cur_y += step_y

    SS, INK = 2, (22, 30, 52)
    sw, dr = max(3, int(round(2.4 * SS))), max(1, int(round(1.2 * SS)))
    ink = Image.new("RGB", (W * SS, H * SS), (255, 255, 255))
    draw = ImageDraw.Draw(ink)
    bg_arr = np.asarray(bg, dtype=np.float32) / 255.0

    def frame(pen=None):
        out = (bg_arr * (np.asarray(ink.resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0) * 255.0).clip(0, 255).astype(np.uint8)
        if pen is None:
            return out.tobytes()
        im = Image.fromarray(out)
        ImageDraw.Draw(im).ellipse((pen[0] - 4, pen[1] - 4, pen[0] + 4, pen[1] + 4), fill=(180, 95, 65))
        return im.tobytes()

    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    eff = max(1, int(round(steps_per_frame * speed)))
    blank = frame()
    for _ in range(max(1, int(round((0.6 / speed) * fps)))): proc.stdin.write(blank)
    for li, (sx, sy, ups) in enumerate(screen_lines):
        for i in range(0, len(sx), eff):
            end = min(i + eff, len(sx))
            for k in range(i, end):
                if k > 0 and ups[k - 1] < 0.5:
                    draw.line([(sx[k - 1] * SS, sy[k - 1] * SS), (sx[k] * SS, sy[k] * SS)], fill=INK, width=sw)
                    draw.ellipse((sx[k] * SS - dr, sy[k] * SS - dr, sx[k] * SS + dr, sy[k] * SS + dr), fill=INK)
            proc.stdin.write(frame((float(sx[end - 1]), float(sy[end - 1]))))
        fb = frame()
        for _ in range(max(1, int(round(((0.55 if (li + 1) in stanza_breaks else 0.25) / speed) * fps)))): proc.stdin.write(fb)
    final = frame()
    Image.frombytes("RGB", (W, H), final).save(preview_png)
    for _ in range(int(round(max(1.5, 3.0 / speed) * fps))): proc.stdin.write(final)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(proc.stderr.read().decode(errors="ignore")[-800:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curate", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--cache", default="data/poem_strokes.npz")
    ap.add_argument("--bg", default="/Users/krzysztofstaron/.gemini/antigravity/brain/2b912c18-d491-4f12-8126-a17496f897cb/a4_desk_bg.png")
    ap.add_argument("--out", default="poem_a4.mp4")
    ap.add_argument("--preview", default="/Users/krzysztofstaron/.gemini/antigravity/brain/2b912c18-d491-4f12-8126-a17496f897cb/poem_a4_final.png")
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--steps-per-frame", type=int, default=5)
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()
    if args.curate: curate_poem(Path(args.cache), args.candidates)
    if args.render: render_video(Path(args.bg), Path(args.cache), Path(args.out), Path(args.preview), args.fps, args.steps_per_frame, args.speed)


if __name__ == "__main__":
    main()
