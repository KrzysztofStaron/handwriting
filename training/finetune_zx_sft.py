"""Rejection-sampled native SFT to teach `extended-hf` clean uppercase Z and X
without degrading its RLHF handwriting aesthetic.

Usage:
    HF_HUB_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl .venv/bin/python -m training.finetune_zx_sft
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from training.generate import sample
from training.model import HandwritingModel, sequence_loss
from training.rl import TrocrScorer, cer, strokes_to_image

BROKEN_CHARS = set("ZXQz78+/#")

TRAIN_ZX_PROMPTS = [
    "Zebra", "Zoo", "Zero", "Zone", "Zigzag", "Zinc", "Zest", "Zenith",
    "Zurich", "Zeus", "Zelda", "Zoom", "Zambia", "Zodiac", "Zombie", "Zipper",
    "Zebra run", "Zoo day", "Zero one", "Zone two", "Zigzag line", "Zinc box",
    "Zurich train", "Zeus storm", "Zoom out", "Zest lemon",
    "The Zoo", "A Zebra", "In Zurich", "Big Zero", "New Zone", "Old Zeus",
    "At the Zoo", "Red Zebra", "Cold Zero", "Fast Zoom", "Wild Zebra",
    "Go to Zoo", "See Zebra", "From Zurich", "Near Zone", "Count Zero",
    "Xylophone", "Xray", "Xenon", "Xavier", "Xerox", "Xmas",
    "An Xray", "Play Xylophone", "Old Xerox", "Dear Xavier", "Pure Xenon",
    "Xray scan", "Xenon gas", "Xerox copy",
]

HELDOUT_ZX_PROMPTS = [
    "Zebra Zoo Zigzag Zero", "Zanzibar", "Zany", "The Zurich Zoo",
    "Zero to Zenith", "Xylophone", "Xray vision", "Mr. Xavier",
]

HELDOUT_NORMAL_PROMPTS = [
    "The quick brown fox jumps over a lazy dog.",
    "Romeo, wherefore art thou Romeo?",
    "Pack my box with five dozen liquor jugs.",
    "the old man", "good morning everyone",
]


class StrokePairDataset(Dataset):
    def __init__(self, items: list[tuple[np.ndarray, str]], stoi: dict[str, int], max_len: int = 750):
        self.seqs, self.texts = [], []
        for s, text in items:
            s = np.asarray(s, dtype=np.float32)
            idx = [stoi[c] for c in text if c in stoi]
            if len(idx) < 2 or len(s) < 4:
                continue
            if len(s) > max_len:
                idx = idx[:max(1, round(len(idx) * max_len / len(s)))]
                s = s[:max_len]
            self.seqs.append(torch.from_numpy(s))
            self.texts.append(torch.tensor(idx, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, i: int):
        s = self.seqs[i]
        return torch.cat([torch.zeros(1, 3), s[:-1]], dim=0), s, self.texts[i]


def collate_batch(batch, vocab_size: int):
    B = len(batch)
    T = max(x.shape[0] for x, _, _ in batch)
    U = max(c.shape[0] for _, _, c in batch)
    x_pad, y_pad = torch.zeros(B, T, 3), torch.zeros(B, T, 3)
    mask, c_pad, c_mask = torch.zeros(B, T), torch.zeros(B, U, vocab_size), torch.zeros(B, U)
    for i, (x, y, c) in enumerate(batch):
        t, u = x.shape[0], c.shape[0]
        x_pad[i, :t], y_pad[i, :t], mask[i, :t] = x, y, 1.0
        c_pad[i, torch.arange(u), c] = 1.0
        c_mask[i, :u] = 1.0
    return x_pad, y_pad, mask, c_pad, c_mask


def generate_self_replay(init_ckpt: str, stoi: dict[str, int], n_samples: int,
                         cache_path: Path, seed: int = 123) -> list[tuple[np.ndarray, str]]:
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        if len(d["seqs"]) >= n_samples:
            return list(zip(d["seqs"][:n_samples], d["texts"][:n_samples]))
    rng = random.Random(seed)
    sents = [s.strip() for s in open("data/sentences.txt")
             if 12 <= len(s.strip()) <= 44 and all(ch in stoi and ch not in BROKEN_CHARS for ch in s.strip())]
    rng.shuffle(sents)
    model = HandwritingModel(vocab_size=len(stoi))
    model.load_state_dict(torch.load(init_ckpt, map_location="cpu", weights_only=True))
    model.eval()
    model.window_sharpen = 2.0
    items = []
    for text in sents:
        if len(items) >= n_samples:
            break
        seq, _ = sample(model, text, stoi, "cpu", temperature=rng.uniform(0.22, 0.38))
        if 10 * len(text) <= len(seq) < 400 + 50 * len(text):
            items.append((seq.detach().cpu().numpy().astype(np.float32), text))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    obj = np.empty(len(items), dtype=object)
    for i, (s, _) in enumerate(items):
        obj[i] = s
    np.savez(cache_path, seqs=obj, texts=np.array([t for _, t in items], dtype=object))
    return items


def warm_init_zx(sd: dict[str, torch.Tensor], stoi: dict[str, int], hidden: int = 400):
    out = {k: v.clone() for k, v in sd.items()}
    for dst, src in [("Z", "z"), ("X", "x")]:
        if dst in stoi and src in stoi:
            di, si = stoi[dst], stoi[src]
            out["lstm1.weight_ih"][:, 3 + di] = out["lstm1.weight_ih"][:, 3 + si]
            out["lstm2.weight_ih_l0"][:, 3 + hidden + di] = out["lstm2.weight_ih_l0"][:, 3 + hidden + si]
            out["lstm3.weight_ih_l0"][:, 3 + hidden + di] = out["lstm3.weight_ih_l0"][:, 3 + hidden + si]
    return out


def collect_verified_demos(model, scorer, stoi, std, prompts, draws_per_prompt, cache_path, seed=42):
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        demos = list(zip(d["seqs"], d["texts"]))
        if len(demos) >= 40:
            return demos
    rng = random.Random(seed)
    model.eval()
    model.window_sharpen = 2.0
    demos = []
    for text in prompts:
        seqs, imgs = [], []
        for _ in range(draws_per_prompt):
            seq, _ = sample(model, text, stoi, "cpu", temperature=rng.uniform(0.32, 0.62))
            if 8 * len(text) <= len(seq) < 400 + 50 * len(text):
                s_np = seq.detach().cpu().numpy().astype(np.float32)
                seqs.append(s_np)
                imgs.append(strokes_to_image(s_np, std))
        for s_np, hyp in zip(seqs, scorer.read(imgs) if imgs else []):
            h = hyp.strip()
            wants_Z, wants_X = "Z" in text, "X" in text
            if (not wants_Z or "z" in h.lower()) and (not wants_X or "x" in h.lower()) and cer(text.lower(), h.lower()) <= 0.12:
                demos.append((s_np, text))
                if (not wants_Z or "Z" in h) and (not wants_X or "X" in h):
                    demos.append((s_np, text))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    obj = np.empty(len(demos), dtype=object)
    for i, (s, _) in enumerate(demos):
        obj[i] = s
    np.savez(cache_path, seqs=obj, texts=np.array([t for _, t in demos], dtype=object))
    return demos


def eval_trocr(model, scorer, stoi, std, prompts, seeds=(1, 2, 3)):
    model.eval()
    model.window_sharpen = 2.0
    cers = []
    for text in prompts:
        imgs = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            seq, _ = sample(model, text, stoi, "cpu", temperature=0.3)
            imgs.append(strokes_to_image(seq.detach().cpu().numpy(), std))
        cers.extend(cer(text, h.strip()) for h in scorer.read(imgs))
    return float(np.mean(cers)) if cers else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="models/named/extended-hf.pth")
    ap.add_argument("--save", default="models/named/extended-hf-zx.pth")
    ap.add_argument("--demo-cache", default="data/zx_verified_demos.npz")
    ap.add_argument("--replay-cache", default="data/extended_hf_replay.npz")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--anchor", type=float, default=1e-3)
    ap.add_argument("--no-warm-init", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    stoi = json.loads(Path("stoi.json").read_text())
    std = float(np.load("data/dataset.npz", allow_pickle=True)["std"])
    scorer = TrocrScorer("cpu")

    base_sd = torch.load(args.init, map_location="cpu", weights_only=True)
    model = HandwritingModel(vocab_size=len(stoi))
    warm_sd = base_sd if args.no_warm_init else warm_init_zx(base_sd, stoi, hidden=model.hidden_size)
    model.load_state_dict(warm_sd)

    demos = collect_verified_demos(model, scorer, stoi, std, TRAIN_ZX_PROMPTS, args.draws, Path(args.demo_cache), args.seed)
    replay = generate_self_replay(args.init, stoi, 300, Path(args.replay_cache), args.seed + 1)

    model.load_state_dict(warm_sd)
    model.window_sharpen = 2.0
    for p in model.window_fc.parameters():
        p.requires_grad_(False)

    init_params = {k: v.detach().clone() for k, v in model.named_parameters()}
    free_ids = [stoi[ch] for ch in ("Z", "X") if ch in stoi]
    anchor_masks = {}
    for name, p in model.named_parameters():
        m = torch.ones_like(p)
        if name == "lstm1.weight_ih":
            for cid in free_ids:
                m[:, 3 + cid] = 0.0
        elif name in ("lstm2.weight_ih_l0", "lstm3.weight_ih_l0"):
            for cid in free_ids:
                m[:, 3 + model.hidden_size + cid] = 0.0
        anchor_masks[name] = m

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr_min)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_items = replay + [rng.choice(demos) for _ in range(250)]
        rng.shuffle(ep_items)
        loader = DataLoader(StrokePairDataset(ep_items, stoi), batch_size=args.batch_size,
                            shuffle=True, collate_fn=lambda b: collate_batch(b, len(stoi)))
        model.train()
        tot, n = 0.0, 0
        for x, y, mask, c, c_mask in loader:
            out, _, _, _ = model(x, c, c_mask)
            nll = sequence_loss(out, y, mask)
            l2 = sum(((p - init_params[k]).pow(2) * anchor_masks[k]).sum()
                     for k, p in model.named_parameters() if p.requires_grad)
            opt.zero_grad(set_to_none=True)
            (nll + args.anchor * l2).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            tot += nll.item()
            n += 1
        sched.step()
        print(f"Epoch {epoch}/{args.epochs} avg_nll={tot/n:.4f} lr={sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)", flush=True)

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.save)
    zx_cer = eval_trocr(model, scorer, stoi, std, HELDOUT_ZX_PROMPTS)
    norm_cer = eval_trocr(model, scorer, stoi, std, HELDOUT_NORMAL_PROMPTS)
    print(f"Saved {args.save} | heldout Z/X CER={zx_cer:.3f} | normal CER={norm_cer:.3f}", flush=True)


if __name__ == "__main__":
    main()
