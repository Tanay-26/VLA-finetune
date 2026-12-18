"""Render one demonstration as a filmstrip - the quickest way to see what the
policy sees.

    python scripts/render_episode.py --seed 3 --out docs/screenshots/episode-filmstrip.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from vla.envs.pickplace import PickPlaceEnv, rollout_expert


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--out", default="docs/screenshots/episode-filmstrip.png")
    args = parser.parse_args()

    env = PickPlaceEnv(image_size=args.image_size)
    images, _, actions, success, task = rollout_expert(env, args.seed)
    picks = np.linspace(0, len(images) - 1, args.frames).astype(int)
    size = args.image_size * args.scale
    strip = np.concatenate(
        [
            np.asarray(
                Image.fromarray(images[i]).resize((size, size), Image.NEAREST),
                dtype=np.uint8,
            )
            for i in picks
        ],
        axis=1,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(out)
    print(f'"{task.instruction}" - {len(actions)} steps, success={success}')
    print(f"wrote {out} ({strip.shape[1]}x{strip.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
