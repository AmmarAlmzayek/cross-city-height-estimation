"""Write the E3 few-shot draws: n tiles sampled from a target's local-train half.

For each target in TARGETS, n in SIZES and draw d in 0..DRAWS-1, a random
sample (without replacement, seed = 1000*d + n, fixed) of n tile names from
configs/splits/<City>_train.txt is written to
configs/splits/fewshot/<City>_n<n>_d<d>.txt. The draws for n=10 and n=25 are
independent. Test halves are untouched, so the 256 m buffer still holds.

Usage: .venv/bin/python -m src.data.make_fewshot
"""

from __future__ import annotations

import random
from pathlib import Path

from src.data.dataset import read_split

TARGETS = ["NewYork", "Barcelona", "SanDiego"]
SIZES = [10, 25]
DRAWS = 3
S = Path("configs/splits")


def main() -> None:
    out = S / "fewshot"
    out.mkdir(exist_ok=True)
    for city in TARGETS:
        pool = sorted(read_split(S / f"{city}_train.txt"))
        for n in SIZES:
            for d in range(DRAWS):
                pick = sorted(random.Random(1000 * d + n).sample(pool, n))
                (out / f"{city}_n{n}_d{d}.txt").write_text("\n".join(pick) + "\n")
                print(city, n, d, len(pool))


if __name__ == "__main__":
    main()
