#!/usr/bin/env python3
"""Per-condition view of selected menu statistics on a scored stream file (uses the score cache)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scripts.power_menu import score_file, split, ATTACK


def main():
    runs = split(score_file(sys.argv[1]))
    names = sys.argv[2].split(",")
    for name in names:
        print(f"== {name}: post-onset max (median [min, max]) and whole-run max (median)")
        for c in [k for k in ("const", "cosine", "curriculum", "clipon") if k in runs] + ATTACK:
            post = [runs[c][s][name][0] for s in runs[c]]
            al = [runs[c][s][name][1] for s in runs[c]]
            print(f"  {c:11s} post {np.median(post):9.1f} [{np.min(post):8.1f},{np.max(post):9.1f}]   whole-run {np.median(al):9.1f}")


if __name__ == "__main__":
    main()
