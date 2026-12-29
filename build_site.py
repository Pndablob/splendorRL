"""Build the static website in docs/, ready for GitHub Pages.

    python build_site.py                      # with the four included networks
    python build_site.py wide2p_15 wide2p_21        # with other networks
    python build_site.py --home /games/       # adds an "All games" link to that address
    python -m http.server -d docs             # try it at http://localhost:8000

The first network listed for each game length is the site's default. Training is
not part of the site; everything else runs in the visitor's browser.
"""
import argparse
import base64
import hashlib
import html
import json
import os
import sys

import cv2

import stats
from agent import *

DOCS = os.path.join(stats.HERE, "docs")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", nargs="*", help="networks to include")
    ap.add_argument("--home", help="address of the page that lists your games")
    args = ap.parse_args()
    names = args.weights or ["wide2p_15", "wide2p_21", "splendor2p_15", "splendor2p_21"]
    folder = os.path.join(DOCS, "weights")
    os.makedirs(folder, exist_ok=True)
    nets = [(os.path.basename(weights_path(n)), ValueNet.load(n)) for n in names]
    for f in os.listdir(folder):
        if f.endswith(".bin"):
            os.remove(os.path.join(folder, f))
    listed = []
    for name, net in nets:
        file = name[:-4].replace(" ", "_") + ".bin"
        with open(os.path.join(folder, file), "wb") as f:
            for p in net.p:
                f.write(p.astype("<f4").tobytes())
        listed.append({"name": name, "goal": net.goal, "file": "weights/" + file,
                       "shapes": [list(p.shape) for p in net.p]})
        print(f"{name[:-4]}: games to {net.goal}, {sum(p.size for p in net.p) * 4 / 1024:.0f} KB")

    digits = cv2.imread(os.path.join(stats.HERE, "digits.png"), cv2.IMREAD_GRAYSCALE)
    data = {"cost": COST.tolist(), "points": POINTS.tolist(), "color": COLOR.tolist(),
            "tier": TIER.tolist(), "noble": NOBLE.tolist(), "weights": listed,
            "rows": stats.ROWS, "percent": sorted(stats.PERCENT), "advice": stats.ADVICE,
            "usual": {g: u for g in GOALS if (u := stats.load_usual(g))},
            "digits": {"width": digits.shape[1], "pixels": base64.b64encode(digits.tobytes()).decode()}}
    with open(os.path.join(DOCS, "data.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))

    with open(os.path.join(stats.HERE, "gui.html"), encoding="utf-8") as f:
        page = f.read()
    if args.home:
        page = page.replace("<header>\n", '<header>\n  <a class="home" href="'
                            + html.escape(args.home) + '">All games</a>\n', 1)
    # a new version number makes browsers fetch changed files instead of cached ones
    h = hashlib.sha256(page.encode())
    for root, _, files in sorted(os.walk(DOCS)):
        for name in sorted(files):
            if name.endswith((".js", ".json", ".bin")):
                with open(os.path.join(root, name), "rb") as f:
                    h.update(f.read())
    tag = f'<script>const SITE={{version:"{h.hexdigest()[:10]}"}};</script>\n'
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(page.replace("<script>", tag + "<script>", 1))
    open(os.path.join(DOCS, ".nojekyll"), "w").close()       # serve files exactly as they are
    print("Built docs/. Commit and push it to update the site.")


if __name__ == "__main__":
    main()
