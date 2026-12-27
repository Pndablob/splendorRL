"""Read a Splendor board from a screenshot, entirely on this computer.

    python reader.py screenshot.png

Tuned to one online version's artwork: flat colored cards on a wooden table, with
round cost chips. It finds each card, straightens it, and reads the color of the
card and of its chips. That pins down most of the 90 cards; the digits settle the
rest and act as a check.
"""
import os
import sys

import cv2
import numpy as np

from engine import *

CW, CH = 240, 300                                    # size of a straightened card
CHIPS = [(50, 247), (50, 149), (148, 247), (148, 149)]   # filled in this order
CHIP_R, TAN_R = 36, 26                                # ring, and measured tan disc
RGB = np.array([[255, 255, 255], [26, 64, 176], [6, 133, 84], [222, 70, 70], [42, 48, 60]])
GLYPHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "digits.png")
GS = 40                                              # digit template size


def _lab(rgb):
    x = np.uint8(rgb).reshape(1, -1, 3)[..., ::-1]
    return cv2.cvtColor(x, cv2.COLOR_BGR2LAB)[0].astype(np.float32)


PALETTE = _lab(RGB)


def _regions(mask, k):
    """Outlines of the solid regions of a mask, as (center, (w, h), angle, fill)."""
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    out = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if len(c) < 5 or cv2.contourArea(c) < 400:
            continue
        hull = cv2.convexHull(c)
        (x, y), (w, h), a = cv2.minAreaRect(hull)
        if a > 45:                                   # cards are only slightly tilted
            w, h, a = h, w, a - 90
        elif a < -45:
            w, h, a = h, w, a + 90
        out.append(((x, y), (w, h), a, cv2.contourArea(hull) / max(1, w * h)))
    return out


def _straighten(img, center, size, angle, out):
    """Cut out a tilted rectangle and scale it to `out` = (width, height)."""
    m = cv2.getRotationMatrix2D(center, angle, 1)
    m[:, 2] += np.array(size) / 2 - center
    m = np.diag([out[0] / size[0], out[1] / size[1]]) @ m
    return cv2.warpAffine(img, m, out, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def find_cards(img):
    """Return (cards, nobles): lists of (center, size, angle)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
    L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    k = max(3, int(min(img.shape[:2]) / 250) | 1)
    masks = [(L > 130) & (a < -12) & (b > -8),                          # green
             (L > 140) & (a > 11) & (b < 24),                           # red
             (L > 125) & (b < -14),                                     # blue
             (L > 134) & (L < 192) & (abs(a) < 7) & (b > -12) & (b < 9)]  # white and black
    cards = [r for m in masks for r in _regions(m, k)]
    cards = [r for r in cards if 0.66 < r[1][0] / r[1][1] < 0.95 and r[3] > 0.85
             and abs(r[2]) < 15 and r[1][1] > 60]
    if cards:                                        # cards all have the same size
        h = np.array([r[1][1] for r in cards])
        ref = max(h, key=lambda x: (abs(h / x - 1) < 0.1).sum())
        cards = [r for r in cards if abs(r[1][1] / ref - 1) < 0.15]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    frame = cv2.inRange(hsv, (20, 90, 190), (30, 255, 255))
    nobles = [r for r in _regions(frame, max(1, k // 2)) if 0.8 < r[1][0] / r[1][1] < 1.25
              and abs(r[2]) < 15 and r[3] > 0.8
              and (not cards or 0.5 < r[1][1] / ref < 1.05)]
    return [r[:3] for r in cards], [r[:3] for r in nobles]


def _nearest(lab_pixels):
    return np.argmin(((lab_pixels[:, None] - PALETTE) ** 2).sum(2), 1)


def _disc(r0, r1):
    y, x = np.mgrid[-CHIP_R - 4:CHIP_R + 5, -CHIP_R - 4:CHIP_R + 5]
    d = np.hypot(x, y)
    return (d >= r0) & (d < r1)


def _digit_mask(chip):
    """White digit of a chip, cropped to its own outline and scaled to GS x GS."""
    lab = cv2.cvtColor(chip, cv2.COLOR_BGR2LAB).astype(np.float32)
    # the digit is white on tan: it is the least yellow part of the disc
    white = np.clip((lab[..., 0] - 195) / 45, 0, 1) * np.clip((148 - lab[..., 2]) / 12, 0, 1)
    white[~_disc(0, CHIP_R - 10)] = 0
    white[CHIP_R + 10:, CHIP_R + 16:] = 0            # the white chip's triangle icon
    # keep only the shape in the middle, not slivers of a white ring
    count, label = cv2.connectedComponents((white > 0.4).astype(np.uint8))
    middle = np.bincount(label[_disc(0, 14)], minlength=count)
    middle[0] = 0
    white[label != middle.argmax()] = 0
    if not middle.any():
        return None
    ys, xs = np.nonzero(white > 0.5)
    if len(ys) < 15:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop, s = white[y0:y1, x0:x1], (GS - 6) / max(y1 - y0, x1 - x0)
    crop = cv2.resize(crop.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    out = np.zeros((GS, GS), np.float32)
    oy, ox = (GS - crop.shape[0]) // 2, (GS - crop.shape[1]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop[:GS - oy, :GS - ox]
    return cv2.GaussianBlur(out, (5, 5), 0)


_templates = None


def templates():
    """digits.png: one row per digit 1..7, a few examples in each."""
    global _templates
    if _templates is None:
        sheet = cv2.imread(GLYPHS, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        _templates = [(n + 1, sheet[n * GS:n * GS + GS, i:i + GS]) for n in range(7)
                      for i in range(0, sheet.shape[1], GS)
                      if sheet[n * GS:n * GS + GS, i:i + GS].any()]
    return _templates


def _digit_scores(mask):
    """Similarity (0..1) of a digit to each of 1..7."""
    best = np.zeros(8)
    if mask is None:
        return best
    for n, t in templates():
        for deg in (-6, 0, 6):
            r = cv2.warpAffine(mask, cv2.getRotationMatrix2D((GS / 2, GS / 2), deg, 1), (GS, GS))
            pad = cv2.copyMakeBorder(r, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
            best[n] = max(best[n], cv2.matchTemplate(pad, t, cv2.TM_CCOEFF_NORMED).max())
    return best


def look_at_card(img, rect):
    """Straighten a card and measure it: (card color, chips), where chips is a list
    of (ring color, digit mask) from the first empty position on nothing follows."""
    card = _straighten(img, *rect, (CW, CH))
    lab = cv2.cvtColor(card, cv2.COLOR_BGR2LAB).astype(np.float32)
    face = np.median(lab[20:60, 95:150].reshape(-1, 3), 0) - 128
    if face[1] < -10:
        color = G
    elif face[1] > 10:
        color = R
    elif face[2] < -14:
        color = U
    else:                                            # gray: look at the icon
        icon = lab[12:62, 178:228, 0]
        color = W if (icon > 225).sum() > (icon < 90).sum() else K
    chips = []
    for cx, cy in CHIPS:
        # chips can sit a few pixels off: center on the ring's tan disc
        n = CHIP_R + 4
        win = lab[cy - n:cy + n + 1, cx - n:cx + n + 1]
        tan = (win[..., 0] > 150) & (win[..., 1] > 129) & (win[..., 1] < 145) & (win[..., 2] > 142)
        tan &= _disc(0, CHIP_R)
        if tan.sum() < 0.28 * _disc(0, CHIP_R - 8).sum():
            break
        ys, xs = np.nonzero(cv2.erode(tan.astype(np.uint8), np.ones((3, 3), np.uint8)))
        if len(xs):                                  # the left edge is never covered
            cx += int(np.clip(np.percentile(xs, 1) - (n - TAN_R), -6, 6))
            win = lab[cy - n:cy + n + 1, cx - n:cx + n + 1]
        chip = card[cy - n:cy + n + 1, cx - n:cx + n + 1]
        votes = np.bincount(_nearest(win[_disc(CHIP_R - 5, CHIP_R - 1)]), minlength=5)
        chips.append((votes / votes.sum(), _digit_mask(chip)))
    return color, chips


def identify(color, chips, tier=None):
    """Best matching real card: (card id, score, margin over the runner-up)."""
    digits = [_digit_scores(m) for _, m in chips]
    scores = []
    for card in range(N_CARDS):
        colors = np.flatnonzero(COST[card])          # chips appear in this order
        s = -3.0 * abs(len(colors) - len(chips))
        s -= 2.0 * (COLOR[card] != color) + 2.0 * (tier is not None and TIER[card] != tier)
        for c, (votes, _), d in zip(colors, chips, digits):
            s += votes[c] - votes.max() + d[COST[card, c]] - d.max()
        scores.append(s)
    order = np.argsort(scores)[::-1]
    return int(order[0]), scores[order[0]], scores[order[0]] - scores[order[1]]


# Lab color (L, a, b) of a noble's white, blue, green, red, black and empty squares
SQUARES = np.array([[178, 0, 0], [172, 5, -30], [189, -24, 5], [192, 29, 11], [163, 1, -5],
                    [128, 0, 0]], float)


def identify_noble(img, rect):
    """Nobles only need the colors of their squares, which sit in fixed places."""
    face = _straighten(img, *rect, (200, 200))
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(float) - [0, 128, 128]
    likely = np.zeros(6)
    for y, x in ((107, 24), (107, 108), (27, 108), (60, 24)):
        # the strip left of the digit is plain square
        patch = np.median(lab[y + 6:y + 60, x + 3:x + 12].reshape(-1, 3), 0)
        dist = np.linalg.norm((SQUARES - patch) * [1, 1.5, 1.5], axis=1)
        p = np.exp(-dist / 6)
        likely = np.maximum(likely, p / p.sum())
    fit = [likely[:5][NOBLE[i] > 0].mean() - likely[:5][NOBLE[i] == 0].mean()
           for i in range(10)]
    order = np.argsort(fit)[::-1]
    return int(order[0]), fit[order[0]] - fit[order[1]]


def read_board(img):
    """Read a BGR image. Returns {"board": 12 ids or None, "nobles": 3 ids or None,
    "unsure": [slots to double-check], "notes": [text]}."""
    big = max(img.shape[:2])
    if big > 2600:
        img = cv2.resize(img, None, fx=2600 / big, fy=2600 / big, interpolation=cv2.INTER_AREA)
    cards, nobles = find_cards(img)
    out = {"board": [None] * 12, "nobles": [None] * 3, "unsure": [], "notes": []}
    if not cards:
        out["notes"].append("No cards found. Use a screenshot that shows the whole board.")
        return out

    # group into rows, top to bottom
    height = np.median([r[1][1] for r in cards])
    rows = []
    for r in sorted(cards, key=lambda r: r[0][1]):
        if rows and r[0][1] - np.mean([q[0][1] for q in rows[-1]]) < height / 2:
            rows[-1].append(r)
        else:
            rows.append([r])
    # columns, so that a gap in a row stays where it is
    columns = []
    for x in sorted(r[0][0] for r in cards):
        if columns and x - columns[-1][-1] < height / 3:
            columns[-1].append(x)
        else:
            columns.append([x])
    centers = np.array([np.mean(c) for c in columns])
    looks = [[(int(np.argmin(abs(centers - r[0][0]))), *look_at_card(img, r))
              for r in sorted(row, key=lambda r: r[0][0])] for row in rows]
    # which tier is each row? let its cards vote, keeping tiers in 3-2-1 order
    votes = np.zeros((len(rows), 3))
    for i, row in enumerate(looks):
        for _, color, chips in row:
            for t in range(3):
                votes[i, t] += max(-3, identify(color, chips, t)[1])
    if len(rows) > 3:
        out["notes"].append("Found more than three rows of cards; kept the best three.")
        keep = sorted(np.argsort([-(v.max() / len(r)) for v, r in zip(votes, looks)])[:3])
        looks, votes = [looks[i] for i in keep], votes[keep]
    options = {1: [(2,), (1,), (0,)], 2: [(2, 1), (2, 0), (1, 0)], 3: [(2, 1, 0)]}[len(looks)]
    tiers = max(options, key=lambda o: sum(votes[i, t] for i, t in enumerate(o)))

    used = set()
    for row, t in zip(looks, tiers):
        if len(row) > 4:
            out["notes"].append(f"Tier {t + 1} seems to have {len(row)} cards; kept the first four.")
        for i, (column, color, chips) in enumerate(row[:4]):
            i = column if len(columns) <= 4 else i
            card, score, margin = identify(color, chips, t)
            slot = 4 * t + i
            if score < -2.5 or card in used:
                out["unsure"].append(slot)
                continue                             # leave it blank rather than guess
            used.add(card)
            out["board"][slot] = card
            if score < -0.45 or margin < 0.12:
                out["unsure"].append(slot)
    blank = sum(c is None for c in out["board"])
    if blank:
        out["notes"].append(f"{blank} card slot{'s' if blank > 1 else ''} left blank. "
                            "Fill in any that are not really empty.")

    nobles = sorted(nobles, key=lambda r: r[0][0])
    if len(nobles) > 3:
        out["notes"].append(f"Found {len(nobles)} nobles. The solver is for two players, "
                            "where there are three.")
    for i, r in enumerate(nobles[:3]):
        n, margin = identify_noble(img, r)
        if n in out["nobles"]:
            out["notes"].append("Two nobles looked the same; please check them.")
            continue
        out["nobles"][i] = n
        if margin < 0.15:
            out["notes"].append(f"Please check noble {i + 1}.")
    if len(nobles) < 3:
        out["notes"].append(f"Found {len(nobles)} of 3 nobles.")
    return out


def read_file(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("That file is not an image I can open.")
    return read_board(img)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    got = read_file(sys.argv[1])

    def cost(v):
        return " ".join(f"{n} {COLORS[c]}" for c, n in enumerate(v) if n)

    print("Nobles:", " | ".join(cost(NOBLE[n]) for n in got["nobles"] if n is not None))
    for t in (2, 1, 0):
        print(f"Tier {t + 1}")
        for i in range(4 * t, 4 * t + 4):
            c = got["board"][i]
            text = "(blank)" if c is None else f"{COLORS[COLOR[c]]:6}{POINTS[c]} pt, costs {cost(COST[c])}"
            print("  ", text, "  <- check" if i in got["unsure"] else "")
    print("\n".join(got["notes"]))
