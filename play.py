"""Play Splendor against the trained agent in the terminal.

    python play.py                # you move first, agent uses look-ahead
    python play.py --second --fast
    python play.py --points 21
"""
import argparse
import random

import numpy as np

from agent import *
from evaluate import WEIGHTS, make_bot

L = "WUGRK*"
HELP = """Commands (W white, U blue, G green, R red, K black, * gold):
  take wug     take three different tokens      take rr   take two of a color
  buy 5        buy board card 5                 buy a     buy your reserved card a
  reserve 5    reserve board card 5             reserve d2  reserve blind from deck 2
  hint         ask the agent                    help / quit"""


def tokens(v):
    return " ".join(f"{L[c]}{v[c]}" for c in range(len(v)) if v[c]) or "-"


def card_text(card, hidden=False):
    if card == NO_CARD:
        return "(empty)"
    if hidden or card >= N_CARDS:
        return f"face-down tier {TIER[card] + 1} card"
    pts = f"{POINTS[card]}pt" if POINTS[card] else "   "
    return f"[{L[COLOR[card]]}] {pts} costs {tokens(COST[card])}"


def show(s, you):
    print("\n" + "=" * 64)
    print("Nobles (3pt each):", " | ".join(tokens(NOBLE[n]) for n in s[NOB:NOB + 3]
                                           if n != NO_NOBLE) or "none left")
    for t in (2, 1, 0):
        print(f"-- tier {t + 1} ({s[DECK + t]} in deck)")
        for i in range(4 * t, 4 * t + 4):
            print(f"  {i + 1:2}  {card_text(s[BOARD + i])}")
    print("Bank:", tokens(s[BANK:BANK + 6]))
    for p, who in ((1 - you, "Agent"), (you, "You")):
        b = PLAYER + p * P_LEN
        print(f"{who:5} {s[b + P_PTS]:2} points | tokens {tokens(s[b:b + 6])} | "
              f"cards {tokens(s[b + P_BON:b + P_BON + 5])}")
        for i in range(3):
            if s[b + P_RES + i] != NO_CARD:
                hide = p != you and s[b + P_HID + i]
                print(f"        reserved {'abc'[i]}  {card_text(s[b + P_RES + i], hide)}")


def describe(s, m):
    kind, slot, d = m[0], m[M_SLOT], m[1:7]
    b = PLAYER + s[TURN] * P_LEN
    gain, loss = tokens(np.maximum(d, 0)), tokens(np.maximum(-d, 0))
    if kind == TAKE:
        text = f"take {gain}"
    elif kind == RESERVE:
        text = f"reserve {card_text(s[BOARD + slot])}, gain {gain}"
    elif kind == RESERVE_DECK:
        text = f"reserve a face-down tier {slot + 1} card, gain {gain}"
    elif kind == PASS:
        text = "pass"
    else:
        card = s[BOARD + slot] if kind == BUY else s[b + P_RES + slot]
        text = f"buy {card_text(card)}, pay {loss}"
    if kind <= RESERVE_DECK and loss != "-":
        text += f", return {loss}"
    if m[M_NOBLE] >= 0:
        text += f" + noble ({tokens(NOBLE[s[NOB + m[M_NOBLE]]])})"
    return text


def find(s, moves, text):
    """Return the legal moves that match a typed command, or an error message."""
    word, _, arg = text.partition(" ")
    arg = arg.replace(" ", "")
    if word == "pass":
        hits = [m for m in moves if m[0] == PASS]
        return hits or "You can only pass when you have no other move."
    if word == "take" and arg and all(c in "wugrk" for c in arg):
        want = np.zeros(6, int)
        for c in arg:
            want["wugrk".index(c)] += 1
        if (want > s[BANK:BANK + 6]).any():
            return "The bank does not have those tokens."
        if want.max() == 2 and want.sum() == 2:
            if s[BANK:BANK + 6][want == 2][0] < 4:
                return "Taking two of a color needs four of it in the bank."
        elif want.max() > 1 or want.sum() != min(3, (s[BANK:BANK + 5] > 0).sum()):
            return "Take three different colors, or two of the same."
        b = PLAYER + s[TURN] * P_LEN
        back = max(0, s[b:b + 6].sum() + want.sum() - MAX_TOKENS)
        # matching by net change: whatever is not gained must have been returned
        return [m for m in moves if m[0] == TAKE and (m[1:7] <= want).all()
                and (want - m[1:7]).sum() == back]
    if word == "buy" and (arg.isdigit() or arg in ("a", "b", "c")):
        kind, slot = (BUY, int(arg) - 1) if arg.isdigit() else (BUY_RESERVED, "abc".index(arg))
        return ([m for m in moves if m[0] == kind and m[M_SLOT] == slot]
                or "You can't afford that card, or it isn't there.")
    if word == "reserve" and (arg.isdigit() or arg in ("d1", "d2", "d3")):
        kind, slot = (RESERVE, int(arg) - 1) if arg.isdigit() else (RESERVE_DECK, int(arg[1]) - 1)
        return ([m for m in moves if m[0] == kind and m[M_SLOT] == slot]
                or "You can't reserve that (is your hand of three full?).")
    return "Didn't understand that. Type help for the commands."


def ask(s, decks, moves, advisor):
    while True:
        text = input("\nYour move> ").strip().lower()
        if text in ("quit", "q", "exit"):
            raise SystemExit
        if text in ("help", "?", ""):
            print(HELP)
            continue
        if text == "hint":
            m, p = advisor._one(s, decks)
            print(f"Agent suggests: {describe(s, m)}  (win chance {p:.0%})")
            continue
        hits = find(s, moves, text)
        if isinstance(hits, str):
            print(hits)
            continue
        if len(hits) == 1:
            return hits[0]
        print("Which one? (how to pay, tokens to return, or noble to receive)")
        for i, m in enumerate(hits):
            print(f"  {i + 1:2}  {describe(s, m)}")
        pick = input("Number> ").strip()
        if pick.isdigit() and 1 <= int(pick) <= len(hits):
            return hits[int(pick) - 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--second", action="store_true", help="let the agent move first")
    ap.add_argument("--fast", action="store_true", help="agent plays without look-ahead")
    ap.add_argument("--points", type=int, choices=GOALS, default=15)
    ap.add_argument("--weights", help="default: the ones trained for --points")
    ap.add_argument("--seed", type=int, default=random.randrange(10**6))
    args = ap.parse_args()
    print("Loading (the first run compiles the engine, about half a minute)...")
    seed(args.seed)
    args.weights = args.weights or WEIGHTS[args.points]
    advisor = make_bot("search", args.weights)
    bot = make_bot("agent", args.weights) if args.fast else advisor
    s, decks = new_game(args.points)
    you = 1 if args.second else 0
    print(HELP)
    while not is_over(s):
        if s[TURN] == you:
            show(s, you)
            m = ask(s, decks, expand(s[None], True)[0], advisor)
            print("You", describe(s, m))
        else:
            m = bot.act(s[None], decks[None])[0]
            print("\nAgent:", describe(s, m))
        apply_move(s, m)
        deal(s, decks)
    show(s, you)
    print({1.0: "\nYou win!", 0.5: "\nIt's a tie.", 0.0: "\nThe agent wins."}[result(s, you)])


if __name__ == "__main__":
    main()
