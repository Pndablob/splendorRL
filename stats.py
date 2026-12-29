"""Game statistics for the GUI's Stats panel.

    python stats.py            # re-measure how the agent usually plays (usual.json)
    python stats.py mine15 mine21
"""
import json
import os
import sys

import numpy as np

from agent import *

HERE = os.path.dirname(os.path.abspath(__file__))
USUAL = os.path.join(HERE, "usual.json")

# key, label, decimals
ROWS = [
    ("Pace", [
        ("points_per_turn", "Points per turn", 2),
        ("cards", "Cards bought", 1),
        ("cards_by_10", "Cards owned after turn 10", 1),
        ("first_buy", "Turn of first card", 1),
        ("noble_points", "Points from nobles", 1)]),
    ("Turns spent", [
        ("buy_turns", "Buying a card", 1),
        ("take_turns", "Taking gems", 1),
        ("reserve_turns", "Reserving a card", 1),
        ("full_turns", "Ending a turn with 10 gems", 1)]),
    ("Gems", [
        ("gems_per_take", "Gems gained per gem turn", 2),
        ("held", "Average gems held", 1),
        ("spent", "Gems spent", 1),
        ("spent_per_card", "Gems spent per card", 2),
        ("discount", "Share of costs covered by cards", 0),
        ("gold_spent", "Gold spent", 1)]),
    ("Cards", [
        ("points_per_card", "Points per card", 2),
        ("points_per_gem", "Card points per gem spent", 2),
        ("tier1", "Tier 1 cards", 1),
        ("tier2", "Tier 2 cards", 1),
        ("tier3", "Tier 3 cards", 1),
        ("reserves_bought", "Reserved cards later bought", 0)]),
]
PERCENT = {"discount", "reserves_bought"}

# What to say when you are clearly behind the agent's usual play. Only statistics that
# separated winners from losers, or strong from weak bots, in test games are used.
# key: (+1 if more is better, smallest difference worth mentioning, message)
ADVICE = {
    "points_per_gem": (1, 0.05, "Your cards gave {you} points per gem spent; the agent's usually give "
                                "{usual}. Aim for cards that are worth points and that your colors "
                                "already help pay for."),
    "tier3": (1, 0.7, "You bought {you} tier 3 cards; the agent usually buys {usual}. A couple of big "
                      "cards carry much of its score, so pick targets early and collect toward them."),
    "noble_points": (1, 1.5, "You got {you} points from nobles; the agent usually gets {usual}. When two "
                             "cards are equally good, take the color a noble needs."),
    "cards_by_10": (1, 0.5, "You built up slowly: {you} cards after turn 10, where the agent usually has "
                            "{usual}. Early cards make everything after them cheaper."),
    "first_buy": (-1, 1, "Your first card came on turn {you}; the agent's usually comes on turn {usual}."),
    "gems_per_take": (1, 0.12, "You gained {you} gems per gem turn; the agent usually gains {usual}. "
                               "Pairs, and gems you have to put back, slow you down."),
    "discount": (1, 0.06, "Your cards covered {you} of your costs; the agent's usually cover {usual}. "
                          "Look for cards whose colors pay for the ones you want next."),
    "reserves_bought": (1, 0.15, "You bought {you} of the cards you reserved; the agent usually buys "
                                 "{usual}. A reserved card you never buy costs a turn."),
}


def show(key, value):
    if value is None:
        return "–"
    if key in PERCENT:
        return f"{value:.0%}"
    places = next(d for _, rows in ROWS for k, _, d in rows if k == key)
    return f"{value:.{places}f}".rstrip("0").rstrip(".") if places else f"{value:.0f}"


def measure(history, final, p):
    """Statistics of player p. history: (state before, move) of every move so far."""
    mine = [(k, s, m) for k, (s, m) in enumerate(history) if s[TURN] == p]
    if not mine:
        return None
    b = PLAYER + p * P_LEN
    after = [history[k + 1][0] if k + 1 < len(history) else final for k, _, _ in mine]
    turns = len(mine)
    kinds = np.array([m[0] for _, _, m in mine])
    net = np.array([m[1:7] for _, _, m in mine]).astype(int)
    held = np.array([a[b:b + 6].sum() for a in after])
    buys = (kinds == BUY) | (kinds == BUY_RESERVED)
    takes = kinds == TAKE
    reserves = int(((kinds == RESERVE) | (kinds == RESERVE_DECK)).sum())
    bought = [int(s[BOARD + m[M_SLOT]] if m[0] == BUY else s[b + P_RES + m[M_SLOT]])
              for (_, s, m), yes in zip(mine, buys) if yes]
    spent = int(-net[buys].sum())
    cost = int(sum(COST[c].sum() for c in bought))
    card_points = int(sum(POINTS[c] for c in bought))
    n = len(bought)
    tiers = np.bincount([TIER[c] for c in bought], minlength=3) if n else np.zeros(3)
    out = {
        "points_per_turn": (final[b + P_PTS] - history[0][0][b + P_PTS]) / turns,
        "cards": n,
        "cards_by_10": int(after[9][b + P_N]) if turns >= 10 else None,
        "first_buy": int(np.argmax(buys)) + 1 if n else None,
        "noble_points": 3 * sum(m[M_NOBLE] >= 0 for _, _, m in mine),
        "buy_turns": int(buys.sum()), "take_turns": int(takes.sum()),
        "reserve_turns": reserves, "full_turns": int((held >= 10).sum()),
        "gems_per_take": net[takes].sum() / takes.sum() if takes.any() else None,
        "held": held.mean(), "spent": spent,
        "spent_per_card": spent / n if n else None,
        "discount": 1 - spent / cost if cost else None,
        "gold_spent": int(-net[buys, GOLD].sum()),
        "points_per_card": card_points / n if n else None,
        "points_per_gem": card_points / spent if spent else None,
        "tier1": int(tiers[0]), "tier2": int(tiers[1]), "tier3": int(tiers[2]),
        "reserves_bought": min(1, (kinds == BUY_RESERVED).sum() / reserves) if reserves else None,
    }
    return {k: None if v is None else float(v) for k, v in out.items()}


def average(games):
    """Mean of each statistic over several games, skipping where it does not apply."""
    out = {}
    for _, rows in ROWS:
        for k, _, _ in rows:
            v = [g[k] for g in games if g.get(k) is not None]
            out[k] = float(np.mean(v)) if v else None
    return out


def load_usual(goal):
    try:
        with open(USUAL) as f:
            return json.load(f)[str(goal)]
    except (OSError, ValueError, KeyError):
        return None


def insights(you, usual, count=3):
    """The clearest ways a finished game fell short of the agent's usual play."""
    if not usual:
        return []
    found = []
    for key, (sign, least, text) in ADVICE.items():
        a, mean, sd = you.get(key), usual["mean"].get(key), usual["sd"].get(key)
        if a is None or mean is None or not sd:
            continue
        gap = sign * (mean - a) / sd
        if gap > 1 and sign * (mean - a) >= least:
            found.append((gap, text.format(you=show(key, a), usual=show(key, mean))))
    return [t for _, t in sorted(found, reverse=True)[:count]]


# ---------------------------------------------------------- the agent's habits
def simulate(bots, goal, games):
    """Play games and return (history, final state) of each."""
    start = [new_game(goal) for _ in range(games)]
    states, decks = [s for s, _ in start], [d for _, d in start]
    hist = [[] for _ in range(games)]
    live = list(range(games))
    while live:
        bot = bots[int(states[live[0]][TURN])]   # all games are on the same turn
        moves = bot.act(np.stack([states[i] for i in live]), [decks[i] for i in live])
        for i, m in zip(live, moves):
            hist[i].append((states[i].copy(), m.copy()))
            apply_move(states[i], m)
            deal(states[i], decks[i])
        live = [i for i in live if not is_over(states[i])]
    return list(zip(hist, states))


def main():
    names = sys.argv[1:] or ["splendor2p_15", "splendor2p_21"]
    out = {}
    for name in names:
        net = ValueNet.load(name)
        played = simulate([ValueBot(net)] * 2, net.goal, 5000)
        rows = [measure(h, f, p) for h, f in played for p in (0, 1)]
        out[str(net.goal)] = {
            "weights": name, "games": len(played),
            "turns": float(np.mean([(len(h) + 1) // 2 for h, _ in played])),
            "mean": average(rows),
            "sd": {k: float(np.std([r[k] for r in rows if r[k] is not None])) for k in rows[0]}}
        print(name, {k: round(v, 2) for k, v in out[str(net.goal)]["mean"].items()})
    old = {}
    if os.path.exists(USUAL):
        with open(USUAL) as f:
            old = json.load(f)
    with open(USUAL, "w") as f:
        json.dump({**old, **out}, f, indent=1)


if __name__ == "__main__":
    main()
