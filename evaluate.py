"""Play bots against each other.

    python evaluate.py agent heuristic --games 2000
    python evaluate.py search agent --games 200
    python evaluate.py mine21 weights21 --points 21 --games 4000
"""
import argparse

import numpy as np

from agent import *

WEIGHTS = {15: "weights15", 21: "weights21"}         # used unless you name others


def make_bot(name, weights=WEIGHTS[15]):
    """'random', 'heuristic', 'agent', 'search', or the name of a file in weights/."""
    if name == "random":
        return RandomBot()
    if name == "heuristic":
        return HeuristicBot()
    if name in ("agent", "search"):
        return {"agent": ValueBot, "search": SearchBot}[name](ValueNet.load(weights))
    return ValueBot(ValueNet.load(name))


def match(a, b, games=1000, goal=15, rng_seed=12345):
    """Bot a's score (win = 1, tie = 0.5). Each shuffle is played twice with the
    seats swapped. Returns (score, standard error, mean plies)."""
    seed(rng_seed)
    np.random.seed(rng_seed)
    start = [new_game(goal) for _ in range(games // 2)]
    states = np.stack([s for s, _ in start] * 2)
    decks = np.stack([d for _, d in start] * 2)
    seat = np.repeat([0, 1], games // 2)            # which player bot a is
    live = np.arange(len(states))
    while len(live):
        turn = states[live, TURN]
        for bot, mine in ((a, turn == seat[live]), (b, turn != seat[live])):
            g = live[mine]
            if len(g):
                for i, m in zip(g, bot.act(states[g], decks[g])):
                    apply_move(states[i], m)
                    deal(states[i], decks[i])
        live = np.array([i for i in live if not is_over(states[i])], dtype=int)
    score = np.array([result(s, p) for s, p in zip(states, seat)])
    pairs = score.reshape(2, -1).mean(0)
    return score.mean(), pairs.std() / np.sqrt(len(pairs)), states[:, PLY].mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--points", type=int, choices=GOALS, default=15)
    ap.add_argument("--weights", help="default: the ones trained for --points")
    args = ap.parse_args()
    weights = args.weights or WEIGHTS[args.points]
    score, err, plies = match(make_bot(args.a, weights), make_bot(args.b, weights),
                              args.games, args.points)
    print(f"{args.a} scores {score:.1%} +/- {1.96 * err:.1%} against {args.b} "
          f"({args.games} games to {args.points}, {plies / 2:.1f} turns each on average)")
