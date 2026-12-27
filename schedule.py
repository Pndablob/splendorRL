"""Options for train_gpu.py: when to stop, whom to practice
against, and what to measure progress against."""
import os

import numpy as np

from agent import *
from evaluate import match

SNAPSHOTS = 10          # `past` keeps an earlier version after every tenth of the run


def add_options(ap):
    ap.add_argument("--out", help="name to save under, in weights/ (default: mine15 or mine21)")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing weights that this run does not continue from")
    ap.add_argument("--minutes", type=float, help="stop after this long (default 20)")
    ap.add_argument("--total-games", type=int, help="stop after this many games instead")
    ap.add_argument("--opponents", nargs="+", default=[], metavar="WHO",
                    help="practice partners besides itself: weights files, and/or "
                         "'past' for earlier versions of itself from this run")
    ap.add_argument("--opponent-share", type=float, default=0.3,
                    help="share of games against them; the rest is self-play")
    ap.add_argument("--size", type=float, default=1,
                    help="network width when starting from scratch, e.g. 3 = three times as wide")
    ap.add_argument("--benchmark", help="weights file to measure progress against "
                                        "(default: the rule-based bot)")


class Schedule:
    def __init__(self, args, goal, first_params):
        self.args, self.goal = args, goal
        args.out = weights_path(args.out or f"mine{goal}")
        same = args.resume and os.path.abspath(weights_path(args.resume)) == os.path.abspath(args.out)
        if os.path.exists(args.out) and not (args.overwrite or same):
            raise SystemExit(f"{args.out} already exists. Pick another --out name, "
                             "or add --overwrite to replace it.")
        if args.minutes is None and args.total_games is None:
            args.minutes = 20
        if args.resume and args.size != 1:
            raise SystemExit("--size only works from scratch: a trained network keeps its size")
        if not 0 <= args.opponent_share <= 1:
            raise SystemExit("--opponent-share must be between 0 and 1")
        self.rng = np.random.default_rng(args.seed)
        self.fixed = [self._load(f).p for f in args.opponents if f != "past"]
        self.past = [[p.copy() for p in first_params]] if self._use_past(args) else []
        self.referee, self.name = HeuristicBot(), "heuristic"
        if args.benchmark:
            self.referee = ValueBot(self._load(args.benchmark))
            self.name = os.path.basename(weights_path(args.benchmark))[:-4]

    @staticmethod
    def _use_past(args):
        # an untrained first version is no challenge, so scratch runs add theirs later
        return "past" in args.opponents and args.resume

    def _load(self, path):
        net = ValueNet.load(path)
        if net.goal != self.goal:
            print(f"note: {path} was trained for games to {net.goal}, not {self.goal}")
        return net

    def progress(self, minutes, played):
        """0 at the start, 1 when it is time to stop."""
        a = self.args
        return max(minutes / a.minutes if a.minutes else 0,
                   played / a.total_games if a.total_games else 0)

    def next_games(self, played, batch):
        """Games in the next batch; the last one is cut to hit --total-games."""
        left = self.args.total_games - played if self.args.total_games else batch
        return max(1, min(batch, left))

    def snapshot(self, progress, params):
        if "past" in self.args.opponents:
            due = int(progress * SNAPSHOTS) + bool(self._use_past(self.args))
            if len(self.past) < due:
                self.past.append([p.copy() for p in params()])

    def opponent(self):
        """Weights of a random practice partner, or None while there are none."""
        pool = self.fixed + self.past
        return pool[self.rng.integers(len(pool))] if pool else None

    def report(self, bot, minutes, played):
        score, err, plies = match(bot, self.referee, 1000, self.goal)
        print(f"{minutes:6.1f} min  {played:8d} games  vs {self.name} {score:6.1%} "
              f"+/- {1.96 * err:.1%}  {plies / 2:.1f} turns", flush=True)


def assign_seats(games, share, has_opponent):
    """Per game: which player the practice partner is, or -1 for plain self-play."""
    seat = np.full(games, -1)
    if has_opponent:
        n = int(round(games * share))
        seat[:n] = np.arange(n) % 2
    return seat
