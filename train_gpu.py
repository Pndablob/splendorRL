"""Train by self-play with TD(lambda). Needs PyTorch; uses the GPU if there is one.

    python train_gpu.py --minutes 20 --out mine15
    python train_gpu.py --minutes 60 --resume mine15 --lr 3e-4 --out mine15b
    python train_gpu.py --total-games 500000 --points 21 --out big21
    python train_gpu.py --resume big21 --points 21 --total-games 200000 --lr 3e-4 \\
        --opponents splendor2p_21 past --benchmark splendor2p_21 --out better21

Thousands of games run in lockstep. CPU threads generate the legal moves; the
GPU builds the features, scores every position and does the learning.
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

from agent import *
from schedule import Schedule, add_options, assign_seats


class TorchNet(torch.nn.Module):
    """Same network as agent.ValueNet, with the feature encoder built in."""

    def __init__(self, params, device):
        super().__init__()
        self.p = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.tensor(x, dtype=torch.float32)) for x in params])
        for name, table in (("cost", COST), ("noble", NOBLE), ("tier", TIER),
                            ("color", COLOR.clip(0))):
            self.register_buffer(name, torch.tensor(table.astype(np.int64)))
        self.register_buffer("static", torch.tensor(STATIC))
        self.to(device)
        self.device = device

    def encode(self, s, v):
        """Vectorized twin of agent.encode (test_gpu.py checks they agree)."""
        n, rows = len(s), torch.arange(len(s), device=s.device)
        both = s[:, PLAYER:PLAYER + 2 * P_LEN].view(n, 2, P_LEN)
        pl = torch.stack([both[rows, v], both[rows, 1 - v]], 1)        # me, opponent
        tok, bon = pl[..., :6], pl[..., P_BON:P_BON + 5]
        res, hid = pl[..., P_RES:P_RES + 3], pl[..., P_HID:P_HID + 3]

        nob = s[:, NOB:NOB + 3]
        miss = (self.noble[nob][:, :, None] - bon[:, None]).clamp(min=0)     # n,3,2,5
        need = (miss > 0).sum(1)                                             # n,2,5
        nobles = torch.cat([(nob != NO_NOBLE)[..., None], miss.flatten(2) / 4,
                            miss.sum(3) / 8], 2).flatten(1)
        players = torch.cat([tok / 4, bon / 4, tok.sum(2, keepdim=True) / 10,
                             pl[..., P_PTS:P_PTS + 1] / 15, pl[..., P_N:P_N + 1] / 10,
                             (res != NO_CARD).sum(2, keepdim=True) / 3], 2).flatten(1)
        glob = torch.cat([s[:, BANK:BANK + 6] / 4, players, v[:, None],
                          pl[..., P_PTS] >= s[:, GOAL:GOAL + 1], s[:, PLY:PLY + 1] / 60,
                          s[:, DECK:DECK + 3] / 40, nobles], 1).float()

        theirs = torch.where((hid[:, 1] > 0) & (res[:, 1] < N_CARDS),
                             N_CARDS + self.tier[res[:, 1]], res[:, 1])
        ids = torch.cat([s[:, BOARD:BOARD + 12], res[:, 0], theirs], 1)      # n,18
        rem = (self.cost[ids][:, :, None] - bon[:, None]).clamp(min=0)       # n,18,2,5
        gap = (rem - tok[:, None, :, :5]).clamp(min=0)
        short = (gap.sum(3) - tok[:, None, :, GOLD]).clamp(min=0)            # n,18,2
        want = need.transpose(1, 2)[rows[:, None], self.color[ids]]          # n,18,2
        dyn = torch.cat([torch.cat([rem, gap], 3).flatten(2) / 4, short / 5,
                         short == 0, want / 3], 2)
        cards = torch.cat([self.static[ids], dyn * (ids < N_CARDS)[..., None]], 2)
        return cards.float(), glob

    def forward(self, s, v):
        cards, glob = self.encode(s, v)
        w1, b1, w2, b2, w3, b3, w4, b4 = self.p
        h = F.relu(cards @ w1 + b1)
        h = torch.cat([h[:, :12].sum(1), h[:, 12:15].sum(1), h[:, 15:].sum(1), glob], 1)
        h = F.relu(h @ w2 + b2)
        h = F.relu(h @ w3 + b3)
        return (h @ w4 + b4)[:, 0]

    def move_in(self, states, viewers):
        s = torch.from_numpy(states).to(self.device).long()
        return s, torch.from_numpy(viewers).to(self.device).long()

    @torch.no_grad()
    def value(self, states, viewers, chunk=65536):
        out = [torch.sigmoid(self(*self.move_in(states[i:i + chunk], viewers[i:i + chunk])))
               for i in range(0, len(states), chunk)]
        return torch.cat(out).cpu().numpy()

    def arrays(self):
        return [p.detach().cpu().numpy().copy() for p in self.p]


@njit(cache=True, nogil=True)
def expand_nogil(states):
    return expand(states)


@njit(cache=True)
def choose(val, off, eps):
    """Per game: index of the chosen candidate, and of the best one."""
    n = len(off) - 1
    pick, best = np.empty(n, np.int64), np.empty(n, np.int64)
    for g in range(n):
        best[g] = off[g] + np.argmax(val[off[g]:off[g + 1]])
        pick[g] = (np.random.randint(off[g], off[g + 1])
                   if np.random.random() < eps else best[g])
    return pick, best


@njit(cache=True)
def advance(states, decks, live, after):
    """Store the chosen afterstates, deal cards, flag finished games."""
    over = np.empty(len(live), np.bool_)
    for k in range(len(live)):
        states[live[k]] = after[k]
        over[k] = is_over(after[k])
        if not over[k]:
            deal(states[live[k]], decks[live[k]])
    return over


@njit(cache=True)
def new_games(n, goal):
    states = np.empty((n, STATE_LEN), np.int16)
    decks = np.empty((n, 3, 40), np.int16)
    for i in range(n):
        states[i], decks[i] = new_game(goal)
    return states, decks


def self_play(net, games, eps, lam, pool, threads, goal, rival=None, share=0):
    seat = assign_seats(games, share, rival is not None)
    states, decks = new_games(games, goal)
    live = np.arange(games)
    log = []
    while len(live):
        parts = list(pool.map(expand_nogil, np.array_split(
            states[live], min(threads, len(live)))))
        after = np.concatenate([p[1] for p in parts])
        viewers = np.concatenate([p[2] for p in parts])
        fixed = np.concatenate([p[4] for p in parts])
        counts = np.concatenate([np.diff(p[3]) for p in parts])
        off = np.concatenate([[0], np.cumsum(counts)])
        val = np.where(fixed >= 0, fixed, net.value(after, viewers)).astype(np.float32)
        pick, best = choose(val, off, eps)
        explored = pick != best
        theirs = states[live, TURN] == seat[live]       # the practice partner's turns
        if theirs.any():                                # judged by our net, chosen by theirs
            rows = np.repeat(theirs, counts)
            rate = np.zeros(len(val), np.float32)
            rate[rows] = np.where(fixed[rows] >= 0, fixed[rows],
                                  rival.value(after[rows], viewers[rows]))
            pick = np.where(theirs, choose(rate, off, 0.0)[1], pick)
            explored &= ~theirs
        chosen = after[pick]
        over = advance(states, decks, live, chosen)
        log.append((live, chosen, viewers[pick], val[pick], val[best], explored, over, theirs))
        live = live[~over]

    # TD(lambda) targets, last move first. `boot` holds, per game, what the
    # following position says about the current one (from the other side).
    boot = np.zeros(games, np.float32)
    xs, vs, ys = [], [], []
    for g, chosen, viewer, v, v_best, explored, over, theirs in reversed(log):
        ret = np.where(over, v, boot[g])
        use = ~over & ~theirs                           # learn from our own moves
        xs.append(chosen[use])
        vs.append(viewer[use])
        ys.append(ret[use])
        boot[g] = 1 - np.where(explored, v_best, (1 - lam) * v + lam * ret)
    return np.concatenate(xs), np.concatenate(vs), np.concatenate(ys).astype(np.float32)


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_options(ap)
    ap.add_argument("--resume", help="weights file to continue from")
    ap.add_argument("--points", type=int, choices=GOALS,
                    help="play to 15 or 21 (default: as --resume, else 15)")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--games", type=int, default=2048, help="games per iteration")
    ap.add_argument("--lr", type=float, default=1e-3, help="decays to 1/20 of this")
    ap.add_argument("--lam", type=float, default=0.7)
    ap.add_argument("--eps", type=float, default=0.04, help="exploration rate")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eval-every", type=float, default=2, help="minutes")
    ap.add_argument("--stop-file", help="save and finish once this file exists")
    ap.add_argument("--seed", type=int, default=int(time.time()) % 10**6)
    args = ap.parse_args()

    print(f"device: {args.device}, {args.threads} CPU threads", flush=True)
    start = ValueNet.load(args.resume) if args.resume else ValueNet(size=args.size)
    goal = args.points or start.goal
    net = TorchNet(start.p, args.device)
    plan = Schedule(args, goal, start.p)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    pool = ThreadPoolExecutor(args.threads)
    t0, played, it, next_eval = time.time(), 0, 0, 0.0
    while True:
        minutes = (time.time() - t0) / 60
        progress = plan.progress(minutes, played)
        done = progress >= 1 or bool(
            args.stop_file and os.path.exists(args.stop_file))
        if minutes >= next_eval or done:
            ValueNet(net.arrays(), goal).save(args.out)
            plan.report(ValueBot(net), minutes, played)
            next_eval = minutes + args.eval_every
        if done:
            break
        seed(args.seed + it)                 # `match` reseeds, so set it every time
        plan.snapshot(progress, net.arrays)
        rival = plan.opponent()
        games = plan.next_games(played, args.games)
        x, v, y = self_play(net, games, args.eps, args.lam, pool, args.threads, goal,
                            rival and TorchNet(rival, args.device), args.opponent_share)
        played += games
        it += 1
        x, v = net.move_in(x, v)
        y = torch.from_numpy(y).to(args.device)
        for group in opt.param_groups:
            group["lr"] = args.lr * 0.05 ** progress
        for _ in range(args.epochs):
            order = torch.randperm(len(x), device=args.device)
            for i in range(0, len(order) - args.batch + 1, args.batch):
                j = order[i:i + args.batch]
                loss = F.binary_cross_entropy_with_logits(net(x[j], v[j]), y[j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()


if __name__ == "__main__":
    main()
