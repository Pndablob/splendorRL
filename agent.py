"""Features, value network and the bots that use them."""
import os

import numpy as np
from numba import njit

from engine import *

N_SLOTS, CARD_F = 18, 37           # 12 board + 3 mine + 3 opponent's cards
GLOBAL_F = 6 + 2 * 15 + 7 + 39
STATIC = np.zeros((94, 11), np.float32)
for _c in range(94):
    STATIC[_c, TIER[_c]] = 1
    STATIC[_c, 3] = N_CARDS <= _c < NO_CARD
    STATIC[_c, 4] = 1
    STATIC[_c, 5] = POINTS[_c] / 5
    if _c < N_CARDS:
        STATIC[_c, 6 + COLOR[_c]] = 1
STATIC[NO_CARD] = 0


# ---------------------------------------------------------------- features
@njit(cache=True, fastmath=True)
def encode(s, v, cards, glob):
    """Describe state s as seen by player v (who has just moved)."""
    me, op = PLAYER + v * P_LEN, PLAYER + (1 - v) * P_LEN
    cards[:] = 0
    glob[:] = 0
    # how many nobles still need each color, per player
    need = np.zeros((2, 5), np.float32)
    k = 43
    for i in range(3):
        nob = s[NOB + i]
        if nob != NO_NOBLE:
            glob[k] = 1
            for c in range(5):
                for q, b in enumerate((me, op)):
                    miss = max(0, NOBLE[nob, c] - s[b + P_BON + c])
                    glob[k + 1 + 5 * q + c] = miss / 4
                    glob[k + 11 + q] += miss / 8
                    need[q, c] += miss > 0
        k += 13

    for i in range(6):
        glob[i] = s[BANK + i] / 4
    k = 6
    for b in (me, op):
        tot = 0
        for c in range(6):
            glob[k + c] = s[b + c] / 4
            tot += s[b + c]
        for c in range(5):
            glob[k + 6 + c] = s[b + P_BON + c] / 4
        glob[k + 11] = tot / 10
        glob[k + 12] = s[b + P_PTS] / 15
        glob[k + 13] = s[b + P_N] / 10
        for i in range(3):
            glob[k + 14] += (s[b + P_RES + i] != NO_CARD) / 3
        k += 15
    glob[36] = v                                  # moving second = last to act
    glob[37] = s[me + P_PTS] >= s[GOAL]
    glob[38] = s[op + P_PTS] >= s[GOAL]
    glob[39] = s[PLY] / 60
    for t in range(3):
        glob[40 + t] = s[DECK + t] / 40

    for i in range(N_SLOTS):
        if i < 12:
            card = s[BOARD + i]
        elif i < 15:
            card = s[me + P_RES + i - 12]
        else:
            card = s[op + P_RES + i - 15]
            if s[op + P_HID + i - 15] and card < N_CARDS:
                card = N_CARDS + TIER[card]       # face-down: only the tier is known
        if card == NO_CARD:
            continue
        f = cards[i]
        f[:11] = STATIC[card]
        if card >= N_CARDS:
            continue
        for q, b in enumerate((me, op)):
            short = 0
            for c in range(5):
                rem = max(0, COST[card, c] - s[b + P_BON + c])
                gap = max(0, rem - s[b + c])
                f[11 + 10 * q + c] = rem / 4
                f[16 + 10 * q + c] = gap / 4
                short += gap
            short = max(0, short - s[b + GOLD])
            f[31 + q] = short / 5
            f[33 + q] = short == 0
            f[35 + q] = need[q, COLOR[card]] / 3


@njit(cache=True)
def encode_batch(states, viewers, cards, glob):
    for i in range(len(states)):
        encode(states[i], viewers[i], cards[i], glob[i])


def features(states, viewers):
    n = len(states)
    cards = np.empty((n, N_SLOTS, CARD_F), np.float32)
    glob = np.empty((n, GLOBAL_F), np.float32)
    encode_batch(states, viewers, cards, glob)
    return cards, glob


# ----------------------------------------------------------------- network
WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")


def weights_path(name):
    """'mine21' or 'mine21.npz' means weights/mine21.npz; a path with a folder in it
    is used as it is."""
    name = name if name.endswith(".npz") else name + ".npz"
    return name if os.path.dirname(name) else os.path.join(WEIGHTS_DIR, name)


class ValueNet:
    """P(win) for the player who just moved.

    Every card goes through one shared layer; the outputs are summed per zone
    (board / my reserve / their reserve), so slot order does not matter.
    Written in plain NumPy, with backprop and Adam, to avoid a PyTorch install.
    """
    H1, H2, H3 = 64, 128, 64

    def __init__(self, params=None, goal=15, size=1):
        self.goal = goal                             # the game length it was trained for
        if params is None:
            rng = np.random.default_rng(0)
            h1, h2, h3 = (int(h * size) for h in (self.H1, self.H2, self.H3))
            sizes = [(CARD_F, h1), (3 * h1 + GLOBAL_F, h2), (h2, h3), (h3, 1)]
            params = []
            for i, (a, b) in enumerate(sizes):
                scale = np.sqrt(2 / a) * (0.1 if i == 3 else 1)
                params += [(rng.normal(size=(a, b)) * scale).astype(np.float32),
                           np.zeros(b, np.float32)]
        self.p = params
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def forward(self, cards, glob, keep=False):
        w1, b1, w2, b2, w3, b3, w4, b4 = self.p
        n = len(glob)
        h1 = np.maximum(cards.reshape(-1, CARD_F) @ w1 + b1, 0).reshape(n, N_SLOTS, -1)
        x2 = np.concatenate([h1[:, :12].sum(1), h1[:, 12:15].sum(1),
                             h1[:, 15:].sum(1), glob], 1)
        h2 = np.maximum(x2 @ w2 + b2, 0)
        h3 = np.maximum(h2 @ w3 + b3, 0)
        out = (h3 @ w4 + b4)[:, 0]
        return (out, h1, x2, h2, h3) if keep else out

    def value(self, states, viewers, chunk=4096):
        out = [self.forward(*features(states[i:i + chunk], viewers[i:i + chunk]))
               for i in range(0, len(states), chunk)]
        return 1 / (1 + np.exp(-np.concatenate(out)))

    def gradients(self, cards, glob, target):
        _, _, w2, _, w3, _, w4, _ = self.p
        out, h1, x2, h2, h3 = self.forward(cards, glob, keep=True)
        n = len(target)
        prob = 1 / (1 + np.exp(-out))
        loss = np.mean(np.logaddexp(0, out) - target * out)
        d4 = ((prob - target) / n).astype(np.float32)[:, None]
        d3 = (d4 @ w4.T) * (h3 > 0)
        d2 = (d3 @ w3.T) * (h2 > 0)
        width = h1.shape[2]
        dx = (d2 @ w2.T)[:, :3 * width].reshape(n, 3, width)
        d1 = (np.repeat(dx, [12, 3, 3], axis=1) * (h1 > 0)).reshape(-1, width)
        return loss, [cards.reshape(-1, CARD_F).T @ d1, d1.sum(0), x2.T @ d2, d2.sum(0),
                      h2.T @ d3, d3.sum(0), h3.T @ d4, d4.sum(0)]

    def train_step(self, states, viewers, target, lr):
        loss, grads = self.gradients(*features(states, viewers), target)
        self.t += 1
        fix = np.sqrt(1 - 0.999 ** self.t) / (1 - 0.9 ** self.t)
        for p, m, v, g in zip(self.p, self.m, self.v, grads):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= (lr * fix * m / (np.sqrt(v) + 1e-8)).astype(np.float32)
        return loss

    def save(self, path):
        # write to the side, then swap, so a reader never sees half a file
        path = weights_path(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path + ".tmp", *self.p, goal=self.goal)
        os.replace(path + ".tmp.npz", path)

    @classmethod
    def load(cls, path):
        path = weights_path(path)
        if not os.path.exists(path):
            raise SystemExit(f"Can't find {path}. Trained networks belong in the weights folder.")
        with np.load(path) as f:
            goal = int(f["goal"]) if "goal" in f.files else 15
            return cls([f[k] for k in f.files if k != "goal"], goal)


# -------------------------------------------------------------------- bots
@njit(cache=True)
def expand(states, any_gold=False):
    """All legal moves of all states: (moves, afterstates, viewers, offsets, fixed).
    fixed[i] is the exact result if afterstate i ends the game, else -1."""
    buf = np.empty((MAX_MOVES, MOVE_LEN), np.int16)
    cap = 64 * len(states) + MAX_MOVES
    moves = np.empty((cap, MOVE_LEN), np.int16)
    after = np.empty((cap, STATE_LEN), np.int16)
    fixed = np.empty(cap, np.float32)
    viewers = np.empty(cap, np.int64)
    off = np.zeros(len(states) + 1, np.int64)
    n = 0
    for g in range(len(states)):
        k = legal_moves(states[g], buf, any_gold)
        if n + k > cap:
            cap = 2 * cap + k
            moves = np.concatenate((moves[:n], np.empty((cap - n, MOVE_LEN), np.int16)))
            after = np.concatenate((after[:n], np.empty((cap - n, STATE_LEN), np.int16)))
            fixed = np.concatenate((fixed[:n], np.empty(cap - n, np.float32)))
            viewers = np.concatenate((viewers[:n], np.empty(cap - n, np.int64)))
        for i in range(k):
            moves[n] = buf[i]
            after[n] = states[g]
            apply_move(after[n], buf[i])
            viewers[n] = states[g][TURN]
            fixed[n] = result(after[n], viewers[n]) if is_over(after[n]) else -1
            n += 1
        off[g + 1] = n
    return moves[:n], after[:n], viewers[:n], off, fixed[:n]


@njit(cache=True)
def heuristic_score(s, v):
    """Hand-written evaluation used by the baseline bot."""
    b = PLAYER + v * P_LEN
    h = 10.0 * s[b + P_PTS] + 0.3 * s[b + GOLD]
    for c in range(5):
        h += 4 * min(s[b + P_BON + c], 4) + 0.1 * s[b + c]
    best = np.zeros(3)                       # three most promising cards to work toward
    for i in range(15):
        card = s[BOARD + i] if i < 12 else s[b + P_RES + i - 12]
        if card >= N_CARDS:
            continue
        short = -s[b + GOLD]
        for c in range(5):
            short += max(0, COST[card, c] - s[b + P_BON + c] - s[b + c])
        x = (1.5 + 2.5 * POINTS[card]) / (1.0 + max(0, short))
        j = np.argmin(best)
        best[j] = max(best[j], x)
    for i in range(3):
        if s[NOB + i] != NO_NOBLE:
            miss = 0
            for c in range(5):
                miss += max(0, NOBLE[s[NOB + i], c] - s[b + P_BON + c])
            h += 6 / (1 + miss)
    return h + best.sum()


@njit(cache=True)
def _heuristic_batch(after, viewers):
    out = np.empty(len(after))
    for i in range(len(after)):
        out[i] = heuristic_score(after[i], viewers[i])
    return out


def _argmax(score, off):
    return np.array([a + np.argmax(score[a:b]) for a, b in zip(off[:-1], off[1:])])


class RandomBot:
    name = "random"

    def act(self, states, decks=None):
        moves, _, _, off, _ = expand(states)
        return moves[np.random.randint(off[:-1], off[1:])]


class HeuristicBot:
    name = "heuristic"

    def act(self, states, decks=None):
        moves, after, viewers, off, fixed = expand(states)
        score = _heuristic_batch(after, viewers)
        score[fixed >= 0] = (fixed[fixed >= 0] - 0.5) * 1e6
        return moves[_argmax(score, off)]


class ValueBot:
    """Plays the move whose resulting position the network likes best."""
    name = "agent"

    def __init__(self, net):
        self.net = net

    def score(self, states, any_gold=False):
        moves, after, viewers, off, fixed = expand(states, any_gold)
        val = self.net.value(after, viewers)
        return moves, after, viewers, off, np.where(fixed >= 0, fixed, val)

    def act(self, states, decks=None):
        moves, _, _, off, val = self.score(states)
        return moves[_argmax(val, off)]


def one_per_card(moves, order, limit=1):
    """Drop further ways of paying for the same card from a ranked list of move indices."""
    seen, out = {}, []
    for i in order:
        if moves[i][0] in (BUY, BUY_RESERVED):
            key = (int(moves[i][0]), int(moves[i][M_SLOT]), int(moves[i][M_NOBLE]) if limit > 1 else 0)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > limit:
                continue
        out.append(int(i))
    return out


class SearchBot(ValueBot):
    """ValueBot plus one reply of look-ahead: for its `top` best moves it samples
    `samples` possible card draws and assumes the opponent answers with their
    best move. Hidden cards are reshuffled first, so it does not cheat."""
    name = "agent+search"

    def __init__(self, net, top=6, samples=12, any_gold=False):
        """any_gold: also rate paying with more gold than needed (used for advice)."""
        super().__init__(net)
        self.top, self.samples, self.any_gold = top, samples, any_gold

    def act(self, states, decks):
        return np.stack([self._one(s, d)[0] for s, d in zip(states, decks)])

    def _one(self, s, deck):
        """Return (best move, estimated win probability)."""
        moves, order, est = self._rank(
            s, lambda after, v: _sample_children(after, deck, v, self.samples))
        return moves[order[0]], float(est[0])

    def analyze(self, s, pool, pool_n):
        """Rank moves in a position whose decks are unknown: pool[t, :pool_n[t]] are
        the tier-t cards nobody can see. Returns (moves, win probabilities), best first."""
        moves, order, est = self._rank(
            s, lambda after, v: _sample_pool(after, pool, pool_n, v, self.samples))
        return moves[order], est

    def compare(self, s, deck, played=None):
        """Like analyze, for a game in progress. `played`, the index of a move, is
        always included even if the network thinks little of it.
        Returns (move indices, win probabilities), best first."""
        _, order, est = self._rank(
            s, lambda after, v: _sample_children(after, deck, v, self.samples), played)
        return order, est

    def chance(self, s, deck, viewer):
        """Win probability of `viewer` in any position, knowing only what they can see.
        Looks one move ahead, like the hints, so the two agree."""
        if is_over(s):
            return result(s, viewer)
        if s[TURN] == viewer:
            return float(self.compare(s, deck)[1][0])
        _, _, _, off, reply = self.score(_sample_children(s[None], deck, viewer, self.samples))
        return 1 - float(np.mean([reply[a:b].max() for a, b in zip(off[:-1], off[1:])]))

    def outlook(self, s, pool, pool_n, viewer):
        """Win probability of `viewer` when the other player is to move and the decks
        are unknown (see analyze)."""
        _, _, _, off, reply = self.score(_sample_pool(s[None], pool, pool_n, viewer, self.samples))
        return 1 - float(np.mean([reply[a:b].max() for a, b in zip(off[:-1], off[1:])]))

    def _rank(self, s, sample, include=None):
        moves, after, _, _, val = self.score(s[None], self.any_gold)
        idx = np.argsort(-val, kind="stable")
        if self.any_gold:                        # at most two ways of paying per card
            idx = np.array(one_per_card(moves, idx, 2))
        idx = idx[:self.top]
        if include is not None and include not in idx:
            idx = np.append(idx, include)
        if include is None and (val[idx[0]] == 1.0 or len(moves) == 1):
            return moves, idx, val[idx].astype(float)
        est = np.where([is_over(after[i]) for i in idx], val[idx], np.nan).astype(float)
        open_ = [k for k in range(len(idx)) if np.isnan(est[k])]
        if open_:
            _, _, _, off, reply = self.score(sample(after[idx[open_]], s[TURN]))
            best = np.array([reply[a:b].max() for a, b in zip(off[:-1], off[1:])])
            est[open_] = 1 - best.reshape(len(open_), self.samples).mean(1)
        order = np.argsort(-est, kind="stable")
        return moves, idx[order], est[order]


@njit(cache=True)
def fill_from_pool(s, pool, pool_n, viewer):
    """Shuffle the unseen cards in place, then draw the opponent's face-down cards.
    What is left at the start of each row serves as the deck."""
    b = PLAYER + (1 - viewer) * P_LEN
    for t in range(3):
        n = pool_n[t]
        for i in range(n - 1, 0, -1):
            k = np.random.randint(0, i + 1)
            pool[t, i], pool[t, k] = pool[t, k], pool[t, i]
        for i in range(3):
            j = b + P_RES + i
            if s[b + P_HID + i] and s[j] < N_CARDS and TIER[s[j]] == t:
                n -= 1
                s[j] = pool[t, n]


@njit(cache=True)
def _sample_pool(after, pool, pool_n, viewer, samples):
    out = np.empty((len(after) * samples, STATE_LEN), np.int16)
    d = pool.copy()
    n = 0
    for i in range(len(after)):
        for _ in range(samples):
            out[n] = after[i]
            fill_from_pool(out[n], d, pool_n, viewer)
            deal(out[n], d)
            n += 1
    return out


@njit(cache=True)
def _sample_children(after, deck, viewer, samples):
    out = np.empty((len(after) * samples, STATE_LEN), np.int16)
    n = 0
    for i in range(len(after)):
        for _ in range(samples):
            out[n] = after[i]
            d = deck.copy()
            resample_hidden(out[n], d, viewer)
            deal(out[n], d)
            n += 1
    return out
