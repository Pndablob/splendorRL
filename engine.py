"""Two-player Splendor rules engine, compiled with Numba.

A state is a flat int16 array (layout below). A move is a row of MOVE_LEN ints:

    kind, d0..d5, slot, noble

where d0..d5 is the *net* change in the mover's tokens (discards and payments
included), so applying any move is the same simple operation.

`apply_move` is deterministic: a freshly exposed card is left as an
"unknown tier-t card" placeholder. `deal` then resolves the chance event. The
agent evaluates positions in between, so it can never peek at the deck.
"""
import numpy as np
from numba import njit

COLORS = ["white", "blue", "green", "red", "black", "gold"]
W, U, G, R, K, GOLD = range(6)

# tier: "color points white blue green red black"
_CARDS = {
    1: """K0 11110 K0 12110 K0 22010 K0 00131 K0 00210 K0 20200 K0 00300 K1 04000
          U0 10111 U0 10121 U0 10220 U0 01310 U0 10002 U0 00202 U0 00003 U1 00040
          W0 01111 W0 01211 W0 02201 W0 31001 W0 00021 W0 02002 W0 03000 W1 00400
          G0 11011 G0 11012 G0 01022 G0 13100 G0 21000 G0 02020 G0 00030 G1 00004
          R0 11101 R0 21101 R0 20102 R0 10013 R0 02100 R0 20020 R0 30000 R1 40000""",
    2: """K1 32200 K1 30302 K2 01420 K2 00530 K2 50000 K3 00006
          U1 02230 U1 02303 U2 53000 U2 20014 U2 05000 U3 06000
          W1 00322 W1 23030 W2 00142 W2 00053 W2 00050 W3 60000
          G1 30230 G1 23002 G2 42001 G2 05300 G2 00500 G3 00600
          R1 20023 R1 03023 R2 14200 R2 30005 R2 00005 R3 00060""",
    3: """K3 33530 K4 00070 K4 00363 K5 00073
          U3 30335 U4 70000 U4 63003 U5 73000
          W3 03353 W4 00007 W4 30036 W5 30007
          G3 53033 G4 07000 G4 36300 G5 07300
          R3 35303 R4 00700 R4 03630 R5 00730""",
}
_NOBLES = "44000 04400 00440 00044 40004 33300 03330 00333 30033 33003"

N_CARDS, NO_CARD, NO_NOBLE = 90, 93, 10     # ids 90..92 = unknown card of tier 0..2
COST = np.zeros((94, 5), np.int16)
POINTS = np.zeros(94, np.int16)
COLOR = np.full(94, -1, np.int16)
TIER = np.zeros(94, np.int16)
NOBLE = np.zeros((11, 5), np.int16)
_i = 0
for _t, _txt in _CARDS.items():
    _tok = _txt.split()
    for _head, _cost in zip(_tok[::2], _tok[1::2]):
        COLOR[_i], POINTS[_i], TIER[_i] = "WUGRK".index(_head[0]), int(_head[1]), _t - 1
        COST[_i] = [int(c) for c in _cost]
        _i += 1
TIER[90:93] = [0, 1, 2]
for _j, _n in enumerate(_NOBLES.split()):
    NOBLE[_j] = [int(c) for c in _n]
TIER_START = np.array([0, 40, 70, 90])

# ---- state layout ---------------------------------------------------------
BANK = 0                       # 6 token counts
PLAYER = 6                     # two blocks of P_LEN
P_TOK, P_BON, P_PTS, P_N, P_RES, P_HID, P_LEN = 0, 6, 11, 12, 13, 16, 19
BOARD = PLAYER + 2 * P_LEN     # 12 card ids, tier 1 first
NOB = BOARD + 12               # 3 noble ids
DECK = NOB + 3                 # cards left in each deck
TURN, PLY = DECK + 3, DECK + 4
GOAL = DECK + 5                # points that end the game (15, or 21 for long duels)
STATE_LEN = DECK + 6

MOVE_LEN = 9
TAKE, RESERVE, RESERVE_DECK, BUY, BUY_RESERVED, PASS = range(6)
M_SLOT, M_NOBLE = 7, 8
MAX_TOKENS, MAX_PLY = 10, 200
GOALS = (15, 21)
MAX_MOVES = 3000


@njit(cache=True)
def seed(n):
    """Seed Numba's own random generator."""
    np.random.seed(n)


@njit(cache=True)
def new_game(goal=15):
    """Return (state, decks). decks[t, :size] are the undealt cards of tier t."""
    s = np.zeros(STATE_LEN, np.int16)
    decks = np.zeros((3, 40), np.int16)
    s[BANK:BANK + 5] = 4
    s[GOAL] = goal
    s[BANK + GOLD] = 5
    for p in range(2):
        b = PLAYER + p * P_LEN
        s[b + P_RES:b + P_RES + 3] = NO_CARD
    for t in range(3):
        n = TIER_START[t + 1] - TIER_START[t]
        decks[t, :n] = TIER_START[t] + np.random.permutation(n)
        s[DECK + t] = n
        s[BOARD + 4 * t:BOARD + 4 * t + 4] = N_CARDS + t
    s[NOB:NOB + 3] = np.random.permutation(10)[:3]
    deal(s, decks)
    return s, decks


@njit(cache=True)
def deal(s, decks):
    """Replace every unknown-card placeholder with the next card of its deck."""
    for i in range(12):
        if N_CARDS <= s[BOARD + i] < NO_CARD:
            t = s[BOARD + i] - N_CARDS
            s[DECK + t] -= 1
            s[BOARD + i] = decks[t, s[DECK + t]]
    for p in range(2):
        for i in range(3):
            j = PLAYER + p * P_LEN + P_RES + i
            if N_CARDS <= s[j] < NO_CARD:
                t = s[j] - N_CARDS
                s[DECK + t] -= 1
                s[j] = decks[t, s[DECK + t]]


@njit(cache=True)
def _emit(s, b, out, n, kind, delta, slot, gain_color):
    """Append a move, once per noble that could visit (you pick one if several)."""
    found = False
    for i in range(3):
        nob = s[NOB + i]
        if nob == NO_NOBLE:
            continue
        ok = True
        for c in range(5):
            if s[b + P_BON + c] + (c == gain_color) < NOBLE[nob, c]:
                ok = False
                break
        if ok:
            found = True
            n = _write(out, n, kind, delta, slot, i)
    if not found:
        n = _write(out, n, kind, delta, slot, -1)
    return n


@njit(cache=True)
def _write(out, n, kind, delta, slot, noble):
    out[n, 0] = kind
    out[n, 1:7] = delta
    out[n, M_SLOT] = slot
    out[n, M_NOBLE] = noble
    return n + 1


@njit(cache=True)
def _emit_with_discards(s, b, out, n, first, kind, gain, slot):
    """Emit a token-gaining move with every distinct way to get back to 10."""
    total = 0
    for c in range(6):
        total += s[b + c] + gain[c]
    excess = total - MAX_TOKENS
    if excess <= 0:
        return _emit(s, b, out, n, kind, gain, slot, -1)
    d = np.zeros(6, np.int16)
    # enumerate discards as up to three non-decreasing colors (6 = "none")
    for x in range(6):
        for y in range(x, 6) if excess > 1 else range(6, 7):
            for z in range(y, 6) if excess > 2 else range(6, 7):
                d[:] = gain
                d[x] -= 1
                if y < 6:
                    d[y] -= 1
                if z < 6:
                    d[z] -= 1
                ok = True
                for c in range(6):
                    if s[b + c] + d[c] < 0:
                        ok = False
                if not ok:
                    continue
                dup = False       # different takes can have the same net effect
                for k in range(first, n):
                    same = out[k, 0] == kind and out[k, M_SLOT] == slot
                    for c in range(6):
                        same = same and out[k, 1 + c] == d[c]
                    if same:
                        dup = True
                        break
                if not dup:
                    n = _emit(s, b, out, n, kind, d, slot, -1)
    return n


@njit(cache=True)
def _emit_gold_swaps(s, b, out, n, kind, d, slot, color):
    """The same purchase with one or more colored tokens replaced by spare gold."""
    spare = s[b + GOLD] + d[GOLD]
    e = np.zeros(6, np.int16)
    for v in range(-d[0] + 1):
        for w in range(-d[1] + 1):
            for x in range(-d[2] + 1):
                for y in range(-d[3] + 1):
                    for z in range(-d[4] + 1):
                        k = v + w + x + y + z
                        if 0 < k <= spare:
                            e[:] = d
                            e[0] += v
                            e[1] += w
                            e[2] += x
                            e[3] += y
                            e[4] += z
                            e[GOLD] -= k
                            n = _emit(s, b, out, n, kind, e, slot, color)
    return n


@njit(cache=True)
def legal_moves(s, out, any_gold=False):
    """Write all legal moves into `out`, return how many there are. Cards are paid for
    with colored tokens first and gold for the rest; with any_gold, also in every way
    that spends extra gold to keep colored tokens. Bots and training leave that off."""
    b = PLAYER + s[TURN] * P_LEN
    n = 0
    d = np.zeros(6, np.int16)

    # buy: colored tokens first, gold covers the rest
    for i in range(15):
        card = s[BOARD + i] if i < 12 else s[b + P_RES + i - 12]
        if card >= N_CARDS:
            continue
        gold = 0
        for c in range(5):
            need = max(0, COST[card, c] - s[b + P_BON + c])
            pay = min(need, s[b + c])
            d[c] = -pay
            gold += need - pay
        if gold <= s[b + GOLD]:
            d[GOLD] = -gold
            kind, slot = (BUY, i) if i < 12 else (BUY_RESERVED, i - 12)
            n = _emit(s, b, out, n, kind, d, slot, COLOR[card])
            if any_gold and gold < s[b + GOLD]:
                n = _emit_gold_swaps(s, b, out, n, kind, d, slot, COLOR[card])

    # take different colors (three, or as many as are left)
    avail = 0
    for c in range(5):
        avail += s[BANK + c] > 0
    k = min(3, avail)
    first = n
    if k > 0:
        for mask in range(32):
            cnt, ok = 0, True
            for c in range(5):
                d[c] = (mask >> c) & 1
                cnt += d[c]
                ok = ok and d[c] <= s[BANK + c]
            d[GOLD] = 0
            if ok and cnt == k:
                n = _emit_with_discards(s, b, out, n, first, TAKE, d, 0)
    # take two of one color (needs four in the bank)
    for c in range(5):
        if s[BANK + c] >= 4:
            d[:] = 0
            d[c] = 2
            n = _emit_with_discards(s, b, out, n, first, TAKE, d, 0)

    # reserve
    room = False
    for i in range(3):
        room = room or s[b + P_RES + i] == NO_CARD
    if room:
        for i in range(15):
            d[:] = 0
            d[GOLD] = 1 if s[BANK + GOLD] > 0 else 0
            first = n
            if i < 12 and s[BOARD + i] < N_CARDS:
                n = _emit_with_discards(s, b, out, n, first, RESERVE, d, i)
            elif i >= 12 and s[DECK + i - 12] > 0:
                n = _emit_with_discards(s, b, out, n, first, RESERVE_DECK, d, i - 12)

    if n == 0:
        d[:] = 0
        n = _emit(s, b, out, n, PASS, d, 0, -1)
    return n


@njit(cache=True)
def apply_move(s, m):
    """Apply move m in place, leaving unknown cards for `deal` to resolve."""
    b = PLAYER + s[TURN] * P_LEN
    for c in range(6):
        s[b + c] += m[1 + c]
        s[BANK + c] -= m[1 + c]
    kind, slot = m[0], m[M_SLOT]
    card = NO_CARD
    if kind == BUY or kind == RESERVE:
        card = s[BOARD + slot]
        t = slot // 4
        s[BOARD + slot] = N_CARDS + t if s[DECK + t] > 0 else NO_CARD
    elif kind == BUY_RESERVED:
        card = s[b + P_RES + slot]
        s[b + P_RES + slot] = NO_CARD
        s[b + P_HID + slot] = 0
    elif kind == RESERVE_DECK:
        card = N_CARDS + slot

    if kind == BUY or kind == BUY_RESERVED:
        s[b + P_BON + COLOR[card]] += 1
        s[b + P_PTS] += POINTS[card]
        s[b + P_N] += 1
    elif kind == RESERVE or kind == RESERVE_DECK:
        for i in range(3):
            if s[b + P_RES + i] == NO_CARD:
                s[b + P_RES + i] = card
                s[b + P_HID + i] = kind == RESERVE_DECK
                break
    if m[M_NOBLE] >= 0:
        s[NOB + m[M_NOBLE]] = NO_NOBLE
        s[b + P_PTS] += 3
    s[TURN] = 1 - s[TURN]
    s[PLY] += 1


@njit(cache=True)
def is_over(s):
    """The round is completed before the game ends, so only player 0's turn counts."""
    if s[PLY] >= MAX_PLY:
        return True
    return s[TURN] == 0 and max(s[PLAYER + P_PTS], s[PLAYER + P_LEN + P_PTS]) >= s[GOAL]


@njit(cache=True)
def result(s, p):
    """1 / 0.5 / 0 for player p. Ties on points go to the player with fewer cards."""
    a, b = PLAYER + p * P_LEN, PLAYER + (1 - p) * P_LEN
    x = (s[a + P_PTS] - s[b + P_PTS]) * 100 - (s[a + P_N] - s[b + P_N])
    return 1.0 if x > 0 else (0.0 if x < 0 else 0.5)


@njit(cache=True)
def resample_hidden(s, decks, viewer):
    """Reshuffle everything `viewer` cannot see: both the decks and any cards
    the opponent reserved face-down. Used for look-ahead."""
    b = PLAYER + (1 - viewer) * P_LEN
    for t in range(3):
        n = s[DECK + t]
        for i in range(3):                      # pool the hidden cards
            j = b + P_RES + i
            if s[b + P_HID + i] and s[j] < N_CARDS and TIER[s[j]] == t:
                decks[t, n] = s[j]
                n += 1
        for i in range(n - 1, 0, -1):
            k = np.random.randint(0, i + 1)
            decks[t, i], decks[t, k] = decks[t, k], decks[t, i]
        for i in range(3):
            j = b + P_RES + i
            if s[b + P_HID + i] and s[j] < N_CARDS and TIER[s[j]] == t:
                n -= 1
                s[j] = decks[t, n]
