"""Play against the agent, watch bots play, train, and solve positions from
screenshots, all in your browser.

    python gui.py            # opens http://127.0.0.1:8765

Runs only on this computer and needs nothing beyond requirements.txt.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import stats
from agent import *

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = COLORS
KINDS = {"search": "Agent, looks ahead", "agent": "Agent, fast",
         "heuristic": "Rule-based bot", "random": "Random bot"}


class Problem(Exception):
    """Something to tell the user."""


def weight_files():
    names = [f for f in os.listdir(WEIGHTS_DIR) if f.endswith(".npz") and ".tmp." not in f]
    return sorted(names, key=lambda f: -os.path.getmtime(os.path.join(WEIGHTS_DIR, f)))


_goals = {}


def goal_of(name):
    """Which game length a weights file was trained for (remembered until it changes)."""
    path = os.path.join(WEIGHTS_DIR, name)
    key = (name, os.path.getmtime(path))
    if key not in _goals:
        try:
            _goals[key] = ValueNet.load(path).goal
        except Exception:                        # some other .npz file
            _goals[key] = None
    return _goals[key]


def weight_list():
    both = [{"name": f, "goal": goal_of(f)} for f in weight_files()]
    return [w for w in both if w["goal"]]


def load_net(name, goal):
    if not name:
        raise Problem(f"There are no weights for games to {goal} yet. Train some first.")
    if name not in weight_files():
        raise Problem(f"Can't find the weights file {name}.")
    net = ValueNet.load(os.path.join(WEIGHTS_DIR, name))
    if net.goal != goal:
        raise Problem(f"{name[:-4]} was trained for games to {net.goal}, not {goal}.")
    return net


def version(name):
    """Changes whenever a weights file is saved again, so old answers are not reused."""
    return name, os.path.getmtime(os.path.join(WEIGHTS_DIR, name))


def check_goal(x):
    if x not in GOALS:
        raise Problem("Games go to 15 or 21 points.")
    return x


# ------------------------------------------------------------------- playing
def card_json(card, hidden=False):
    if card == NO_CARD:
        return None
    if hidden or card >= N_CARDS:
        return {"tier": int(TIER[card]), "hidden": True}
    return {"id": int(card), "tier": int(TIER[card]), "color": int(COLOR[card]),
            "points": int(POINTS[card]), "cost": COST[card].tolist()}


def say(s, m):
    """Describe move m, made in state s, in plain words."""
    kind, slot, d = m[0], m[M_SLOT], m[1:7]
    b = PLAYER + s[TURN] * P_LEN

    def names(v):
        return ", ".join(f"{v[c]} {WORDS[c]}" for c in range(6) if v[c] > 0)

    def name(card):
        pts = f", {POINTS[card]} pt" if POINTS[card] else ""
        return f"a {WORDS[COLOR[card]]} card (tier {TIER[card] + 1}{pts})"

    if kind == TAKE:
        text = f"took {names(d) or 'nothing'}"
    elif kind == RESERVE:
        text = f"reserved {name(s[BOARD + slot])}"
    elif kind == RESERVE_DECK:
        text = f"reserved a face-down tier {slot + 1} card"
    elif kind == PASS:
        text = "passed"
    else:
        text = f"bought {name(s[BOARD + slot] if kind == BUY else s[b + P_RES + slot])}"
        if (d < 0).any():
            text += f" for {names(-d)}"
    if kind in (RESERVE, RESERVE_DECK) and d[GOLD] > 0:
        text += " and took 1 gold"
    if kind <= RESERVE_DECK and (d < 0).any():
        text += f", returned {names(-d)}"
    if m[M_NOBLE] >= 0:
        text += ", and a noble visited (+3)"
    return text


def present(text):
    """'took 1 red' -> 'take 1 red'"""
    for past, now in (("took", "take"), ("bought", "buy"), ("reserved", "reserve"),
                      ("returned", "return"), ("passed", "pass"),
                      (", and a noble visited", ", and get a noble")):
        text = text.replace(past, now)
    return text


def describe(s, moves):
    """Text for each move, naming the noble where that is the only difference."""
    plain = [present(say(s, m)) for m in moves]
    out = []
    for text, m in zip(plain, moves):
        if m[M_NOBLE] >= 0 and plain.count(text) > 1:
            need = NOBLE[s[NOB + m[M_NOBLE]]]
            text += ": the " + " ".join(f"{need[c]} {WORDS[c]}" for c in range(5) if need[c]) + " one"
        out.append(text)
    return out


class Game:
    def __init__(self, seats, position=None, goal=15):
        """seats: two of {"kind": "human" | a key of KINDS, "weights": file}."""
        goal = check_goal(position.get("goal", 15) if position else goal)
        if len(seats) != 2 or any(x["kind"] not in ("human", *KINDS) for x in seats):
            raise Problem("Choose who plays each side.")
        if all(x["kind"] == "human" for x in seats):
            raise Problem("Choose a bot for at least one side.")
        self.human = next((p for p in (0, 1) if seats[p]["kind"] == "human"), None)
        self.names, self.bots = [], []
        for x in seats:
            kind = x["kind"]
            if kind == "human":
                bot, name = None, "You"
            elif kind == "heuristic":
                bot, name = HeuristicBot(), KINDS[kind]
            elif kind == "random":
                bot, name = RandomBot(), KINDS[kind]
            else:
                net = load_net(x.get("weights"), goal)
                bot = SearchBot(net) if kind == "search" else ValueBot(net)
                name = f"Agent ({x['weights'][:-4]})"
            self.bots.append(bot)
            self.names.append(name)
        if self.names[0] == self.names[1]:
            self.names = [self.names[0] + ", first", self.names[1] + ", second"]
        if position is None:
            self.s, self.decks = new_game(goal)
        else:                                    # one random layout of the unseen cards
            self.s, self.decks, pool_n, _ = build_state(position)
            viewer = self.human if self.human is not None else int(self.s[TURN])
            fill_from_pool(self.s, self.decks, pool_n, viewer)
            deal(self.s, self.decks)             # cards still to be turned up
        self.fresh = position is None
        ply = int(self.s[PLY])
        self.first_ply = ply - ply % 2           # turns are counted from here
        self.hist = []                           # (state, move, decks) of every move
        self.log = []
        self.last = None
        self.mine = []                           # (state, decks, move index) of your moves
        self.ratings = {}
        self.chances = {}

    def moves(self):
        return expand(self.s[None], True)[0]     # you may pay with extra gold

    def play(self, m):
        s, p = self.s, int(self.s[TURN])
        self.hist.append((s.copy(), m.copy(), self.decks.copy()))
        self.log.append({"player": p, "text": say(s, m)})
        board = m[0] in (BUY, RESERVE)
        apply_move(s, m)
        deal(s, self.decks)
        self.last = {"player": p, "slot": int(m[M_SLOT]) if board else None}

    def moves_made(self):
        return [(s, m) for s, m, _ in self.hist]

    def round(self):
        """The current turn number; both players' moves make one turn."""
        ply = int(self.s[PLY]) - self.first_ply
        return (ply - 1 if is_over(self.s) else ply) // 2 + 1

    def chance(self, weights):
        """The chance to win of you (or of the first player, if you only watch) in every
        position so far, judged from what that player can see."""
        me = self.human if self.human is not None else 0
        # the few most promising moves are enough here, and keep this quick
        bot = SearchBot(load_net(weights, int(self.s[GOAL])), top=6, samples=40,
                        any_gold=True)
        known = self.chances.setdefault(version(weights), [])
        states = [(s, d) for s, _, d in self.hist] + [(self.s, self.decks)]
        for s, decks in states[len(known):]:
            known.append(float(bot.chance(s, decks, me)))
        return known

    def stats(self, weights):
        s, goal = self.s, int(self.s[GOAL])
        me = self.human if self.human is not None else 0
        over, usual = bool(is_over(s)), stats.load_usual(goal)
        points, cards = [[0], [0]], [[0], [0]]
        for p in (0, 1):
            b = PLAYER + p * P_LEN
            first = self.hist[0][0] if self.hist else s
            points[p][0], cards[p][0] = int(first[b + P_PTS]), int(first[b + P_N])
        for state, m, _ in self.hist:
            p, a = int(state[TURN]), state.copy()
            apply_move(a, m)                     # before new cards are turned up
            b = PLAYER + p * P_LEN
            points[p].append(int(a[b + P_PTS]))
            cards[p].append(int(a[b + P_N]))
        now = [stats.measure(self.moves_made(), s, p) for p in (me, 1 - me)]
        out = {"names": [self.names[me], self.names[1 - me]], "turns": self.round(),
               "over": over, "human": self.human is not None, "now": now,
               "points": [points[me], points[1 - me]], "cards": [cards[me], cards[1 - me]],
               "chance": self.chance(weights), "usual": usual, "rows": stats.ROWS,
               "percent": sorted(stats.PERCENT), "tips": []}
        if over and self.human is not None and self.fresh and now[0]:
            out["tips"] = stats.insights(now[0], usual)
        return out

    def human_move(self, index, ply):
        moves = self.moves()
        if (is_over(self.s) or self.s[TURN] != self.human or ply != self.s[PLY]
                or not 0 <= index < len(moves)):
            raise Problem("That move is no longer available.")
        self.mine.append((self.s.copy(), self.decks.copy(), index))
        self.play(moves[index])

    def bot_move(self):
        bot = self.bots[self.s[TURN]]
        if bot is not None and not is_over(self.s):
            self.play(bot.act(self.s[None], self.decks[None])[0])

    def advisor(self, weights):
        return SearchBot(load_net(weights, int(self.s[GOAL])), top=12, samples=40, any_gold=True)

    def hint(self, weights):
        if self.s[TURN] != self.human or is_over(self.s):
            raise Problem("Hints work on your turn.")
        order, chance = self.advisor(weights).compare(self.s, self.decks)
        rate, moves = dict(zip(order, chance)), self.moves()
        order = one_per_card(moves, order)[:3]
        return {"ply": int(self.s[PLY]),
                "moves": [{"index": i, "text": t, "chance": float(rate[i])} for i, t in
                          zip(order, describe(self.s, moves[order]))]}

    def review(self, weights):
        """Compare each of your moves with the best one the agent sees. Uses only what
        you could see at the time, and remembers the answers."""
        out, bot = [], None
        load_net(weights, int(self.s[GOAL]))     # complains if the choice is not usable
        name, weights = weights, version(weights)
        for k, (s, decks, played) in enumerate(self.mine):
            if (k, weights) not in self.ratings:
                bot = bot or self.advisor(name)
                order, chance = bot.compare(s, decks, played)
                moves = expand(s[None], True)[0]
                texts = describe(s, moves)
                self.ratings[k, weights] = {
                    "turn": (int(s[PLY]) - self.first_ply) // 2 + 1, "text": texts[played],
                    "chance": float(chance[list(order).index(played)]),
                    "best": texts[order[0]], "bestChance": float(chance[0]),
                    "same": bool(order[0] == played), "options": len(moves)}
            out.append(self.ratings[k, weights])
        return {"moves": out}

    def json(self):
        s, players = self.s, []
        for p in range(2):
            b = PLAYER + p * P_LEN
            # cards the opponent reserved face-down never leave the server
            hide = [self.human is not None and p != self.human and bool(s[b + P_HID + i])
                    for i in range(3)]
            players.append({
                "name": self.names[p], "tokens": s[b:b + 6].tolist(),
                "bonus": s[b + P_BON:b + P_BON + 5].tolist(),
                "points": int(s[b + P_PTS]), "cards": int(s[b + P_N]),
                "reserved": [card_json(s[b + P_RES + i], hide[i]) for i in range(3)]})
        over = bool(is_over(s))
        mine = not over and s[TURN] == self.human
        return {
            "bank": s[BANK:BANK + 6].tolist(),
            "nobles": [None if n == NO_NOBLE else NOBLE[n].tolist() for n in s[NOB:NOB + 3]],
            "board": [card_json(c) for c in s[BOARD:BOARD + 12]],
            "decks": s[DECK:DECK + 3].tolist(), "players": players,
            "goal": int(s[GOAL]), "round": self.round(), "turn": int(s[TURN]), "ply": int(s[PLY]), "human": self.human, "over": over,
            "result": float(result(s, 0)) if over else None,
            "moves": self.moves().tolist() if mine else [],
            "log": self.log, "last": self.last}


# ------------------------------------------------------------------- solving
def build_state(pos):
    """Turn the solver form into (state, unseen cards, how many per tier, notes).
    The bank follows from the players' tokens. A game entered from its first move
    also gives exact deck sizes; otherwise they are estimated.
    On the board, 90 + tier means a card that has not been turned up yet."""
    s = np.zeros(STATE_LEN, np.int16)
    s[GOAL] = check_goal(pos.get("goal", 15))
    notes = []
    me = 0 if pos.get("first") == "you" else 1
    turn = 1 - me if pos.get("turn") == "opponent" else me

    def numbers(v, n, top, what):
        v = [int(x or 0) for x in v]
        if len(v) != n or min(v) < 0 or max(v) > top:
            raise Problem(f"Check the {what}.")
        return v

    seen = []

    def card_id(x):
        if x is None:
            return NO_CARD
        x = int(x)
        if not 0 <= x < NO_CARD:
            raise Problem("Unknown card.")
        if x < N_CARDS:
            if x in seen:
                raise Problem(f"The same {WORDS[COLOR[x]]} tier {TIER[x] + 1} card is in two places.")
            seen.append(x)
        return x

    if len(pos["board"]) != 12 or len(pos["nobles"]) != 3:
        raise Problem("The board is incomplete.")
    for i, x in enumerate(pos["board"]):
        x = card_id(x)
        if x != NO_CARD and TIER[x] != i // 4:
            raise Problem("A card is in the wrong row.")
        s[BOARD + i] = x
    if all(x is None or x >= N_CARDS for x in pos["board"]):
        raise Problem("Add the cards on the board first.")
    nobles = [NO_NOBLE if x is None else int(x) for x in pos["nobles"]]
    real = [n for n in nobles if n != NO_NOBLE]
    if len(set(real)) != len(real) or any(not 0 <= n < 10 for n in real):
        raise Problem("Check the nobles: one appears twice.")
    s[NOB:NOB + 3] = nobles

    hidden = np.zeros(3, int)
    for key, p in (("you", me), ("opponent", 1 - me)):
        b, x = PLAYER + p * P_LEN, pos[key]
        who = "your" if key == "you" else "the opponent's"
        s[b:b + 6] = numbers(x["tokens"], 6, 5, f"{who} tokens".strip())
        if s[b:b + 6].sum() > MAX_TOKENS:
            raise Problem(f"{who.capitalize()} tokens add up to more than ten.")
        s[b + P_BON:b + P_BON + 5] = numbers(x["bonus"], 5, 18, f"{who} cards")
        s[b + P_N] = s[b + P_BON:b + P_BON + 5].sum()
        s[b + P_PTS] = numbers([x["points"]], 1, 40, f"{who} points")[0]
        s[b + P_RES:b + P_RES + 3] = NO_CARD
        for i, c in enumerate(x["reserved"][:3]):
            c = card_id(c)
            if N_CARDS <= c < NO_CARD:           # face-down: only its tier is known
                if key == "you":
                    raise Problem("Choose which card you reserved.")
                hidden[c - N_CARDS] += 1
                s[b + P_HID + i] = 1
            s[b + P_RES + i] = c
    for c in range(6):
        left = (5 if c == GOLD else 4) - s[PLAYER + c] - s[PLAYER + P_LEN + c]
        if left < 0:
            raise Problem(f"The players hold more {WORDS[c]} tokens than exist "
                          f"({5 if c == GOLD else 4} in a two-player game).")
        s[BANK + c] = left

    # everything not in view could be in a deck, face-down, or already bought
    pool, pool_n = np.zeros((3, 40), np.int16), np.zeros(3, np.int64)
    bought = int(s[PLAYER + P_N] + s[PLAYER + P_LEN + P_N])
    gone = {int(x) for x in pos.get("gone") or [] if 0 <= x < N_CARDS} - set(seen)
    tracked = pos.get("ply") is not None and len(gone) == bought
    for t in range(3):
        unseen = [i for i in range(TIER_START[t], TIER_START[t + 1]) if i not in seen and i not in gone]
        pool[t, :len(unseen)], pool_n[t] = unseen, len(unseen)
        if hidden[t] > len(unseen):
            raise Problem("Too many face-down cards.")
        row = s[BOARD + 4 * t:BOARD + 4 * t + 4]
        waiting = int((row == N_CARDS + t).sum())
        if waiting > len(unseen) - hidden[t]:
            row[row == N_CARDS + t] = NO_CARD
            waiting = 0
        if waiting and turn == me:
            notes.append(f"Add the new tier {t + 1} card for better advice.")
        if tracked:
            s[DECK + t] = len(unseen) - hidden[t]
        elif (row == NO_CARD).any():
            notes.append(f"Tier {t + 1} has an empty space, so its deck is treated as used up.")
        else:                                    # average deck use seen in self-play
            drawn = (6.2, 5.2, 4.1)[t] + (0.6, 0.26, 0.15)[t] * bought
            size = TIER_START[t + 1] - TIER_START[t]
            s[DECK + t] = min(max(waiting, round(size - drawn)), len(unseen) - hidden[t])
    k = 0                                        # any stand-in of the right tier will do
    b = PLAYER + (1 - me) * P_LEN
    for i in range(3):
        if s[b + P_HID + i]:
            t = s[b + P_RES + i] - N_CARDS
            s[b + P_RES + i] = pool[t, k]
            k += 1
    held = sum(int(s[PLAYER + p * P_LEN:PLAYER + p * P_LEN + 6].sum()) for p in (0, 1))
    kept = sum(int(s[PLAYER + p * P_LEN + P_RES + i] != NO_CARD) for p in (0, 1) for i in range(3))
    ply = int(1.85 * bought + 0.35 * held + 1.85 * kept)     # rough stage of the game
    if tracked and int(pos["ply"]) % 2 == turn:
        ply = max(0, int(pos["ply"]))
    s[PLY] = min(ply - ply % 2 + turn, MAX_PLY - 20 + turn)
    s[TURN] = turn
    if is_over(s):
        raise Problem(f"This game is already over: someone has {s[GOAL]} points and the "
                      "round is complete.")
    return s, pool, pool_n, notes


def solve(pos, weights, count=6):
    """Your best moves, or just your chances while the opponent is to move."""
    s, pool, pool_n, notes = build_state(pos)
    bot = SearchBot(load_net(weights, int(s[GOAL])), top=12, samples=40, any_gold=True)
    if pos.get("turn") == "opponent":
        me = 1 - int(s[TURN])
        return {"moves": [], "chance": bot.outlook(s, pool, pool_n, me), "notes": notes}
    moves, chance = bot.analyze(s, pool, pool_n)
    keep = one_per_card(moves, range(len(moves)))
    moves, chance = moves[keep], chance[keep]
    out = [{"text": text, "chance": float(p), "move": m.tolist(),
            "slot": int(m[M_SLOT]) if m[0] in (BUY, RESERVE) else None}
           for m, p, text in zip(moves, chance, describe(s, moves[:count]))]
    return {"moves": out, "chance": float(chance[0]), "notes": notes}


def read_image(data):
    try:
        import cv2
        import reader
    except ImportError:
        raise Problem("Reading screenshots needs OpenCV: pip install opencv-python-headless, "
                      "then restart gui.py.")
    img = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise Problem("That file is not an image I can open.")
    return reader.read_board(img)


# ------------------------------------------------------------------ training
LINE = re.compile(r"([\d.]+) min\s+(\d+) games\s+vs .+?\s+([\d.]+)% \+/- ([\d.]+)%")


class Trainer:
    LOG = os.path.join(HERE, "training_log.txt")
    STOP = os.path.join(HERE, "stop_training")

    def __init__(self):
        self.proc, self.info, self.t0, self.t1, self.stopping = None, None, 0, 0, False
        self.gpu = None                          # None = still checking
        threading.Thread(target=self._find_gpu, daemon=True).start()

    def _find_gpu(self):
        code = ("import torch as t;print('cuda '+t.cuda.get_device_name(0) if t.cuda.is_available()"
                " else 'mps Apple GPU' if t.backends.mps.is_available() else 'none')")
        try:
            out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                                 text=True, timeout=120)
            word = out.stdout.strip() if out.returncode == 0 else "missing"
        except (OSError, subprocess.TimeoutExpired):
            word = "missing"
        self.gpu = word

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, o):
        if self.running():
            raise Problem("Training is already running.")
        out = str(o["out"]).strip()
        out = out if out.endswith(".npz") else out + ".npz"
        if not re.fullmatch(r"[\w][\w -]*\.npz", out):
            raise Problem("Use only letters, numbers, spaces, - and _ in the name.")
        resume = o.get("resume") or None
        if resume and resume not in weight_files():
            raise Problem(f"Can't find the weights file {resume}.")
        goal = check_goal(o.get("goal", 15))
        replaces = out != resume or goal_of(resume) != goal
        if os.path.exists(os.path.join(WEIGHTS_DIR, out)) and replaces and not o.get("overwrite"):
            return {"exists": out}
        amount, lr, by_games = float(o["amount"]), float(o["lr"]), o.get("unit") == "games"
        if not (0 < amount <= 1e9 and 0 < lr < 1):
            raise Problem("Check how long to train and the learning rate.")
        amount = max(1, int(amount)) if by_games else amount
        partners, bench = [x for x in o.get("opponents", []) if x], o.get("benchmark") or None
        for f in partners + [bench]:
            if f and f != "past" and (f not in weight_files() or goal_of(f) != goal):
                raise Problem(f"{f} is not a weights file for games to {goal}.")
        if os.path.exists(self.STOP):
            os.remove(self.STOP)
        script = "train_gpu.py"
        cmd = [sys.executable, "-u", script,
               "--total-games" if by_games else "--minutes", str(amount), "--lr", str(lr),
               "--points", str(goal), "--out", out, "--eval-every", "1" if by_games else str(min(2, max(0.25, amount / 20))),
               "--stop-file", self.STOP]
        if not o.get("gpu"):
            cmd += ["--device", "cpu"]
        if o.get("games"):
            cmd += ["--games", str(int(o["games"]))]
        if o.get("overwrite"):                   # already confirmed on the page
            cmd.append("--overwrite")
        if partners:
            cmd += ["--opponents", *partners]
        if bench:
            cmd += ["--benchmark", bench]
        if not resume and o.get("size") in ("2", "3"):
            cmd += ["--size", o["size"]]
        if resume:
            cmd += ["--resume", resume]
        # its own process group, so Ctrl+C on the GUI does not cut a save short
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        with open(self.LOG, "w") as log:
            self.proc = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=log, **group)
        self.info = {"out": out, "goal": goal, "amount": amount, "unit": "games" if by_games else "minutes",
                     "against": bench[:-4] if bench else "rule-based bot",
                     "device": "GPU" if o.get("gpu") else "CPU"}
        self.t0, self.t1, self.stopping = time.time(), 0, False
        return self.status()

    def stop(self):
        """Ask the trainer to save and finish after the current batch of games."""
        if self.running():
            open(self.STOP, "w").close()
            self.stopping = True
        return self.status()

    def status(self):
        running = self.running()
        if not running and self.proc is not None and not self.t1:
            self.t1 = time.time()
        text = ""
        if self.info and os.path.exists(self.LOG):
            with open(self.LOG, errors="replace") as f:
                text = f.read()
        points = [[float(a), int(b), float(c), float(d)] for a, b, c, d in LINE.findall(text)]
        failed = not running and self.proc is not None and self.proc.returncode != 0
        return {"running": running, "stopping": running and self.stopping, "failed": failed,
                "elapsed": ((self.t1 or time.time()) - self.t0) / 60 if self.info else 0,
                "info": self.info, "points": points, "log": text[-6000:], "gpu": self.gpu}


# -------------------------------------------------------------------- server
class App:
    def __init__(self):
        self.lock = threading.Lock()
        self.game = None
        self.trainer = Trainer()

    def call(self, path, o):
        if path == "/api/train":
            return self.trainer.status()
        if path == "/api/train/start":
            return self.trainer.start(o)
        if path == "/api/train/stop":
            return self.trainer.stop()
        if path == "/api/weights":
            return {"weights": weight_list()}
        if path == "/api/cards":
            return {"cards": [card_json(i) for i in range(N_CARDS)], "nobles": NOBLE[:10].tolist()}
        if path == "/api/read":
            return read_image(o["image"])
        with self.lock:                          # one game action at a time
            if path == "/api/new":
                self.game = Game(o["seats"], o.get("position"), o.get("goal", 15))
            elif path == "/api/solve":
                return solve(o["position"], o["weights"])
            elif path not in ("/api/state", "/api/move", "/api/bot", "/api/hint", "/api/review",
                              "/api/stats"):
                raise Problem("Unknown request.")
            if self.game is None:
                return {"none": True}
            if path == "/api/move":
                self.game.human_move(int(o["index"]), int(o["ply"]))
            elif path == "/api/bot" and int(o["ply"]) == self.game.s[PLY]:
                self.game.bot_move()
            elif path == "/api/hint":
                return self.game.hint(o["weights"])
            elif path == "/api/review":
                return self.game.review(o["weights"])
            elif path == "/api/stats":
                return self.game.stats(o["weights"])
            return self.game.json()

    def warm_up(self):
        with self.lock:
            g = Game([{"kind": "heuristic"}, {"kind": "random"}])
            g.bot_move()
            SearchBot(ValueNet())._one(g.s, g.decks)
            print("Ready.", flush=True)


def handler(app, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in hosts or self.path != "/":
                return self.send(404, b"Not found", "text/plain")
            with open(os.path.join(HERE, "gui.html"), "rb") as f:
                self.send(200, f.read(), "text/html; charset=utf-8")

        def do_POST(self):
            # only this page may give orders, not other sites open in the browser
            if (self.headers.get("Host") not in hosts
                    or self.headers.get("Content-Type") != "application/json"):
                return self.send(403, b"{}", "application/json")
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if size > 60_000_000:
                    raise Problem("That image is too large.")
                code, out = 200, app.call(self.path, json.loads(self.rfile.read(size) or b"{}"))
            except Problem as e:
                code, out = 400, {"error": str(e)}
            except (KeyError, IndexError, AttributeError, ValueError, TypeError) as e:
                code, out = 400, {"error": f"Something in that request was not valid ({e})."}
            self.send(code, json.dumps(out).encode(), "application/json")

        def log_message(self, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    stray = [f for f in os.listdir(HERE) if f.endswith(".npz")]
    if stray:
        print("Move these into the weights folder to use them:", ", ".join(stray))
    app = App()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(app, args.port))
    except OSError:
        sys.exit(f"Port {args.port} is in use. Is the GUI already open? "
                 f"Otherwise try --port {args.port + 1}")
    server.daemon_threads = True
    url = f"http://127.0.0.1:{args.port}"
    print(f"Splendor is at {url}  (Ctrl+C here to quit)\n"
          "Preparing the engine; the first time takes about half a minute...", flush=True)
    threading.Thread(target=app.warm_up, daemon=True).start()
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if app.trainer.running():
            app.trainer.stop()
            print("\nTraining will save its weights and stop shortly.")


if __name__ == "__main__":
    main()
