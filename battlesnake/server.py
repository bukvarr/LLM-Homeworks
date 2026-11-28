"""Змейка для Battlesnake. Ответ на /move должен уложиться в 500 мс на одном ядре."""

import heapq
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Имя аккаунта на Battlesnake.
AUTHOR = "bukvarr"

# Веса для перебора. Их имеет смысл крутить по одной и смотреть дуэли.
AREA = 10.0
ENEMY = 6.0
FOOD_NEAR = 8.0
HUNGER = 55
HAZARD_PENALTY = 40.0

DIRS = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
}


def rules_name(game):
    rules = game.get("ruleset") or {}
    name = str(rules.get("name") or "")
    board_map = str(game.get("map") or "")
    return (name + " " + board_map).lower()


def step(x, y, dx, dy, width, height, wrapped):
    nx = x + dx
    ny = y + dy
    if wrapped:
        return nx % width, ny % height
    if nx < 0 or ny < 0 or nx >= width or ny >= height:
        return None
    return nx, ny


def cells(points):
    return {(p["x"], p["y"]) for p in points}


def neighbors(x, y, width, height, wrapped):
    found = []
    for name, (dx, dy) in DIRS.items():
        nxt = step(x, y, dx, dy, width, height, wrapped)
        if nxt is not None:
            found.append((name, nxt))
    return found


def point(part):
    return part["x"], part["y"]


def stacked_tail(body):
    if len(body) < 2:
        return False
    return point(body[-1]) == point(body[-2])


def food_touch(head, foods, width, height, wrapped):
    for _, nxt in neighbors(head[0], head[1], width, height, wrapped):
        if nxt in foods:
            return True
    return False


def after_body(body, nxt, ate, constrictor):
    new = [{"x": nxt[0], "y": nxt[1]}] + body
    if ate or constrictor or len(body) < 2:
        return new
    return new[:-1]


def enter_at(body, skip):
    times = {}
    size = len(body)
    for index, part in enumerate(body):
        cell = point(part)
        if cell in skip:
            continue
        when = size - index
        if when > times.get(cell, 0):
            times[cell] = when
    return times


def hard_cells(bodies, skip):
    blocked = set()
    for body in bodies:
        for part in body:
            cell = point(part)
            if cell not in skip:
                blocked.add(cell)
    return blocked


def bfs(starts, hard, timed, width, height, wrapped):
    dist = {}
    heap = []
    for start in starts:
        if start in hard:
            continue
        if timed.get(start, 0) > 0:
            continue
        dist[start] = 0
        heapq.heappush(heap, (0, start[0], start[1]))
    while heap:
        current, x, y = heapq.heappop(heap)
        if dist.get((x, y)) != current:
            continue
        for _, nxt in neighbors(x, y, width, height, wrapped):
            if nxt in hard:
                continue
            nd = current + 1
            if nd < timed.get(nxt, 0):
                continue
            old = dist.get(nxt)
            if old is None or nd < old:
                dist[nxt] = nd
                heapq.heappush(heap, (nd, nxt[0], nxt[1]))
    return dist


def split_zone(our_dist, enemy_dist):
    ours = 0
    theirs = 0
    for cell in set(our_dist) | set(enemy_dist):
        left = our_dist.get(cell)
        right = enemy_dist.get(cell)
        if left is not None and (right is None or left < right):
            ours += 1
        elif right is not None and (left is None or right < left):
            theirs += 1
    return ours, theirs


def closest_food(dist, foods, budget, enemy_dist, safe_only):
    best = None
    for food in foods:
        d = dist.get(food)
        if d is None or d > budget:
            continue
        if safe_only:
            other = enemy_dist.get(food)
            if other is not None and other <= d:
                continue
        if best is None or d < best:
            best = d
    return best


def enemy_options(snake, foods, constrictor, width, height, wrapped):
    body = snake.get("body") or []
    if not body:
        return []
    length = int(snake.get("length") or len(body))
    own = {point(part) for part in body}
    tail_cell = point(body[-1])
    tail_goes = (not constrictor) and (not stacked_tail(body)) and (not food_touch(point(body[0]), foods, width, height, wrapped))
    if tail_goes:
        own.discard(tail_cell)
    options = []
    for name, nxt in neighbors(point(body[0])[0], point(body[0])[1], width, height, wrapped):
        eating = (not constrictor) and (nxt in foods)
        blocked = set(own)
        if eating or not tail_goes:
            blocked.add(tail_cell)
        if nxt in blocked:
            continue
        post = after_body(body, nxt, eating, constrictor)
        options.append((name, nxt, eating, post, length + (1 if eating else 0)))
    return options


def rate(nxt, eating, our_body, our_length, health, enemy_posts, foods, hazards, hazard_damage, constrictor, width, height, wrapped):
    if (not constrictor) and health <= 1 and not eating:
        return -100000
    if nxt in hazards and not constrictor:
        if health <= 1 + hazard_damage and not eating:
            return -100000

    enemy_heads = []
    enemy_bodies = []
    crash = 0
    survived = set()
    for head, post, length in enemy_posts:
        enemy_bodies.append(post)
        enemy_heads.append(head)
        if head == nxt:
            if length >= our_length:
                return -100000
            crash += 180
            survived.add(nxt)

    our_timed = enter_at(our_body, {nxt})
    enemy_hard = hard_cells(enemy_bodies, survived)
    our_hard = hard_cells([our_body], {nxt})
    our_dist = bfs([nxt], enemy_hard, our_timed, width, height, wrapped)
    enemy_dist = bfs(enemy_heads, our_hard, {}, width, height, wrapped)
    ours, theirs = split_zone(our_dist, enemy_dist)
    score = AREA * ours - ENEMY * theirs + crash

    if ours < our_length:
        score -= 2500 + 40 * (our_length - ours)

    if nxt in hazards and not constrictor:
        score -= HAZARD_PENALTY

    if not constrictor and foods:
        budget = 99 if eating else max(0, health - 1)
        safe = closest_food(our_dist, foods, budget, enemy_dist, True)
        any_food = closest_food(our_dist, foods, budget, enemy_dist, False)
        hungry = health < HUNGER
        if safe is not None and (hungry or safe <= 2):
            weight = FOOD_NEAR * (2 if health < 20 else 1) if hungry else 4
            score += weight * (16 - safe)
        elif any_food is not None and hungry:
            score += FOOD_NEAR * 0.35 * (16 - any_food)
        if eating and hungry:
            score += 30
    return score


def choose(data):
    game = data.get("game") or {}
    board = data["board"]
    you = data["you"]
    width = int(board["width"])
    height = int(board["height"])
    label = rules_name(game)
    wrapped = "wrapped" in label
    constrictor = "constrictor" in label
    settings = (game.get("ruleset") or {}).get("settings") or {}
    hazard_damage = int(settings.get("hazardDamagePerTurn") or 14)

    foods = cells(board.get("food") or [])
    hazards = cells(board.get("hazards") or [])
    body = you.get("body") or [you["head"]]
    health = int(you.get("health") or 100)
    length = int(you.get("length") or len(body))
    you_id = you.get("id")
    others = [snake for snake in board.get("snakes") or [] if snake.get("id") != you_id]
    head = point(body[0])

    foreign = set()
    for snake in others:
        other = snake.get("body") or []
        if not other:
            continue
        for part in other:
            foreign.add(point(part))
        tail_goes = (not constrictor) and (not stacked_tail(other)) and (not food_touch(point(other[0]), foods, width, height, wrapped))
        if tail_goes:
            foreign.discard(point(other[-1]))

    our_steps = []
    for name, nxt in neighbors(head[0], head[1], width, height, wrapped):
        eating = (not constrictor) and (nxt in foods)
        post = after_body(body, nxt, eating, constrictor)
        own = {point(part) for part in body}
        if (not constrictor) and (not eating) and (not stacked_tail(body)) and len(body) >= 2:
            own.discard(point(body[-1]))
        if nxt in own or nxt in foreign:
            continue
        our_steps.append((name, nxt, eating, post, length + (1 if eating else 0)))

    if not our_steps:
        return "up"

    plans = []
    for snake in others:
        options = enemy_options(snake, foods, constrictor, width, height, wrapped)
        if options:
            plans.append(options)

    best_name = our_steps[0][0]
    best_score = None
    single = plans[0] if len(plans) == 1 else None

    for name, nxt, eating, post, new_length in our_steps:
        if single is not None:
            score = None
            for _, e_nxt, _, e_post, e_len in single:
                reply = rate(
                    nxt, eating, post, new_length, health,
                    [(e_nxt, e_post, e_len)],
                    foods, hazards, hazard_damage, constrictor, width, height, wrapped,
                )
                if score is None or reply < score:
                    score = reply
        else:
            posts = []
            for options in plans:
                pick = options[0]
                pick_dist = abs(pick[1][0] - nxt[0]) + abs(pick[1][1] - nxt[1])
                for option in options:
                    dist = abs(option[1][0] - nxt[0]) + abs(option[1][1] - nxt[1])
                    if dist < pick_dist:
                        pick = option
                        pick_dist = dist
                posts.append((pick[1], pick[3], pick[4]))
            # Столкновение проверяю по всем ходам, не только по ближайшему.
            for options in plans:
                for _, e_nxt, _, _, e_len in options:
                    if e_nxt == nxt and e_len >= new_length:
                        posts = [(e_nxt, after_body([], e_nxt, False, False), e_len)]
                        break
            score = rate(
                nxt, eating, post, new_length, health, posts,
                foods, hazards, hazard_damage, constrictor, width, height, wrapped,
            )
        if best_score is None or score > best_score:
            best_score = score
            best_name = name
    return best_name


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, payload):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send(
            200,
            {
                "apiversion": "1",
                "author": AUTHOR,
                "color": "#1a5f7a",
                "head": "default",
                "tail": "default",
                "version": "2",
            },
        )

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        path = self.path.split("?", 1)[0]
        if path != "/move":
            self._send(200, {})
            return
        try:
            data = json.loads(raw.decode("utf-8"))
            move = choose(data)
        except Exception:
            move = "up"
        self._send(200, {"move": move})

    def log_message(self, fmt, *args):
        return


def check():
    alone = {
        "game": {"ruleset": {"name": "standard", "settings": {}}, "map": "standard"},
        "board": {
            "width": 11,
            "height": 11,
            "food": [{"x": 5, "y": 5}],
            "hazards": [],
            "snakes": [
                {
                    "id": "me",
                    "health": 10,
                    "length": 3,
                    "body": [{"x": 1, "y": 1}, {"x": 1, "y": 0}, {"x": 0, "y": 0}],
                    "head": {"x": 1, "y": 1},
                }
            ],
        },
        "you": {
            "id": "me",
            "health": 10,
            "length": 3,
            "body": [{"x": 1, "y": 1}, {"x": 1, "y": 0}, {"x": 0, "y": 0}],
            "head": {"x": 1, "y": 1},
        },
    }
    move = choose(alone)
    if move not in DIRS:
        raise SystemExit(move)
    walled = json.loads(json.dumps(alone))
    walled["you"]["body"] = [{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 2, "y": 0}]
    walled["you"]["head"] = {"x": 0, "y": 0}
    walled["board"]["snakes"][0] = walled["you"]
    if choose(walled) != "up":
        raise SystemExit("у левого нижнего угла ход должен быть вверх")

    duel = json.loads(json.dumps(alone))
    duel["you"]["health"] = 80
    duel["you"]["body"] = [{"x": 5, "y": 5}, {"x": 5, "y": 4}, {"x": 5, "y": 3}]
    duel["you"]["head"] = {"x": 5, "y": 5}
    foe = {
        "id": "foe",
        "health": 80,
        "length": 3,
        "body": [{"x": 5, "y": 7}, {"x": 4, "y": 7}, {"x": 3, "y": 7}],
        "head": {"x": 5, "y": 7},
    }
    duel["board"]["snakes"] = [duel["you"], foe]
    if choose(duel) == "up":
        raise SystemExit("лобовой ход в равную голову")

    started = time.perf_counter()
    for _ in range(40):
        choose(duel)
    spent = (time.perf_counter() - started) * 1000 / 40
    if spent > 80:
        raise SystemExit("медленно %.1f мс" % spent)
    print("check ok", move, "%.2f ms" % spent)


def main():
    if os.environ.get("SNAKE_CHECK") == "1":
        check()
        return
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print("listening", port, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
