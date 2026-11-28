"""Змейка для Battlesnake. Ответ на /move должен уложиться в 500 мс на одном ядре."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Имя аккаунта на Battlesnake.
AUTHOR = "bukvarr"

# Веса для перебора. Их имеет смысл крутить по одной и смотреть дуэли.
AREA = 1.0
ENEMY = 0.35
FOOD_NEAR = 8.0
HUNGER = 40
HAZARD_PENALTY = 30.0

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


def tail_will_leave(snake, foods, constrictor, assume_eat):
    if constrictor:
        return False
    body = snake.get("body") or []
    if len(body) < 2:
        return not assume_eat
    if body[-1]["x"] == body[-2]["x"] and body[-1]["y"] == body[-2]["y"]:
        return False
    if assume_eat:
        return False
    head = body[0]
    for food in foods:
        if abs(food["x"] - head["x"]) + abs(food["y"] - head["y"]) == 1:
            return False
    return True


def occupied(snakes, food_points, constrictor, you_id, you_eats):
    blocked = set()
    for snake in snakes:
        body = snake.get("body") or []
        if not body:
            continue
        for part in body:
            blocked.add((part["x"], part["y"]))
        if snake.get("id") == you_id:
            assume = you_eats
            food_for_tail = food_points if you_eats else []
        else:
            assume = False
            food_for_tail = food_points
        if tail_will_leave(snake, food_for_tail, constrictor, assume):
            tail = body[-1]
            blocked.discard((tail["x"], tail["y"]))
    return blocked


def neighbors(x, y, width, height, wrapped):
    found = []
    for name, (dx, dy) in DIRS.items():
        nxt = step(x, y, dx, dy, width, height, wrapped)
        if nxt is not None:
            found.append((name, nxt))
    return found


def flood(start, blocked, width, height, wrapped):
    blocked = set(blocked)
    blocked.discard(start)
    stack = [start]
    seen = set()
    while stack:
        x, y = stack.pop()
        if (x, y) in seen or (x, y) in blocked:
            continue
        seen.add((x, y))
        for _, nxt in neighbors(x, y, width, height, wrapped):
            if nxt not in seen and nxt not in blocked:
                stack.append(nxt)
    return len(seen)


def nearest_food(start, foods, blocked, width, height, wrapped):
    if not foods:
        return None
    queue = [start]
    dist = {start: 0}
    index = 0
    while index < len(queue):
        current = queue[index]
        index += 1
        if current in foods:
            return dist[current]
        for _, nxt in neighbors(current[0], current[1], width, height, wrapped):
            if nxt in blocked or nxt in dist:
                continue
            dist[nxt] = dist[current] + 1
            queue.append(nxt)
    return None


def enemy_heads(others, foods, constrictor, width, height, wrapped, blocked):
    heads = []
    for snake in others:
        body = snake.get("body") or []
        if not body:
            continue
        head = (body[0]["x"], body[0]["y"])
        options = []
        for _, nxt in neighbors(head[0], head[1], width, height, wrapped):
            if nxt in blocked and nxt != head:
                continue
            options.append(nxt)
        heads.append((snake.get("length") or len(body), options))
    return heads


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
    head = (body[0]["x"], body[0]["y"])
    health = int(you.get("health") or 100)
    length = int(you.get("length") or len(body))
    you_id = you.get("id")
    others = [snake for snake in board.get("snakes") or [] if snake.get("id") != you_id]

    candidates = neighbors(head[0], head[1], width, height, wrapped)
    if not candidates:
        return "up"

    best_name = candidates[0][0]
    best_score = None

    for name, nxt in candidates:
        eating = (not constrictor) and (nxt in foods)
        blocked = occupied(board.get("snakes") or [], board.get("food") or [], constrictor, you_id, eating)
        if nxt in blocked:
            score = -10_000
            space = 0
        else:
            space = flood(nxt, blocked, width, height, wrapped)
            score = AREA * space

        new_length = length + 1 if eating else length
        if space < new_length:
            score -= 500

        if not constrictor and health <= 1 and not eating:
            score -= 5_000

        if nxt in hazards and not constrictor:
            if health <= 1 + hazard_damage and not eating:
                score -= 5_000
            else:
                score -= HAZARD_PENALTY

        for enemy_length, options in enemy_heads(others, foods, constrictor, width, height, wrapped, blocked):
            if nxt not in options:
                continue
            if enemy_length > new_length:
                score -= 8_000
            elif enemy_length == new_length:
                score -= 8_000
            else:
                score += 40

        enemy_space = 0
        for snake in others:
            enemy_body = snake.get("body") or []
            if not enemy_body:
                continue
            enemy_head = (enemy_body[0]["x"], enemy_body[0]["y"])
            enemy_space = max(enemy_space, flood(enemy_head, blocked, width, height, wrapped))
        score -= ENEMY * enemy_space

        if eating:
            score += 25
        if not constrictor and foods and health < HUNGER:
            distance = nearest_food(nxt, foods, blocked, width, height, wrapped)
            if distance is not None:
                score += FOOD_NEAR * max(0, 12 - distance)
                if health < 20:
                    score += FOOD_NEAR * max(0, 12 - distance)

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
                "version": "1",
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
    print("check ok", move)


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
