import pygame
import random
import sys
from collections import deque

import torch
import torch.nn as nn

pygame.init()

MODEL_PATH = "snake_dqn_v2_best.pt"

DEVICE = "cpu"

# ---------------------------
# Screen setup
# ---------------------------
info = pygame.display.Info()
SCREEN_W, SCREEN_H = info.current_w, info.current_h
WINDOWED_SIZE = (900, 900)

is_fullscreen = True
win = pygame.display.set_mode((SCREEN_W, SCREEN_H), pygame.FULLSCREEN)
WIDTH, HEIGHT = SCREEN_W, SCREEN_H
pygame.display.set_caption("Snake Game + DQN V2 AI")

clock = pygame.time.Clock()
FPS = 120

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

BLOCK = 20
MOVE_DELAY = 80
move_timer = 0

FOOD_ACTION_WEIGHT = 1.2
SPACE_ACTION_WEIGHT = 1.7
FLOOD_FILL_LIMIT = 4000

ACTIONS = [
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
]


# ---------------------------
# DQN V2 model
# ---------------------------
class DQN(nn.Module):
    def __init__(self, state_dim=27, action_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x):
        return self.net(x)


policy = DQN().to(DEVICE)

try:
    policy.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    policy.eval()
    print(f"[LOAD] Loaded model {MODEL_PATH} on {DEVICE}")
except Exception as e:
    print("[ERROR] Could not load model:", e)
    print("Make sure snake_dqn_v2_best.pt exists.")
    sys.exit()


def recalc_game_surface():
    global GAME_W, GAME_H, OFFSET_X, OFFSET_Y, center_x, center_y, food

    cols = WIDTH // BLOCK
    rows = HEIGHT // BLOCK
    GAME_W = cols * BLOCK
    GAME_H = rows * BLOCK

    OFFSET_X = (WIDTH - GAME_W) // 2
    OFFSET_Y = (HEIGHT - GAME_H) // 2

    center_x = OFFSET_X + (GAME_W // 2) // BLOCK * BLOCK
    center_y = OFFSET_Y + (GAME_H // 2) // BLOCK * BLOCK

    food = random_food()


def toggle_fullscreen():
    global win, WIDTH, HEIGHT, is_fullscreen

    if is_fullscreen:
        win = pygame.display.set_mode(WINDOWED_SIZE, pygame.NOFRAME)
        WIDTH, HEIGHT = WINDOWED_SIZE
        is_fullscreen = False
    else:
        info = pygame.display.Info()
        win = pygame.display.set_mode((info.current_w, info.current_h), pygame.FULLSCREEN)
        WIDTH, HEIGHT = info.current_w, info.current_h
        is_fullscreen = True

    recalc_game_surface()
    reset_game()


def random_food():
    while True:
        x = random.randrange(0, GAME_W, BLOCK) + OFFSET_X
        y = random.randrange(0, GAME_H, BLOCK) + OFFSET_Y
        if (x, y) not in snake:
            return (x, y)


snake = []
recalc_game_surface()

direction = (1, 0)
score = 0
font = pygame.font.SysFont("Arial", 24)
game_over_state = False


def reset_game():
    global snake, direction, food, score, game_over_state, move_timer

    snake = [
        (center_x, center_y),
        (center_x - BLOCK, center_y),
        (center_x - 2 * BLOCK, center_y),
    ]

    direction = (1, 0)
    food = random_food()
    score = 0
    game_over_state = False
    move_timer = 0


reset_game()


def left_of(dx, dy):
    return (-dy, dx)


def right_of(dx, dy):
    return (dy, -dx)


def is_wall(pos):
    x, y = pos
    return (
        x < OFFSET_X or x >= OFFSET_X + GAME_W or
        y < OFFSET_Y or y >= OFFSET_Y + GAME_H
    )


def danger_in_direction(dx, dy):
    hx, hy = snake[0]
    pos = (hx + dx * BLOCK, hy + dy * BLOCK)

    blocked = set(snake)
    blocked.discard(snake[-1])

    return int(is_wall(pos) or pos in blocked)


def valid_action_indices():
    dx, dy = direction
    opposite = (-dx, -dy)
    return [i for i, action in enumerate(ACTIONS) if action != opposite]


def simulate_after_action(action):
    hx, hy = snake[0]
    dx, dy = action
    new_head = (hx + dx * BLOCK, hy + dy * BLOCK)

    eating = new_head == food

    if eating:
        simulated_snake = [new_head] + snake
    else:
        simulated_snake = [new_head] + snake[:-1]

    return new_head, simulated_snake, eating


def action_is_safe(action):
    new_head, simulated_snake, eating = simulate_after_action(action)

    if is_wall(new_head):
        return False

    blocked = set(simulated_snake[1:])
    return new_head not in blocked


def flood_fill_space(start, blocked):
    if is_wall(start) or start in blocked:
        return 0

    queue = deque([start])
    visited = {start}
    count = 0

    while queue and count < FLOOD_FILL_LIMIT:
        x, y = queue.popleft()
        count += 1

        for dx, dy in ACTIONS:
            nxt = (x + dx * BLOCK, y + dy * BLOCK)

            if nxt in visited:
                continue
            if is_wall(nxt):
                continue
            if nxt in blocked:
                continue

            visited.add(nxt)
            queue.append(nxt)

    return count


def space_after_action(action):
    new_head, simulated_snake, eating = simulate_after_action(action)

    blocked = set(simulated_snake[1:])

    if new_head in blocked:
        return 0

    return flood_fill_space(new_head, blocked)


def distance_to_wall_pixels(start, direction_tuple):
    x, y = start
    dx, dy = direction_tuple
    dist = 0

    while True:
        x += dx * BLOCK
        y += dy * BLOCK

        if is_wall((x, y)):
            break

        dist += 1

    return dist


def distance_to_food_after(action):
    hx, hy = snake[0]
    dx, dy = action
    new_head = (hx + dx * BLOCK, hy + dy * BLOCK)

    return abs(food[0] - new_head[0]) + abs(food[1] - new_head[1])


def get_state_27():
    hx, hy = snake[0]
    fx, fy = food
    dx, dy = direction

    ldx, ldy = left_of(dx, dy)
    rdx, rdy = right_of(dx, dy)

    danger_up = danger_in_direction(0, -1)
    danger_down = danger_in_direction(0, 1)
    danger_left = danger_in_direction(-1, 0)
    danger_right = danger_in_direction(1, 0)

    food_left = int(fx < hx)
    food_right = int(fx > hx)
    food_up = int(fy < hy)
    food_down = int(fy > hy)

    dir_up = int(direction == (0, -1))
    dir_down = int(direction == (0, 1))
    dir_left = int(direction == (-1, 0))
    dir_right = int(direction == (1, 0))

    danger_forward = danger_in_direction(dx, dy)
    danger_left_rel = danger_in_direction(ldx, ldy)
    danger_right_rel = danger_in_direction(rdx, rdy)

    if dir_up:
        food_forward = food_up
        food_left_rel = food_left
        food_right_rel = food_right
    elif dir_down:
        food_forward = food_down
        food_left_rel = food_right
        food_right_rel = food_left
    elif dir_left:
        food_forward = food_left
        food_left_rel = food_down
        food_right_rel = food_up
    else:
        food_forward = food_right
        food_left_rel = food_up
        food_right_rel = food_down

    total_cells = max(1, (GAME_W // BLOCK) * (GAME_H // BLOCK))

    forward_action = direction
    left_action = (ldx, ldy)
    right_action = (rdx, rdy)

    space_forward = space_after_action(forward_action) / total_cells
    space_left = space_after_action(left_action) / total_cells
    space_right = space_after_action(right_action) / total_cells

    wall_forward = distance_to_wall_pixels((hx, hy), direction) / max(1, max(GAME_W // BLOCK, GAME_H // BLOCK))
    wall_left = distance_to_wall_pixels((hx, hy), left_action) / max(1, max(GAME_W // BLOCK, GAME_H // BLOCK))
    wall_right = distance_to_wall_pixels((hx, hy), right_action) / max(1, max(GAME_W // BLOCK, GAME_H // BLOCK))

    snake_length_pct = len(snake) / total_cells

    food_dx_norm = (fx - hx) / max(1, GAME_W)
    food_dy_norm = (fy - hy) / max(1, GAME_H)

    return [
        danger_up,
        danger_down,
        danger_left,
        danger_right,

        food_left,
        food_right,
        food_up,
        food_down,

        dir_up,
        dir_down,
        dir_left,
        dir_right,

        danger_forward,
        danger_left_rel,
        danger_right_rel,

        food_forward,
        food_left_rel,
        food_right_rel,

        space_forward,
        space_left,
        space_right,

        wall_forward,
        wall_left,
        wall_right,

        snake_length_pct,

        food_dx_norm,
        food_dy_norm,
    ]


def dqn_choose_direction():
    valid = valid_action_indices()

    state = get_state_27()

    with torch.no_grad():
        q_values = policy(
            torch.tensor([state], dtype=torch.float32, device=DEVICE)
        )[0]

    safe = [i for i in valid if action_is_safe(ACTIONS[i])]
    if safe:
        valid = safe

    current_dist = abs(food[0] - snake[0][0]) + abs(food[1] - snake[0][1])
    total_cells = max(1, (GAME_W // BLOCK) * (GAME_H // BLOCK))

    def score_action(action_index):
        action = ACTIONS[action_index]

        q_score = q_values[action_index].item()

        new_dist = distance_to_food_after(action)
        food_score = (current_dist - new_dist) / BLOCK

        open_space = space_after_action(action)
        space_score = open_space / total_cells

        return (
            q_score
            + FOOD_ACTION_WEIGHT * food_score
            + SPACE_ACTION_WEIGHT * space_score
        )

    best_action_index = max(valid, key=score_action)
    return ACTIONS[best_action_index]


def draw_window():
    win.fill(BLACK)

    pygame.draw.rect(win, (220, 50, 50), (*food, BLOCK, BLOCK), border_radius=6)

    for i, (x, y) in enumerate(snake):
        fade = max(130, 255 - i * 10)
        pygame.draw.rect(win, (60, fade, 60), (x, y, BLOCK, BLOCK), border_radius=6)

    status = "GAME OVER - press R to restart" if game_over_state else "RUNNING"

    text = font.render(
        f"Score: {score} | DQN V2 | Speed: {MOVE_DELAY}ms | "
        f"{status} | 1/2/3/4 speed | F=fullscreen | R=restart | ESC=quit",
        True,
        WHITE,
    )

    hud_x = 10
    hud_y = HEIGHT - text.get_height() - 10
    win.blit(text, (hud_x, hud_y))

    pygame.display.update()


running = True

while running:
    dt = clock.tick(FPS)
    move_timer += dt

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit()

            if event.key == pygame.K_f:
                toggle_fullscreen()

            if event.key == pygame.K_r:
                reset_game()

            if event.key == pygame.K_1:
                MOVE_DELAY = 110

            if event.key == pygame.K_2:
                MOVE_DELAY = 60

            if event.key == pygame.K_3:
                MOVE_DELAY = 30

            if event.key == pygame.K_4:
                MOVE_DELAY = 15

    if not game_over_state and move_timer >= MOVE_DELAY:
        move_timer = 0

        direction = dqn_choose_direction()

        hx, hy = snake[0]
        dx, dy = direction
        new_head = (hx + dx * BLOCK, hy + dy * BLOCK)

        eating = new_head == food

        if eating:
            body_to_check = snake
        else:
            body_to_check = snake[:-1]

        if (
            new_head[0] < OFFSET_X or new_head[0] >= OFFSET_X + GAME_W or
            new_head[1] < OFFSET_Y or new_head[1] >= OFFSET_Y + GAME_H or
            new_head in body_to_check
        ):
            game_over_state = True
        else:
            snake.insert(0, new_head)

            if eating:
                score += 1
                food = random_food()
            else:
                snake.pop()

    draw_window()

pygame.quit()