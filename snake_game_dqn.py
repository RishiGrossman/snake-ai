import pygame
import random
import sys
import torch
import torch.nn as nn

pygame.init()

MODEL_PATH = "snake_dqn_best.pt"

if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

info = pygame.display.Info()
SCREEN_W, SCREEN_H = info.current_w, info.current_h
WINDOWED_SIZE = (900, 900)

is_fullscreen = True
win = pygame.display.set_mode((SCREEN_W, SCREEN_H), pygame.FULLSCREEN)
WIDTH, HEIGHT = SCREEN_W, SCREEN_H
pygame.display.set_caption("Snake Game + DQN AI")

clock = pygame.time.Clock()
FPS = 120

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

BLOCK = 20

# Speed controls:
# lower delay = faster snake
MOVE_DELAY = 80
move_timer = 0

ACTIONS = [(0, -1), (0, 1), (-1, 0), (1, 0)]


class DQN(nn.Module):
    def __init__(self, state_dim=18, action_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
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
    print("Make sure snake_dqn_best.pt or snake_dqn.pt exists.")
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


def danger_in_direction(dx, dy):
    hx, hy = snake[0]
    nx = hx + dx * BLOCK
    ny = hy + dy * BLOCK

    if (
        nx < OFFSET_X or nx >= OFFSET_X + GAME_W or
        ny < OFFSET_Y or ny >= OFFSET_Y + GAME_H or
        (nx, ny) in snake
    ):
        return 1

    return 0


def left_of(dx, dy):
    return (-dy, dx)


def right_of(dx, dy):
    return (dy, -dx)


def valid_action_indices():
    dx, dy = direction
    opposite = (-dx, -dy)
    return [i for i, a in enumerate(ACTIONS) if a != opposite]


def get_state_18():
    hx, hy = snake[0]
    fx, fy = food
    dx, dy = direction

    danger_up = danger_in_direction(0, -1)
    danger_down = danger_in_direction(0, 1)
    danger_left = danger_in_direction(-1, 0)
    danger_right = danger_in_direction(1, 0)

    foodL = int(fx < hx)
    foodR = int(fx > hx)
    foodU = int(fy < hy)
    foodD = int(fy > hy)

    dirU = int(direction == (0, -1))
    dirD = int(direction == (0, 1))
    dirL = int(direction == (-1, 0))
    dirR = int(direction == (1, 0))

    ldx, ldy = left_of(dx, dy)
    rdx, rdy = right_of(dx, dy)

    forward = danger_in_direction(dx, dy)
    left_rel = danger_in_direction(ldx, ldy)
    right_rel = danger_in_direction(rdx, rdy)

    if dirU:
        food_forward, food_left_rel, food_right_rel = foodU, foodL, foodR
    elif dirD:
        food_forward, food_left_rel, food_right_rel = foodD, foodR, foodL
    elif dirL:
        food_forward, food_left_rel, food_right_rel = foodL, foodD, foodU
    else:
        food_forward, food_left_rel, food_right_rel = foodR, foodU, foodD

    return [
        danger_up, danger_down, danger_left, danger_right,
        foodL, foodR, foodU, foodD,
        dirU, dirD, dirL, dirR,
        forward, left_rel, right_rel,
        food_forward, food_left_rel, food_right_rel
    ]


def dqn_choose_direction():
    valid = valid_action_indices()
    state = get_state_18()

    with torch.no_grad():
        q_values = policy(
            torch.tensor([state], dtype=torch.float32, device=DEVICE)
        )[0]

    best_action_index = max(valid, key=lambda i: q_values[i].item())
    return ACTIONS[best_action_index]


def draw_window():
    win.fill(BLACK)

    pygame.draw.rect(win, (220, 50, 50), (*food, BLOCK, BLOCK), border_radius=6)

    for i, (x, y) in enumerate(snake):
        fade = max(130, 255 - i * 10)
        pygame.draw.rect(win, (60, fade, 60), (x, y, BLOCK, BLOCK), border_radius=6)

    status = "GAME OVER - press R to restart" if game_over_state else "RUNNING"

    text = font.render(
        f"Score: {score} | DQN | Speed: {MOVE_DELAY}ms | "
        f"{status} | 1/2/3/4 speed | F=fullscreen | R=restart | ESC=quit",
        True,
        WHITE
    )

    win.blit(text, (10, 10))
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

            # User-adjustable speed
            if event.key == pygame.K_1:
                MOVE_DELAY = 120   # slow

            if event.key == pygame.K_2:
                MOVE_DELAY = 80    # normal

            if event.key == pygame.K_3:
                MOVE_DELAY = 40    # fast

            if event.key == pygame.K_4:
                MOVE_DELAY = 20    # very fast

    if not game_over_state and move_timer >= MOVE_DELAY:
        move_timer = 0

        direction = dqn_choose_direction()

        hx, hy = snake[0]
        dx, dy = direction
        new_head = (hx + dx * BLOCK, hy + dy * BLOCK)

        if (
            new_head[0] < OFFSET_X or new_head[0] >= OFFSET_X + GAME_W or
            new_head[1] < OFFSET_Y or new_head[1] >= OFFSET_Y + GAME_H or
            new_head in snake
        ):
            game_over_state = True
        else:
            snake.insert(0, new_head)

            if new_head == food:
                score += 1
                food = random_food()
            else:
                snake.pop()

    draw_window()

pygame.quit()