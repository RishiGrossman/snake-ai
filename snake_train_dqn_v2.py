import random
import time
import csv
import os
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------
# TRAINING STAGE
# ---------------------------
# 1 = small grid training
# 2 = real grid fine-tuning
TRAIN_STAGE = 2

SMALL_W, SMALL_H = 35, 25
REAL_W, REAL_H = 73, 47

GRID_W, GRID_H = (SMALL_W, SMALL_H) if TRAIN_STAGE == 1 else (REAL_W, REAL_H)

# ---------------------------
# DEVICE
# ---------------------------
DEVICE = "cpu"

# ---------------------------
# DQN V2 SETTINGS
# ---------------------------
STATE_DIM = 27
ACTION_DIM = 4

ACTIONS = [
    (0, -1),   # up
    (0, 1),    # down
    (-1, 0),   # left
    (1, 0),    # right
]

# Stage-specific training settings
if TRAIN_STAGE == 1:
    LR = 1e-3
    TOTAL_EPISODES = 1000
    EPS_START = 0.60
    EPS_END = 0.10
    EPS_DECAY_STEPS = 5_000_000
    FLOOD_FILL_LIMIT = 150

    R_STEP = -0.03
    R_DIE = -12.0
    R_EAT = 12.0
    R_CLOSER = 0.12
    R_FARTHER = -0.12
    R_LOW_SPACE = -2.0
    R_SPACE_OK = 0.08

else:
    LR = 3e-4
    TOTAL_EPISODES = 2000
    EPS_START = 0.15
    EPS_END = 0.04
    EPS_DECAY_STEPS = 8_000_000
    FLOOD_FILL_LIMIT = 600

    R_STEP = -0.025
    R_DIE = -15.0
    R_EAT = 15.0
    R_CLOSER = 0.08
    R_FARTHER = -0.08
    R_LOW_SPACE = -3.0
    R_SPACE_OK = 0.05

GAMMA = 0.99

BATCH_SIZE = 16
REPLAY_SIZE = 75_000
MIN_REPLAY = 500

TRAIN_EVERY = 64
TARGET_UPDATE_EVERY = 5000

MAX_STEPS_PER_EP = 1500
PRINT_EVERY = 50
SAVE_EVERY = 100

R_SAME_DISTANCE = -0.01

# Model paths
START_MODEL_PATH = "snake_dqn_v2_best.pt"
MODEL_PATH = "snake_dqn_v2.pt"

# This avoids overwriting your current best model while experimenting
BEST_MODEL_PATH = "snake_dqn_v2_best_new.pt"

CSV_PATH = "training_log_v2.csv"
FRESH_CSV_EACH_RUN = True

# ---------------------------
# Model
# ---------------------------
class DQN(nn.Module):
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM):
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


# ---------------------------
# Replay Buffer
# ---------------------------
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(states, dtype=torch.float32, device=DEVICE),
            torch.tensor(actions, dtype=torch.int64, device=DEVICE),
            torch.tensor(rewards, dtype=torch.float32, device=DEVICE),
            torch.tensor(next_states, dtype=torch.float32, device=DEVICE),
            torch.tensor(dones, dtype=torch.float32, device=DEVICE),
        )

    def __len__(self):
        return len(self.buffer)


# ---------------------------
# CSV logging
# ---------------------------
CSV_HEADER = [
    "timestamp",
    "episode",
    "stage",
    "grid_w",
    "grid_h",
    "avg_window",
    "avg_score",
    "recent_best",
    "epsilon",
    "steps",
    "device",
]

def init_csv():
    if FRESH_CSV_EACH_RUN:
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
    else:
        need_header = (not os.path.exists(CSV_PATH)) or (os.path.getsize(CSV_PATH) == 0)
        if need_header:
            with open(CSV_PATH, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(CSV_HEADER)


def log_csv(episode, avg_window, avg_score, recent_best, epsilon, steps):
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            time.time(),
            episode,
            TRAIN_STAGE,
            GRID_W,
            GRID_H,
            avg_window,
            f"{avg_score:.4f}",
            recent_best,
            f"{epsilon:.6f}",
            steps,
            DEVICE,
        ])
        f.flush()


# ---------------------------
# Environment helpers
# ---------------------------
def left_of(dx, dy):
    return (-dy, dx)


def right_of(dx, dy):
    return (dy, -dx)


def is_wall(pos):
    x, y = pos
    return x < 0 or x >= GRID_W or y < 0 or y >= GRID_H


def danger_at(pos, blocked):
    return int(is_wall(pos) or pos in blocked)


def rand_food(snake_set):
    if len(snake_set) >= GRID_W * GRID_H:
        return None

    while True:
        pos = (random.randrange(GRID_W), random.randrange(GRID_H))
        if pos not in snake_set:
            return pos


def valid_action_indices(direction):
    dx, dy = direction
    opposite = (-dx, -dy)
    return [i for i, action in enumerate(ACTIONS) if action != opposite]


def simulate_after_action(action_index, snake, food):
    hx, hy = snake[0]
    dx, dy = ACTIONS[action_index]
    new_head = (hx + dx, hy + dy)

    eating = new_head == food

    if eating:
        simulated_snake = [new_head] + snake
    else:
        simulated_snake = [new_head] + snake[:-1]

    return new_head, simulated_snake, eating


def action_is_safe(action_index, snake, food):
    new_head, simulated_snake, eating = simulate_after_action(action_index, snake, food)

    if is_wall(new_head):
        return False

    blocked = set(simulated_snake[1:])
    return new_head not in blocked


def safe_action_indices(direction, snake, food):
    valid = valid_action_indices(direction)
    safe = [i for i in valid if action_is_safe(i, snake, food)]
    return safe if safe else valid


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
            nxt = (x + dx, y + dy)

            if nxt in visited:
                continue
            if is_wall(nxt):
                continue
            if nxt in blocked:
                continue

            visited.add(nxt)
            queue.append(nxt)

    return count


def space_after_action(action_index, snake, food):
    new_head, simulated_snake, eating = simulate_after_action(action_index, snake, food)

    if is_wall(new_head):
        return 0

    blocked = set(simulated_snake[1:])

    if new_head in blocked:
        return 0

    return flood_fill_space(new_head, blocked)


def action_index_from_direction(direction_tuple):
    return ACTIONS.index(direction_tuple)


def distance_to_wall(head, direction):
    x, y = head
    dx, dy = direction
    dist = 0

    while True:
        x += dx
        y += dy

        if is_wall((x, y)):
            break

        dist += 1

    return dist


# ---------------------------
# State features: 27 inputs
# ---------------------------
def state_features(snake, food, direction):
    head = snake[0]
    hx, hy = head
    fx, fy = food

    dx, dy = direction
    ldx, ldy = left_of(dx, dy)
    rdx, rdy = right_of(dx, dy)

    blocked = set(snake)
    blocked.discard(snake[-1])

    danger_up = danger_at((hx, hy - 1), blocked)
    danger_down = danger_at((hx, hy + 1), blocked)
    danger_left = danger_at((hx - 1, hy), blocked)
    danger_right = danger_at((hx + 1, hy), blocked)

    food_left = int(fx < hx)
    food_right = int(fx > hx)
    food_up = int(fy < hy)
    food_down = int(fy > hy)

    dir_up = int(direction == (0, -1))
    dir_down = int(direction == (0, 1))
    dir_left = int(direction == (-1, 0))
    dir_right = int(direction == (1, 0))

    danger_forward = danger_at((hx + dx, hy + dy), blocked)
    danger_left_rel = danger_at((hx + ldx, hy + ldy), blocked)
    danger_right_rel = danger_at((hx + rdx, hy + rdy), blocked)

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

    forward_idx = action_index_from_direction(direction)
    left_idx = action_index_from_direction((ldx, ldy))
    right_idx = action_index_from_direction((rdx, rdy))

    total_cells = GRID_W * GRID_H

    space_forward = space_after_action(forward_idx, snake, food) / total_cells
    space_left = space_after_action(left_idx, snake, food) / total_cells
    space_right = space_after_action(right_idx, snake, food) / total_cells

    wall_forward = distance_to_wall(head, direction) / max(GRID_W, GRID_H)
    wall_left = distance_to_wall(head, (ldx, ldy)) / max(GRID_W, GRID_H)
    wall_right = distance_to_wall(head, (rdx, rdy)) / max(GRID_W, GRID_H)

    snake_length_pct = len(snake) / total_cells

    food_dx_norm = (fx - hx) / GRID_W
    food_dy_norm = (fy - hy) / GRID_H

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


def reset_episode():
    cx = GRID_W // 2
    cy = GRID_H // 2

    direction = (1, 0)

    snake = [
        (cx, cy),
        (cx - 1, cy),
        (cx - 2, cy),
    ]

    snake_set = set(snake)
    food = rand_food(snake_set)

    return snake, snake_set, food, direction


# ---------------------------
# DQN helpers
# ---------------------------
def epsilon_by_step(step):
    progress = min(1.0, step / EPS_DECAY_STEPS)
    return EPS_START + (EPS_END - EPS_START) * progress


def choose_action(policy_net, state, direction, snake, food, global_step):
    epsilon = epsilon_by_step(global_step)
    valid = safe_action_indices(direction, snake, food)

    if random.random() < epsilon:
        return random.choice(valid), epsilon

    with torch.no_grad():
        q_values = policy_net(
            torch.tensor([state], dtype=torch.float32, device=DEVICE)
        )[0]

    best_action = max(valid, key=lambda i: q_values[i].item())
    return best_action, epsilon


def optimize(policy_net, target_net, replay_buffer, optimizer):
    if len(replay_buffer) < MIN_REPLAY:
        return None

    states, actions, rewards, next_states, dones = replay_buffer.sample(BATCH_SIZE)

    q_values = policy_net(states).gather(1, actions.view(-1, 1)).squeeze(1)

    with torch.no_grad():
        next_actions = policy_net(next_states).argmax(dim=1)
        next_q_values = target_net(next_states).gather(
            1,
            next_actions.view(-1, 1)
        ).squeeze(1)

        target = rewards + (1.0 - dones) * GAMMA * next_q_values

    loss = nn.SmoothL1Loss()(q_values, target)

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
    optimizer.step()

    return loss.item()


def save_model(model, path):
    torch.save(model.state_dict(), path)


def load_model(model, path):
    try:
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        print(f"[LOAD] Loaded {path}", flush=True)
        return True
    except Exception:
        return False


def load_starting_model(model):
    if load_model(model, START_MODEL_PATH):
        return

    if load_model(model, MODEL_PATH):
        return

    print("[LOAD] No existing model found. Starting fresh.", flush=True)


# ---------------------------
# Training loop
# ---------------------------
def train():
    init_csv()

    policy_net = DQN().to(DEVICE)
    target_net = DQN().to(DEVICE)

    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    replay_buffer = ReplayBuffer(REPLAY_SIZE)

    load_starting_model(policy_net)
    target_net.load_state_dict(policy_net.state_dict())

    best_avg = -1.0
    recent_scores = deque(maxlen=PRINT_EVERY)

    global_step = 0
    start_time = time.time()

    print(f"[DQN V2] Stage {TRAIN_STAGE} | Grid {GRID_W}x{GRID_H} | Device {DEVICE}", flush=True)
    print(f"[LOAD FROM] {START_MODEL_PATH}", flush=True)
    print(f"[SAVE LATEST] {MODEL_PATH}", flush=True)
    print(f"[SAVE NEW BEST] {BEST_MODEL_PATH}", flush=True)
    print(f"[CSV] Writing to {CSV_PATH}", flush=True)
    print(f"[INFO] Episodes: {TOTAL_EPISODES}", flush=True)

    for episode in range(1, TOTAL_EPISODES + 1):
        snake, snake_set, food, direction = reset_episode()

        score = 0
        epsilon_now = EPS_START

        for _ in range(MAX_STEPS_PER_EP):
            if food is None:
                break

            state = state_features(snake, food, direction)

            action_index, epsilon_now = choose_action(
                policy_net,
                state,
                direction,
                snake,
                food,
                global_step,
            )

            action = ACTIONS[action_index]

            hx, hy = snake[0]
            dx, dy = action

            new_head = (hx + dx, hy + dy)

            old_dist = abs(food[0] - hx) + abs(food[1] - hy)
            new_dist = abs(food[0] - new_head[0]) + abs(food[1] - new_head[1])

            reward = R_STEP

            if new_dist < old_dist:
                reward += R_CLOSER
            elif new_dist > old_dist:
                reward += R_FARTHER
            else:
                reward += R_SAME_DISTANCE

            if not action_is_safe(action_index, snake, food):
                reward = R_DIE

                replay_buffer.push(
                    state,
                    action_index,
                    reward,
                    state,
                    1.0,
                )

                if global_step % TRAIN_EVERY == 0:
                    optimize(policy_net, target_net, replay_buffer, optimizer)

                global_step += 1
                break

            available_space = space_after_action(action_index, snake, food)
            min_needed_space = len(snake) + 5

            if available_space < min_needed_space:
                reward += R_LOW_SPACE
            else:
                reward += R_SPACE_OK * min(1.0, available_space / (GRID_W * GRID_H))

            eating = new_head == food

            if not eating:
                tail = snake.pop()
                snake_set.remove(tail)

            snake.insert(0, new_head)
            snake_set.add(new_head)
            direction = action

            if eating:
                score += 1
                reward = R_EAT
                food = rand_food(snake_set)

                if food is None:
                    replay_buffer.push(
                        state,
                        action_index,
                        reward,
                        state,
                        1.0,
                    )
                    break

            next_state = state_features(snake, food, direction)

            replay_buffer.push(
                state,
                action_index,
                reward,
                next_state,
                0.0,
            )

            if global_step % TRAIN_EVERY == 0:
                optimize(policy_net, target_net, replay_buffer, optimizer)

            global_step += 1

            if global_step % TARGET_UPDATE_EVERY == 0:
                target_net.load_state_dict(policy_net.state_dict())

        recent_scores.append(score)

        if episode % PRINT_EVERY == 0:
            avg_score = sum(recent_scores) / len(recent_scores)
            recent_best = max(recent_scores) if recent_scores else 0
            elapsed = time.time() - start_time

            print(
                f"Ep {episode}/{TOTAL_EPISODES} | "
                f"avg({PRINT_EVERY})={avg_score:.2f} | "
                f"recent_best={recent_best} | "
                f"eps={epsilon_now:.3f} | "
                f"steps={global_step} | "
                f"{elapsed:.1f}s",
                flush=True,
            )

            log_csv(
                episode,
                PRINT_EVERY,
                avg_score,
                recent_best,
                epsilon_now,
                global_step,
            )

            if avg_score > best_avg:
                best_avg = avg_score
                save_model(policy_net, BEST_MODEL_PATH)
                print(f"  [BEST] Saved {BEST_MODEL_PATH} with avg={best_avg:.2f}", flush=True)

        if episode % SAVE_EVERY == 0:
            save_model(policy_net, MODEL_PATH)
            print(f"  [SAVE] Saved {MODEL_PATH}", flush=True)

    save_model(policy_net, MODEL_PATH)
    print(f"Done. Saved latest model to {MODEL_PATH}", flush=True)
    print(f"New experimental best saved to {BEST_MODEL_PATH}", flush=True)


if __name__ == "__main__":
    train()