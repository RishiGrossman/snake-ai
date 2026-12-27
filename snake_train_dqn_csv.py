import random
import time
import csv
import os
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------
# TRAINING STAGE / GRID
# ---------------------------
# Stage 1 = small grid, faster learning
# Stage 2 = real grid, fine-tuning
TRAIN_STAGE = 1

SMALL_W, SMALL_H = 35, 25
REAL_W, REAL_H = 73, 47

GRID_W, GRID_H = (SMALL_W, SMALL_H) if TRAIN_STAGE == 1 else (REAL_W, REAL_H)

# ---------------------------
# DEVICE
# ---------------------------
DEVICE = "cpu"
# ---------------------------
# DQN SETTINGS
# ---------------------------
STATE_DIM = 18
ACTION_DIM = 4

ACTIONS = [
    (0, -1),  # up
    (0, 1),   # down
    (-1, 0),  # left
    (1, 0),   # right
]

LR = 1e-3
GAMMA = 0.99

BATCH_SIZE = 22
REPLAY_SIZE = 100_000
MIN_REPLAY = 5_000

TRAIN_EVERY = 16
TARGET_UPDATE_EVERY = 5000

EPS_START = 0.40 if TRAIN_STAGE == 1 else 0.15
EPS_END = 0.05
EPS_DECAY_STEPS = 1_500_000

TOTAL_EPISODES = 9999 if TRAIN_STAGE == 1 else 20999
MAX_STEPS_PER_EP = 6000

PRINT_EVERY = 10
SAVE_EVERY = 5000

MODEL_PATH = "snake_dqn.pt"
BEST_MODEL_PATH = "snake_dqn_best.pt"
CSV_PATH = "training_log.csv"

# If True, every new training run starts a clean chart/log.
FRESH_CSV_EACH_RUN = True

# ---------------------------
# Rewards
# ---------------------------
R_STEP = -0.03
R_DIE = -12.0
R_EAT = 12.0
R_CLOSER = 0.12
R_FARTHER = -0.12
R_SAME_DISTANCE = -0.01

# ---------------------------
# Model
# ---------------------------
class DQN(nn.Module):
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM):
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
    if is_wall(pos):
        return 1
    if pos in blocked:
        return 1
    return 0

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

    valid = []
    for i, action in enumerate(ACTIONS):
        if action != opposite:
            valid.append(i)

    return valid

def action_is_safe(action_index, snake, snake_set, food):
    hx, hy = snake[0]
    dx, dy = ACTIONS[action_index]
    new_head = (hx + dx, hy + dy)

    if is_wall(new_head):
        return False

    eating = new_head == food

    if eating:
        # Tail will not move if eating.
        return new_head not in snake_set
    else:
        # Tail moves away, so current tail is safe.
        tail = snake[-1]
        return new_head not in snake_set or new_head == tail

def safe_action_indices(direction, snake, snake_set, food):
    valid = valid_action_indices(direction)
    safe = [i for i in valid if action_is_safe(i, snake, snake_set, food)]

    # If every move is dangerous, return valid moves anyway.
    # The model still has to choose something.
    return safe if safe else valid

# ---------------------------
# State features
# ---------------------------
def state_features(snake, food, direction):
    head = snake[0]
    hx, hy = head
    fx, fy = food

    dx, dy = direction

    # Treat current tail as safe because it usually moves away.
    blocked = set(snake)
    blocked.discard(snake[-1])

    # Absolute dangers
    danger_up = danger_at((hx, hy - 1), blocked)
    danger_down = danger_at((hx, hy + 1), blocked)
    danger_left = danger_at((hx - 1, hy), blocked)
    danger_right = danger_at((hx + 1, hy), blocked)

    # Absolute food direction
    food_left = int(fx < hx)
    food_right = int(fx > hx)
    food_up = int(fy < hy)
    food_down = int(fy > hy)

    # Direction flags
    dir_up = int(direction == (0, -1))
    dir_down = int(direction == (0, 1))
    dir_left = int(direction == (-1, 0))
    dir_right = int(direction == (1, 0))

    # Relative dangers
    ldx, ldy = left_of(dx, dy)
    rdx, rdy = right_of(dx, dy)

    danger_forward = danger_at((hx + dx, hy + dy), blocked)
    danger_left_rel = danger_at((hx + ldx, hy + ldy), blocked)
    danger_right_rel = danger_at((hx + rdx, hy + rdy), blocked)

    # Relative food direction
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

def choose_action(policy_net, state, direction, snake, snake_set, food, global_step):
    epsilon = epsilon_by_step(global_step)
    valid = safe_action_indices(direction, snake, snake_set, food)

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
        print(f"[LOAD] Loaded {path}")
        return True
    except Exception:
        return False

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

    load_model(policy_net, MODEL_PATH)
    target_net.load_state_dict(policy_net.state_dict())

    best_avg = -1.0
    recent_scores = deque(maxlen=PRINT_EVERY)

    global_step = 0
    start_time = time.time()

    print(f"[DQN] Stage {TRAIN_STAGE} | Grid {GRID_W}x{GRID_H} | Device {DEVICE}")
    print(f"[CSV] Writing to {CSV_PATH}")
    print(f"[INFO] Episodes: {TOTAL_EPISODES}")

    for episode in range(1, TOTAL_EPISODES + 1):
        print(f"Starting episode {episode}", flush=True)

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
                snake_set,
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

            # Collision check, tail-aware
            if not action_is_safe(action_index, snake, snake_set, food):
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

            eating = new_head == food

            # Move snake tail first if not eating.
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
                f"{elapsed:.1f}s"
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
                print(f"  [BEST] Saved {BEST_MODEL_PATH} with avg={best_avg:.2f}")

        if episode % SAVE_EVERY == 0:
            save_model(policy_net, MODEL_PATH)
            print(f"  [SAVE] Saved {MODEL_PATH}")

    save_model(policy_net, MODEL_PATH)
    print(f"Done. Saved latest model to {MODEL_PATH}")
    print(f"Best model saved to {BEST_MODEL_PATH}")

if __name__ == "__main__":
    train()