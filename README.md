# Snake AI

I made this in 6th grade. It was one of my first AI projects. I used Pygame for the game and PyTorch to train the snake.

You can beat Snake by following a Hamiltonian cycle, which is basically one big loop that goes through every square on the board. The problem is you might have to go all the way around the board to get an apple right next to you.

So when is it worth taking a shortcut? That was the tricky part. I spent a lot of time messing with the weights for getting closer to the apple and leaving enough room to turn around. I also learned a lot about speeding up the code that picks the snake’s next move.

## Watch it play

https://github.com/user-attachments/assets/d281217c-23bc-4758-b054-ec74f411555a

The V2 agent scores **56 points in 42.9 seconds** on a 48 × 28 board. The recording shows the entire game. This run uses seed 42, a 30 ms movement interval and a separate score bar.

## Run the trained agent

From the repository directory, use Python 3.12 and run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python snake_game_dqn_v2.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The game opens full screen and loads `snake_dqn_v2_best.pt` on the CPU. Press **1–4** to change speed, **F** to toggle fullscreen, **R** to restart or **Esc** to quit.

## How V2 chooses a move

The deep Q-network maps 27 inputs to four direction scores through hidden layers of 128, 128 and 64 units. The game filters unsafe moves and ranks the remaining choices using the network score, progress toward food and the fraction of the board reachable by flood fill. This lets the agent weigh a nearby apple against the risk of getting trapped.

## Training and evaluation

The V2 trainer supports a 35 × 25 practice board and a 73 × 47 fine-tuning board. The included V2 log ends at episode 2,000 with an average score of 27.04 over the last 50 episodes. The video uses a smaller board and shows a single run.

Run `python snake_live_chart.py` to inspect the V2 log. To train, use a separate copy of the repository so the trainer can write its own logs and checkpoints. Run `python snake_train_dqn_v2.py` for the default stage 2 setup. The trainer saves its new best weights as `snake_dqn_v2_best_new.pt`. Change `MODEL_PATH` in the V2 game to try them.

For the earlier model, run `python snake_game_dqn.py`. Its training script is `snake_train_dqn_csv.py`.
