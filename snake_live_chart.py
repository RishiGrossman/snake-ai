import csv
import os
import matplotlib.pyplot as plt

CSV_PATH = "training_log_v2.csv"

REFRESH_SPEEDS = {
    "1": 5.0,
    "2": 2.0,
    "3": 0.75,
    "4": 0.2,
}

refresh_seconds = 2.0
SHOW_LAST_N = 300
PAUSED = False


def read_csv():
    if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        return [], [], [], [], [], None

    rows = []

    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                episode = int(row["episode"])
                avg_score = float(row["avg_score"])
                recent_best = float(row["recent_best"])
                epsilon = float(row["epsilon"])
                grid_w = int(row["grid_w"])
                grid_h = int(row["grid_h"])

                max_possible = grid_w * grid_h - 3

                # Skip broken/impossible values
                if episode < 0:
                    continue
                if avg_score < 0 or recent_best < 0:
                    continue
                if avg_score > max_possible or recent_best > max_possible:
                    continue
                if epsilon < 0 or epsilon > 1:
                    continue

                rows.append({
                    "episode": episode,
                    "avg_score": avg_score,
                    "recent_best": recent_best,
                    "epsilon": epsilon,
                    "stage": row.get("stage"),
                    "grid_w": grid_w,
                    "grid_h": grid_h,
                    "avg_window": row.get("avg_window"),
                    "steps": row.get("steps"),
                    "device": row.get("device"),
                })

            except Exception:
                continue

    if not rows:
        return [], [], [], [], [], None

    # If episode numbers restart, only show the latest run
    latest_start = 0
    for i in range(1, len(rows)):
        if rows[i]["episode"] < rows[i - 1]["episode"]:
            latest_start = i

    rows = rows[latest_start:]

    episodes = [r["episode"] for r in rows]
    avg_scores = [r["avg_score"] for r in rows]
    recent_best = [r["recent_best"] for r in rows]
    epsilons = [r["epsilon"] for r in rows]

    best_so_far = []
    current_best = 0
    for score in recent_best:
        current_best = max(current_best, score)
        best_so_far.append(current_best)

    return episodes, avg_scores, recent_best, best_so_far, epsilons, rows[-1]


def on_key(event):
    global refresh_seconds, SHOW_LAST_N, PAUSED

    if event.key in REFRESH_SPEEDS:
        refresh_seconds = REFRESH_SPEEDS[event.key]
        print(f"[Chart] Refresh speed set to {refresh_seconds}s")

    elif event.key == "a":
        SHOW_LAST_N = None
        print("[Chart] Showing all points")

    elif event.key == "l":
        SHOW_LAST_N = 300
        print("[Chart] Showing latest 300 points")

    elif event.key == "p":
        PAUSED = not PAUSED
        print("[Chart] Paused" if PAUSED else "[Chart] Resumed")

    elif event.key == "q":
        plt.close("all")


def metric_box(ax, x, y, title, value, subtitle=""):
    text = f"{title}\n{value}"
    if subtitle:
        text += f"\n{subtitle}"

    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.55", alpha=0.82),
    )


def main():
    global refresh_seconds

    plt.ion()
    plt.style.use("dark_background")

    fig, (ax_score, ax_eps) = plt.subplots(
        2,
        1,
        figsize=(13, 8),
        gridspec_kw={"height_ratios": [3, 1]},
    )

    try:
        fig.canvas.manager.set_window_title("Snake DQN V2 Training Dashboard")
    except Exception:
        pass

    fig.canvas.mpl_connect("key_press_event", on_key)

    while plt.fignum_exists(fig.number):
        if PAUSED:
            fig.suptitle(
                "Snake DQN V2 Training Dashboard - PAUSED",
                fontsize=17,
                weight="bold",
            )
            plt.pause(refresh_seconds)
            continue

        episodes, avg_scores, recent_best, best_so_far, epsilons, meta = read_csv()

        ax_score.clear()
        ax_eps.clear()

        fig.suptitle("Snake DQN V2 Training Dashboard", fontsize=17, weight="bold")

        if episodes:
            if SHOW_LAST_N is not None and len(episodes) > SHOW_LAST_N:
                episodes_plot = episodes[-SHOW_LAST_N:]
                avg_plot = avg_scores[-SHOW_LAST_N:]
                recent_best_plot = recent_best[-SHOW_LAST_N:]
                best_so_far_plot = best_so_far[-SHOW_LAST_N:]
                eps_plot = epsilons[-SHOW_LAST_N:]
            else:
                episodes_plot = episodes
                avg_plot = avg_scores
                recent_best_plot = recent_best
                best_so_far_plot = best_so_far
                eps_plot = epsilons

            # Score chart
            ax_score.plot(
                episodes_plot,
                avg_plot,
                marker="o",
                markersize=3,
                linewidth=2,
                label="Average Score",
            )

            ax_score.plot(
                episodes_plot,
                recent_best_plot,
                marker=".",
                markersize=5,
                linewidth=1.5,
                alpha=0.75,
                label="Recent Top Score",
            )

            ax_score.plot(
                episodes_plot,
                best_so_far_plot,
                linewidth=2.5,
                linestyle="--",
                label="Best Score Ever",
            )

            ax_score.set_title("Score Progress", fontsize=13, weight="bold")
            ax_score.set_ylabel("Score")
            ax_score.grid(True, alpha=0.25)
            ax_score.legend(loc="upper left")

            y_max = max(max(avg_plot), max(recent_best_plot), max(best_so_far_plot), 1)
            ax_score.set_ylim(0, y_max + max(2, y_max * 0.12))

            # Epsilon chart
            ax_eps.plot(
                episodes_plot,
                eps_plot,
                linewidth=2,
                label="Epsilon / Randomness",
            )

            ax_eps.set_title("Exploration Level", fontsize=12, weight="bold")
            ax_eps.set_xlabel("Episode")
            ax_eps.set_ylabel("Epsilon")
            ax_eps.set_ylim(0, 1)
            ax_eps.grid(True, alpha=0.25)
            ax_eps.legend(loc="upper right")

            latest_avg = avg_scores[-1]
            latest_recent_top = recent_best[-1]
            latest_best_ever = best_so_far[-1]
            latest_epsilon = epsilons[-1]
            latest_episode = episodes[-1]

            avg_window = meta.get("avg_window") if meta else "?"
            stage = meta.get("stage") if meta else "?"
            grid = f"{meta.get('grid_w')}x{meta.get('grid_h')}" if meta else "?"
            device = meta.get("device") if meta else "?"

            metric_box(
                ax_score,
                0.02,
                0.78,
                "AVERAGE SCORE",
                f"{latest_avg:.2f}",
                f"last {avg_window} episodes",
            )

            metric_box(
                ax_score,
                0.25,
                0.78,
                "RECENT TOP SCORE",
                f"{latest_recent_top:.0f}",
                f"best in last {avg_window}",
            )

            metric_box(
                ax_score,
                0.49,
                0.78,
                "BEST SCORE EVER",
                f"{latest_best_ever:.0f}",
                "highest seen this run",
            )

            metric_box(
                ax_score,
                0.73,
                0.78,
                "CURRENT EPSILON",
                f"{latest_epsilon:.4f}",
                "lower = less random",
            )

            info = (
                f"Episode: {latest_episode}\n"
                f"Stage: {stage}\n"
                f"Grid: {grid}\n"
                f"Device: {device}\n"
                f"Refresh: {refresh_seconds}s\n"
                f"Controls: 1/2/3/4 speed | P pause | L latest | A all | Q quit"
            )

            ax_score.text(
                0.99,
                0.02,
                info,
                transform=ax_score.transAxes,
                va="bottom",
                ha="right",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.45", alpha=0.75),
            )

        else:
            ax_score.text(
                0.5,
                0.5,
                f"Waiting for {CSV_PATH}...",
                transform=ax_score.transAxes,
                ha="center",
                va="center",
                fontsize=14,
            )
            ax_score.set_axis_off()
            ax_eps.set_axis_off()

        fig.tight_layout()
        plt.pause(refresh_seconds)


if __name__ == "__main__":
    main()