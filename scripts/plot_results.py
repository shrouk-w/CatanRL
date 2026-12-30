"""Generate thesis plots directly from CatanRL CSV results."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np

NAMES = ["PPO - MLP", "DQN - MLP", "AlphaZero - MLP", "PPO - GNN", "PPO - Transformer"]
RUNS = ["ppo_mlp_seed_42", "dqn_mlp_seed_42", "alphazero_mlp_v2_seed_42",
        "ppo_gnn_seed_42", "ppo_transformer_seed_42"]
SCENARIOS = ["random", "balanced", "expansion", "city", "mixed"]
WEIGHTS = np.array([.10, .25, .20, .20, .25])
STYLES = [("#444444", "-"), ("#9b6026", "--"), ("#78579e", "-."),
          ("#137466", "-"), ("#28619c", ":")]
ALIASES = dict(zip(["ppo_mlp", "dqn_mlp_seed_42", "alphazero_mlp", "ppo_gnn", "ppo_transformer"], NAMES))
PLOTS = {
    1: "iteracje_czas",
    2: "wwr_iteracje",
    3: "srednie_punkty",
    4: "baseline_algorytmy",
    5: "baseline_architektury",
    6: "turniej_koncowy",
    7: "punkty_algorytmy",
    8: "punkty_architektury",
    9: "przerwane_rozgrywki",
    10: "srednia_liczba_tur",
    11: "tury_w_wygranych",
    12: "tury_algorytmy",
    13: "tury_architektury",
    14: "alphazero_szczegoly",
    15: "turniej_sklady",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.fontsize": 8,
    "svg.fonttype": "path", "pdf.fonttype": 42,
})

def read_csv(root, run, name):
    with (root / run / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read_runs(root):
    data = []
    for name, run in zip(NAMES, RUNS):
        t = read_csv(root, run, "training_metrics")
        e = read_csv(root, run, "baseline_evaluation")
        if run.startswith("alphazero"):
            # Only the committed part of the original run was migrated.
            old = "alphazero_mlp_seed_42"
            t = [r for r in read_csv(root, old, "training_metrics") if int(r["iteration"]) <= 50] + t
            e = [r for r in read_csv(root, old, "baseline_evaluation") if int(r["iteration"]) <= 50] + e
        t = sorted({int(r["iteration"]): r for r in t}.values(), key=lambda r: int(r["iteration"]))
        it = np.array([int(r["iteration"]) for r in t])
        hours = np.cumsum([float(r["iteration_time"]) for r in t]) / 3600
        by_iteration = {}
        for r in e:
            by_iteration.setdefault(int(r["iteration"]), {})[r["scenario"]] = r
        ei = np.array(sorted(by_iteration))
        if not np.all(np.isin(ei, it)):
            raise ValueError(f"{run}: brak danych treningowych dla części ewaluacji")
        def collect(column):
            return np.array([[float(by_iteration[i][s][column]) for s in SCENARIOS] for i in ei])
        games = collect("games")
        wins = collect("wins")
        wr = collect("win_rate")
        vp = collect("average_points")
        turns = collect("average_turns")
        # No wins means no measurement, not a win in zero turns.
        win_turns = np.where(wins > 0, collect("average_winning_turns"), np.nan)
        trunc = collect("truncated")
        win_total = wins.sum(axis=1)
        avg_win_turns = np.divide(
            np.nansum(win_turns * wins, axis=1), win_total,
            out=np.full(len(ei), np.nan), where=win_total > 0,
        )
        representative = int(read_csv(root, run, "final_tournament")[0]["model"].split("_")[-1])
        data.append(dict(name=name, it=it, hours=hours,
                         steps=int(float(t[-1]["environment_steps"])), ei=ei, wr=wr,
                         wwr=wr @ WEIGHTS, vp=vp, turns=turns,
                         mean_vp=(vp * games).sum(axis=1) / games.sum(axis=1),
                         mean_turns=(turns * games).sum(axis=1) / games.sum(axis=1),
                         mean_win_turns=avg_win_turns,
                         truncated=trunc.sum(axis=1) / games.sum(axis=1),
                         representative=representative))
    return data

def save(fig, out, number):
    name = f"{number:02d}_{PLOTS[number]}"
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
    print(f"Zapisano: {name}.svg i .pdf", flush=True)

def decorate(ax, percent=False, logarithmic=False):
    ax.grid(axis="y", color=".86", linewidth=.65)
    ax.set_ylim(bottom=0 if not logarithmic else None)
    ax.set_xlim(left=0)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))

def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=.24)

def line(ax, d, j, x, y):
    color, style = STYLES[j]
    ax.plot(d[x], d[y], color=color, linestyle=style, linewidth=1.35, label=d["name"])

def curves(data, out, number, x, y, ylabel, percent=False):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for j, d in enumerate(data):
        line(ax, d, j, x, y)
    ax.set_xlabel("Czas iteracji treningowych [h]" if x == "hours" else "Iteracja treningu")
    ax.set_ylabel(ylabel)
    decorate(ax, percent)
    # AlphaZero has a different iteration budget. A separate detail plot
    # (14) is provided, rather than relabelling or rescaling its iterations.
    legend(fig, ax)
    save(fig, out, number)

def panels(data, out, number, indices, metric, ylabel, percent=False):
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.5), sharex=True)
    for k, scenario in enumerate(SCENARIOS):
        ax = axs.flat[k]
        for j in indices:
            d = data[j]
            color, style = STYLES[j]
            ax.plot(d["ei"], d[metric][:, k], color=color, linestyle=style,
                    linewidth=1.2, label=d["name"])
        ax.set_title(scenario.capitalize())
        decorate(ax, percent)
        ax.tick_params(labelbottom=True, labelsize=7.5)
        if percent:
            peak = max(float(data[j][metric][:, 1:].max()) for j in indices)
            ax.set_ylim(0, 1.02 if k == 0 else min(1.02, max(.125, np.ceil(peak * 20) / 20 + .01)))
        elif metric == "vp":
            peak = max(float(data[j][metric].max()) for j in indices)
            ax.set_ylim(0, max(10.5, peak * 1.05))
        # Turn counts have very different ranges by scenario; each axis
        # is independently scaled and remains labelled.
    axs.flat[-1].axis("off")
    handles, labels = axs.flat[0].get_legend_handles_labels()
    axs.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.supxlabel("Iteracja treningu", fontsize=9)
    fig.supylabel(ylabel, fontsize=9)
    fig.tight_layout()
    save(fig, out, number)

def final_ranking(root, out):
    ranking = read_csv(root, "models_tournament", "ranking")
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.8), sharey=True)
    labels = [ALIASES[r["model"]] for r in ranking]
    for ax, key, xlabel in zip(axs, ["win_rate", "average_points"],
                               ["Współczynnik zwycięstw", "Średnia punktów zwycięstwa"]):
        values = [float(r[key]) for r in ranking]
        ax.barh(labels, values, height=.58, color=["#137466"] + ["#777777"] * (len(values)-1))
        limit = max(.9 if key == "win_rate" else 10.8, max(values)*1.17)
        for i, v in enumerate(values):
            txt = (f"{100*v:.2f}%" if key == "win_rate" else f"{v:.2f}").replace(".", ",")
            ax.text(v + limit * .015, i, txt, va="center", fontsize=8)
        ax.set_xlim(0, limit)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=".88")
        if key == "win_rate":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axs[0].invert_yaxis()
    save(fig, out, 6)

def az_detail(data, out):
    d = data[2]
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.8), sharex=True)
    for k, scenario in enumerate(SCENARIOS):
        c, ls = STYLES[k]
        axs[0].plot(d["ei"], d["wr"][:, k], color=c, linestyle=ls, label=scenario.capitalize())
        axs[1].plot(d["ei"], d["vp"][:, k], color=c, linestyle=ls)
    axs[0].set_ylabel("Współczynnik zwycięstw")
    axs[1].set_ylabel("Średnia punktów")
    axs[1].set_xlabel("Iteracja treningu")
    decorate(axs[0], True)
    decorate(axs[1])
    legend(fig, axs[0])
    fig.subplots_adjust(hspace=.2, bottom=.22)
    save(fig, out, 14)

def lineups(root, out):
    rows = read_csv(root, "models_tournament", "lineups")
    ids = sorted({int(r["lineup"]) for r in rows})
    data = np.full((len(ids), len(NAMES)+1), np.nan)
    for row in rows:
        i = ids.index(int(row["lineup"]))
        j = NAMES.index(ALIASES[row["model"]])
        data[i, j] = float(row["win_rate"])
        data[i, -1] = float(row["truncated_games"]) / float(row["games"])
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    cmap = plt.get_cmap("Greens").copy()
    cmap.set_bad("#eeeeee")
    ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(NAMES)+1), labels=[n.replace(" - ", "\n") for n in NAMES]+["Przerwane"])
    ax.set_yticks(range(len(ids)), labels=[f"Skład {i}" for i in ids])
    for i in range(len(ids)):
        for j in range(len(NAMES)+1):
            v = data[i, j]
            label = "brak" if np.isnan(v) else f"{100*v:.1f}%".replace(".", ",")
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if v > .65 else "black", fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, out, 15)

def summary(data, out):
    with (out / "podsumowanie.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "iterations", "hours", "environment_steps", "best_iteration",
                    "best_wwr", "final_wwr", "representative_iteration", "representative_wwr",
                    *[f"representative_{s}" for s in SCENARIOS]])
        for d in data:
            i = np.argmax(d["wwr"])
            r = np.where(d["ei"] == d["representative"])[0][0]
            w.writerow([d["name"], d["it"][-1], d["hours"][-1], d["steps"],
                        d["ei"][i], d["wwr"][i], d["wwr"][-1],
                        d["representative"], d["wwr"][r], *d["wr"][r]])

def main():
    parser = argparse.ArgumentParser(description="Wykresy wyników CatanRL")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/plots"))
    parser.add_argument("--plots", nargs="+", type=int, choices=sorted(PLOTS),
                        default=sorted(PLOTS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = read_runs(args.results)
    print(f"Generowanie {len(args.plots)} wykresów w {args.output.resolve()}", flush=True)
    for n in args.plots:
        if n == 1:
            curves(data, args.output, n, "hours", "it", "Liczba iteracji")
        elif n == 2:
            curves(data, args.output, n, "ei", "wwr", "Ważony współczynnik zwycięstw", True)
        elif n == 3:
            curves(data, args.output, n, "ei", "mean_vp", "Średnia punktów zwycięstwa")
        elif n in (4, 5, 7, 8, 12, 13):
            indices = [0, 1, 2] if n in (4, 7, 12) else [0, 3, 4]
            metric, label = ("wr", "Współczynnik zwycięstw") if n in (4, 5) else (
                ("vp", "Średnia punktów zwycięstwa") if n in (7, 8) else ("turns", "Średnia liczba tur"))
            panels(data, args.output, n, indices, metric, label, metric == "wr")
        elif n == 6:
            final_ranking(args.results, args.output)
        elif n == 9:
            curves(data, args.output, n, "ei", "truncated", "Odsetek przerwanych rozgrywek", True)
        elif n == 10:
            curves(data, args.output, n, "ei", "mean_turns", "Średnia liczba tur")
        elif n == 11:
            curves(data, args.output, n, "ei", "mean_win_turns", "Średnia liczba tur w wygranych grach")
        elif n == 14:
            az_detail(data, args.output)
        elif n == 15:
            lineups(args.results, args.output)
    summary(data, args.output)

if __name__ == "__main__":
    main()
