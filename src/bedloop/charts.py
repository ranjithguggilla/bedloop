"""README and report charts, drawn from the files the pipeline writes."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import ASSET_DIR, OUTPUT_DIR  # noqa: E402

INK = "#1f2933"
MODEL = "#1b6ca8"
LACE = "#d98324"
GREY = "#8b96a3"
RED = "#c0392b"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.dpi": 140,
        "savefig.bbox": "tight",
    }
)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def model_comparison(m: dict, out: Path) -> None:
    cv = pd.DataFrame(m["cv"])
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    colors = [MODEL if n == m["shipped"] else GREY for n in cv["model"]]
    ax[0].barh(cv["model"], cv["cv_log_loss"], xerr=cv["cv_se"], color=colors)
    ax[0].set_xlim(0.325, 0.36)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("grouped 5-fold log loss (lower is better)")
    ax[0].set_title("Selection on training patients")
    test = pd.DataFrame(m["test"]).T.loc[cv["model"]]
    ax[1].barh(cv["model"], test["auc"], color=colors)
    ax[1].set_xlim(0.5, 0.7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("test ROC-AUC")
    ax[1].set_title("Held-out patients")
    for i, v in enumerate(test["auc"]):
        ax[1].text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
    _save(fig, out)


def capacity_curve(preds: pd.DataFrame, capacity: float, out: Path) -> None:
    y = preds["y"].to_numpy()
    rates = np.linspace(0.01, 1.0, 100)
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for col, label, color in (("p_shipped", "boosting", MODEL), ("p_lace", "LACE-style", LACE)):
        order = np.lexsort((np.arange(len(y)), -preds[col].to_numpy()))
        cum = np.cumsum(y[order]) / y.sum()
        idx = (rates * len(y)).astype(int) - 1
        ax.plot(rates, cum[idx], label=label, color=color, lw=2)
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="random list")
    ax.axvline(capacity, color=RED, lw=1, ls=":")
    ax.text(capacity + 0.01, 0.06, "team capacity", color=RED, fontsize=9)
    ax.set_xlabel("share of discharges called")
    ax.set_ylabel("share of 30-day readmissions reached")
    ax.set_title("What a call list reaches")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, out)


def calibration(table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    top = max(table["mean_pred"].max(), table["observed"].max()) * 1.1
    ax.plot([0, top], [0, top], color=GREY, ls="--")
    ax.plot(table["mean_pred"], table["observed"], "o-", color=MODEL)
    ax.set_xlabel("mean predicted risk (decile)")
    ax.set_ylabel("observed readmission rate")
    ax.set_title("Calibration on held-out patients")
    _save(fig, out)


def decision_curve(dc: pd.DataFrame, break_even: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.plot(dc["threshold"], dc["model"], color=MODEL, lw=2, label="boosting")
    ax.plot(dc["threshold"], dc["lace"], color=LACE, lw=2, label="LACE-style")
    ax.plot(dc["threshold"], dc["treat_all"], color=GREY, ls="--", label="call everyone")
    ax.axhline(0, color=INK, lw=0.8, label="call no one")
    ax.axvline(break_even, color=RED, ls=":", lw=1)
    ax.text(break_even + 0.005, 0.045, "break-even risk", color=RED, fontsize=9)
    ax.set_ylim(-0.02, 0.06)
    ax.set_xlabel("risk threshold for a call")
    ax.set_ylabel("net benefit per discharge")
    ax.set_title("Decision curve")
    ax.legend(frameon=False)
    _save(fig, out)


def split_study(study: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ypos = {("full_logit", "patient"): 3, ("full_logit", "row"): 2,
            ("boosting", "patient"): 1, ("boosting", "row"): 0}  # fmt: skip
    for (model, split), g in study.groupby(["model", "split"]):
        y = ypos[(model, split)]
        ax.scatter(g["auc"], [y] * len(g), color=MODEL if split == "patient" else LACE, s=30)
        ax.plot([g["auc"].mean()] * 2, [y - 0.25, y + 0.25], color=INK, lw=2)
    ax.set_yticks(list(ypos.values()), [f"{m}, {s} split" for (m, s) in ypos])
    ax.set_xlabel("test ROC-AUC over five seeds (bar is the mean)")
    ax.set_title("Splitting by encounter versus by patient")
    _save(fig, out)


def fairness(race: pd.DataFrame, age: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6))
    for a, table, title in ((ax[0], race, "by race"), (ax[1], age, "by age band")):
        t = table[table["n"] >= 200].sort_values("recall")
        pos = np.arange(len(t))
        a.barh(
            pos - 0.2, t["recall"], height=0.4, color=MODEL, label="share of readmissions reached"
        )
        a.barh(pos + 0.2, t["flag_rate"], height=0.4, color=GREY, label="group called")
        a.set_yticks(pos, [f"{g} (n={n})" for g, n in zip(t["group"], t["n"], strict=True)])
        a.set_title(title)
        a.set_xlim(0, 0.6)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        frameon=False,
        fontsize=9,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
    )
    _save(fig, out)


def economics_grid(path: Path, out: Path) -> None:
    g = pd.read_csv(path).pivot(
        index="cost_per_readmission", columns="effect", values="net_per_year"
    )
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    im = ax.imshow(g.to_numpy() / 1e6, cmap="Blues", aspect="auto", origin="lower")
    ax.set_xticks(range(len(g.columns)), [f"{c:.0%}" for c in g.columns])
    ax.set_yticks(range(len(g.index)), [f"${v:,.0f}" for v in g.index])
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.to_numpy()[i, j] / 1e6
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    color="white" if v > g.to_numpy().max() / 2e6 else INK, fontsize=9)  # fmt: skip
    ax.set_xlabel("share of caught readmissions prevented by a call")
    ax.set_ylabel("cost of one readmission")
    ax.set_title("Net saving per year, $ million")
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save(fig, out)


def make_all(out_dir: Path = OUTPUT_DIR, asset_dir: Path = ASSET_DIR) -> list[Path]:
    m = json.loads((out_dir / "metrics.json").read_text())
    preds = pd.read_csv(out_dir / "test_predictions.csv")
    cap = (
        m["economics"]["assumptions"]["calls_per_day"]
        / m["economics"]["assumptions"]["discharges_per_day"]
    )
    made = []

    def go(name, fn, *args):
        path = asset_dir / name
        fn(*args, path)
        made.append(path)

    go("model_comparison.png", model_comparison, m)
    go("capacity_curve.png", capacity_curve, preds, cap)
    go("calibration.png", calibration, pd.read_csv(out_dir / "calibration_table.csv"))
    go(
        "decision_curve.png",
        decision_curve,
        pd.read_csv(out_dir / "decision_curve.csv"),
        m["economics"]["break_even_probability"],
    )
    go("split_study.png", split_study, pd.read_csv(out_dir / "split_study.csv"))
    go(
        "fairness.png",
        fairness,
        pd.read_csv(out_dir / "audit_race.csv"),
        pd.read_csv(out_dir / "audit_age_band.csv"),
    )
    go("economics_grid.png", economics_grid, out_dir / "economics_sensitivity.csv")
    return made
