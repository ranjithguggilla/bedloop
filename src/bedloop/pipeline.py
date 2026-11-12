"""End-to-end study: split by patient, choose a model, test it, audit it, price it."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import cross_val_predict

from . import data, economics, evaluate, fairness, features, models, splits, table1
from .config import ECON, OUTPUT_DIR, SEED, TARGET
from .worklist import daily_list

FLAG_RATES = (0.05, 0.10, 0.20, 0.30)
CAPACITY_RATE = ECON.calls_per_day / ECON.discharges_per_day  # 0.20


def _fit_predict(name, X, y, train, test):
    model, cols = models.make(name)
    model.fit(X.iloc[train][cols], y[train])
    return model, model.predict_proba(X.iloc[test][cols])[:, 1]


def select_model(X, y, groups, train) -> tuple[list[dict], str, float]:
    """Grouped cross-validation on the training patients, then the one-standard-error rule."""
    folds = list(splits.grouped_folds(groups.iloc[train], 5))
    rows = []
    for name in models.COMPLEXITY_ORDER:
        model, cols = models.make(name)
        losses, aucs = [], []
        for tr, va in folds:
            m, _ = models.make(name)
            m.fit(X.iloc[train[tr]][cols], y[train[tr]])
            p = np.clip(m.predict_proba(X.iloc[train[va]][cols])[:, 1], 1e-6, 1 - 1e-6)
            losses.append(log_loss(y[train[va]], p))
            aucs.append(roc_auc_score(y[train[va]], p))
        rows.append(
            {
                "model": name,
                "cv_log_loss": float(np.mean(losses)),
                "cv_se": float(np.std(losses, ddof=1) / np.sqrt(len(losses))),
                "cv_auc": float(np.mean(aucs)),
            }
        )
    best = min(rows, key=lambda r: r["cv_log_loss"])
    margin = best["cv_se"]
    chosen = next(r for r in rows if r["cv_log_loss"] <= best["cv_log_loss"] + margin)
    return rows, chosen["model"], margin


def _split_study(X, y, groups, names=("full_logit", "boosting"), seeds=range(5)):
    out = []
    for seed in seeds:
        for kind in ("patient", "row"):
            if kind == "patient":
                tr, te = splits.patient_split(groups, 0.2, seed)
            else:
                tr, te = splits.row_split(len(y), 0.2, seed)
            overlap = splits.patient_overlap(groups, tr, te)
            for name in names:
                _, p = _fit_predict(name, X, y, tr, te)
                out.append(
                    {
                        "seed": seed,
                        "split": kind,
                        "model": name,
                        "auc": roc_auc_score(y[te], p),
                        "overlap": overlap,
                    }
                )
    df = pd.DataFrame(out)
    return df


def _expired_study(seed: int = SEED) -> dict:
    """What leaving death and hospice discharges in does to the headline AUC."""
    raw = data.add_target(data.load_raw())
    Xr = features.build_features(raw)
    yr = raw[TARGET].to_numpy()
    gr = raw["patient_nbr"]
    tr, te = splits.patient_split(gr, 0.2, seed)
    _, p = _fit_predict("boosting", Xr, yr, tr, te)
    eligible = (
        ~raw["discharge_disposition_id"]
        .iloc[te]
        .isin(data.NON_READMITTABLE_DISPOSITIONS)
        .to_numpy()
    )
    excluded_share = float((~eligible).mean())
    return {
        "rows_removed": int(
            (
                ~raw["discharge_disposition_id"].map(
                    lambda v: v not in data.NON_READMITTABLE_DISPOSITIONS
                )
            ).sum()
        ),
        "readmit_rate_removed": float(
            raw.loc[
                raw["discharge_disposition_id"].isin(data.NON_READMITTABLE_DISPOSITIONS), TARGET
            ].mean()
        ),
        "auc_all_rows": float(roc_auc_score(yr[te], p)),
        "auc_eligible_rows": float(roc_auc_score(yr[te][eligible], p[eligible])),
        "excluded_share_of_test": excluded_share,
    }


def _daily_lists(y, p_model, p_lace, noise) -> dict:
    """Replay the held-out fold as days of discharges, filling each day's calls with a heap."""
    per_day, k = ECON.discharges_per_day, ECON.calls_per_day
    days = len(y) // per_day
    caught = {"model": [], "lace": [], "random": []}
    agrees = True
    for d in range(days):
        sl = slice(d * per_day, (d + 1) * per_day)
        idx = np.arange(sl.start, sl.stop)
        for label, score in (("model", p_model), ("lace", p_lace), ("random", noise)):
            picked = daily_list(((float(score[i]), int(i)) for i in idx), k)
            chosen = np.array([item for _, item in picked])
            caught[label].append(float(y[chosen].sum()))
            if label == "model":
                ref = idx[np.argsort(-score[idx], kind="stable")[:k]]
                agrees &= set(ref.tolist()) == set(chosen.tolist())
    return {
        "days": days,
        "heap_matches_sort": bool(agrees),
        "readmissions_per_day": {k_: float(np.mean(v)) for k_, v in caught.items()},
        "readmissions_in_day_sd": {k_: float(np.std(v, ddof=1)) for k_, v in caught.items()},
        "all_readmissions_per_day": float(y[: days * per_day].sum() / days),
    }


def run(out_dir: Path = OUTPUT_DIR, sample: int | None = None, n_boot: int = 300) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = data.add_target(data.load_raw())
    df, removed = data.exclude_non_readmittable(raw)
    if sample:
        df = df.sample(sample, random_state=SEED).reset_index(drop=True)
    X = features.build_features(df)
    y = df[TARGET].to_numpy()
    groups = df["patient_nbr"]
    result: dict = {"seed": SEED}

    result["data"] = {
        "encounters_raw": int(len(raw)),
        "removed_death_or_hospice": removed,
        "encounters": int(len(df)),
        "patients": int(groups.nunique()),
        "encounters_per_patient_max": int(groups.value_counts().max()),
        "patients_with_repeat_stays": int((groups.value_counts() > 1).sum()),
        "readmit_30d_rate": float(y.mean()),
    }

    table1.cohort_table(X, y).to_csv(out_dir / "table1.csv")

    train, test = splits.patient_split(groups, 0.2, SEED)
    result["split"] = {
        "train_encounters": int(len(train)),
        "test_encounters": int(len(test)),
        "train_patients": int(groups.iloc[train].nunique()),
        "test_patients": int(groups.iloc[test].nunique()),
        "patient_overlap": splits.patient_overlap(groups, train, test),
    }

    cv_rows, shipped, margin = select_model(X, y, groups, train)
    result["cv"] = cv_rows
    result["shipped"] = shipped
    result["one_se_margin"] = margin

    preds = {}
    fitted = {}
    for name in models.COMPLEXITY_ORDER:
        fitted[name], preds[name] = _fit_predict(name, X, y, train, test)
    yt = y[test]
    result["test"] = {name: evaluate.summary(yt, preds[name]) for name in preds}

    # Calibration of the shipped model, raw against isotonic fitted on out-of-fold training scores.
    ship_model, ship_cols = models.make(shipped)
    oof = cross_val_predict(
        ship_model, X.iloc[train][ship_cols], y[train], method="predict_proba",
        cv=list(splits.grouped_folds(groups.iloc[train], 5)),
    )[:, 1]  # fmt: skip
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, y[train])
    p_ship = preds[shipped]
    p_iso = iso.predict(p_ship)
    result["calibration"] = {
        "raw": evaluate.summary(yt, p_ship),
        "isotonic": evaluate.summary(yt, np.clip(p_iso, 1e-4, 1 - 1e-4)),
    }
    cal_table = evaluate.calibration_table(yt, p_ship)
    cal_table.to_csv(out_dir / "calibration_table.csv", index=False)

    # Patient-cluster bootstrap for the headline numbers and the main contrasts.
    p_lace = preds["lace_only"]
    p_compact = preds["compact_logit"]
    test_groups = groups.iloc[test].to_numpy()
    rng = np.random.default_rng(SEED)
    capacity_rank_noise = rng.random(len(test))  # tie-break, and the random-list baseline

    def stats(idx):
        a, b, c = yt[idx], p_ship[idx], p_lace[idx]
        d = p_compact[idx]
        auc_s, auc_l, auc_c = (roc_auc_score(a, v) for v in (b, c, d))
        cap_s = evaluate.capture_at(a, b, CAPACITY_RATE)
        cap_l = evaluate.capture_at(a, c, CAPACITY_RATE)
        return np.array(
            [auc_s, auc_l, auc_s - auc_l, auc_s - auc_c, cap_s["precision"], cap_l["precision"],
             cap_s["lift"], cap_s["recall"]]
        )  # fmt: skip

    boot = evaluate.cluster_bootstrap(test_groups, stats, n_boot=n_boot, seed=SEED)
    names = ["auc_shipped", "auc_lace", "auc_gain_vs_lace", "auc_gain_vs_compact",
             "precision_at_capacity", "precision_at_capacity_lace", "lift_at_capacity",
             "recall_at_capacity"]  # fmt: skip
    result["bootstrap"] = {
        n: {"lo": evaluate.interval(boot[:, i])[0], "hi": evaluate.interval(boot[:, i])[1]}
        for i, n in enumerate(names)
    }

    # Capacity: what a fixed share of calls catches.
    cap = []
    for rate in FLAG_RATES:
        row = {"flag_rate": rate}
        for label, score in (("model", p_ship), ("lace", p_lace)):
            c = evaluate.capture_at(yt, score, rate)
            row[f"{label}_precision"] = c["precision"]
            row[f"{label}_recall"] = c["recall"]
            row[f"{label}_lift"] = c["lift"]
        row["random_recall"] = rate
        cap.append(row)
    result["capacity"] = cap

    # Economics at the care team's capacity, on the held-out outcomes.
    k_cut = np.quantile(p_ship, 1 - CAPACITY_RATE)
    # LACE has many ties, so every list takes exactly k rows with a random tie-break.
    k = int(round(len(test) * CAPACITY_RATE))
    flag_lace = np.zeros(len(test), bool)
    flag_lace[np.lexsort((capacity_rank_noise, -p_lace))[:k]] = True
    flag_random = np.zeros(len(test), bool)
    flag_random[np.argsort(capacity_rank_noise)[:k]] = True
    flag_model = np.zeros(len(test), bool)
    flag_model[np.lexsort((capacity_rank_noise, -p_ship))[:k]] = True
    econ_rows = {}
    for label, flag in (("model", flag_model), ("lace", flag_lace), ("random", flag_random)):
        v = economics.outreach_value(yt, flag)
        v["net_per_1000_discharges"] = v["net"] / len(test) * 1000
        v["net_per_year"] = economics.per_year(v["net"] / len(test))
        econ_rows[label] = v
    result["daily_lists"] = _daily_lists(yt, p_ship, p_lace, capacity_rank_noise)
    result["economics"] = {
        "assumptions": {
            "cost_per_readmission": ECON.cost_per_readmission,
            "cost_per_outreach": ECON.cost_per_outreach,
            "effect_of_outreach": ECON.effect_of_outreach,
            "calls_per_day": ECON.calls_per_day,
            "discharges_per_day": ECON.discharges_per_day,
        },
        "break_even_probability": economics.break_even_probability(),
        "share_above_break_even": float((p_ship >= economics.break_even_probability()).mean()),
        "lists": econ_rows,
        "break_even_effect_model": economics.break_even_effect(float(yt[flag_model].mean())),
        "break_even_effect_random": economics.break_even_effect(float(yt[flag_random].mean())),
    }

    gain = evaluate.cluster_bootstrap(
        test_groups,
        lambda idx: np.array(
            [
                economics.outreach_value(yt[idx], flag_model[idx])["net"] / len(idx) * 1000,
                economics.outreach_value(yt[idx], flag_lace[idx])["net"] / len(idx) * 1000,
                economics.outreach_value(yt[idx], flag_random[idx])["net"] / len(idx) * 1000,
            ]
        ),
        n_boot=n_boot,
        seed=SEED + 1,
    )
    result["economics"]["net_per_1000_ci"] = {
        "model": evaluate.interval(gain[:, 0]),
        "lace": evaluate.interval(gain[:, 1]),
        "random": evaluate.interval(gain[:, 2]),
        "model_minus_lace": evaluate.interval(gain[:, 0] - gain[:, 1]),
        "model_minus_random": evaluate.interval(gain[:, 0] - gain[:, 2]),
    }
    grid = []
    for eff in (0.10, 0.15, 0.20, 0.25, 0.30):
        for cost in (8_000, 12_000, 15_000, 20_000):
            from dataclasses import replace

            e = replace(ECON, effect_of_outreach=eff, cost_per_readmission=cost)
            v = economics.outreach_value(yt, flag_model, e)
            grid.append(
                {"effect": eff, "cost_per_readmission": cost,
                 "net_per_year": economics.per_year(v["net"] / len(test), e)}
            )  # fmt: skip
    pd.DataFrame(grid).to_csv(out_dir / "economics_sensitivity.csv", index=False)

    # Unconstrained list: everyone above the break-even probability.
    free = p_ship >= economics.break_even_probability()
    fv = economics.outreach_value(yt, free)
    result["economics"]["unconstrained"] = {
        "flag_share": float(free.mean()),
        "net_per_year": economics.per_year(fv["net"] / len(test)),
        "net_per_1000": fv["net"] / len(test) * 1000,
    }

    nb = evaluate.net_benefit(yt, p_ship, np.arange(0.03, 0.41, 0.01))
    nb["lace"] = evaluate.net_benefit(yt, p_lace, np.arange(0.03, 0.41, 0.01))["model"]
    nb.to_csv(out_dir / "decision_curve.csv", index=False)

    # Group audit.
    audit_frame = pd.DataFrame(
        {
            "race": X["race"].iloc[test].to_numpy(),
            "gender": X["gender"].iloc[test].to_numpy(),
            "age_band": pd.cut(
                X["age_mid"].iloc[test], [0, 40, 60, 80, 100],
                labels=["under 40", "40-59", "60-79", "80+"], right=False,
            ).astype(str).to_numpy(),
        }
    )  # fmt: skip
    fair = {}
    for col in ("race", "gender", "age_band"):
        t = fairness.audit(audit_frame, yt, p_ship, col, CAPACITY_RATE)
        t.to_csv(out_dir / f"audit_{col}.csv", index=False)
        fair[col] = t.to_dict(orient="records")
    result["fairness"] = fair

    # Leakage and robustness studies.
    study = _split_study(X, y, groups)
    study.to_csv(out_dir / "split_study.csv", index=False)
    agg = (
        study.groupby(["model", "split"])
        .agg(auc=("auc", "mean"), sd=("auc", "std"), overlap=("overlap", "mean"))
        .reset_index()
    )
    result["split_study"] = agg.to_dict(orient="records")
    result["expired_study"] = _expired_study()
    otr, ote = splits.ordered_split(df["encounter_id"], 0.2)
    _, p_ord = _fit_predict(shipped, X, y, otr, ote)
    result["ordered_split"] = {
        "auc": float(roc_auc_score(y[ote], p_ord)),
        "patient_overlap": splits.patient_overlap(groups, otr, ote),
        "base_rate_train": float(y[otr].mean()),
        "base_rate_test": float(y[ote].mean()),
    }

    # Predictions for charts and the app bundle.
    pd.DataFrame(
        {"y": yt, "p_shipped": p_ship, "p_lace": p_lace, "p_compact": p_compact,
         "p_isotonic": p_iso, "group": test_groups}
    ).to_csv(out_dir / "test_predictions.csv", index=False)  # fmt: skip

    ref = {c: float(X[c].iloc[train].median()) for c in features.NUMERIC}
    ref.update({c: X[c].iloc[train].mode().iat[0] for c in features.CATEGORICAL})
    joblib.dump(
        {
            "model": fitted[shipped],
            "name": shipped,
            "columns": models.CANDIDATES[shipped][1],
            "reference": ref,
            "capacity_threshold": float(k_cut),
            "base_rate": float(y[train].mean()),
        },
        out_dir / "model.joblib",
    )

    result["runtime_seconds"] = round(time.time() - t0, 1)
    with open(out_dir / "metrics.json", "w") as fh:
        json.dump(result, fh, indent=2, default=float)
    return result
