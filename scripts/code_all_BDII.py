#%%
# ==============================================================================================================
# A HYBRID MODEL OF AFFECTIVE TRANSITIONS IN TYPE II BIPOLAR DISORDER
# Hybrid multiscale hysteretic model for bipolar II disorder
#
# WERSJA BD-II — PEŁNY MODEL ARTYKUŁOWY: kalibracja zajętości stanów wg Tondo i wsp. (2017), tabela 2.
# Cel przy mu = 0 i T = 365: D*=97.5, H*=34.9, E=232.6 dnia.
# Zachowujemy szerokość histerezy: D*=0.35, H*=0.65.
# Zmieniamy położenia par progów; równania z_t i y_t są niezmienione.
# D*, H* są stanami matematycznymi, a nie diagnozami klinicznymi.
# Zwykłe uruchomienie wykonuje wszystkie 5 oryginalnych eksperymentów (sekcje 10–15),
# a następnie dodatkową kalibrację i analizę mu. Nie trzeba podawać flagi --full.
# ==============================================================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse

from dataclasses import replace
from pathlib import Path

from bipolar_model.model import (
    simulate_trajectory,
    STATE_E, STATE_H, STATE_D, STATE_LABELS,
    generate_covariates,
    make_controlled_covariates,
    ModelParams
)

from IPython.display import display

# Osobne katalogi, aby nie nadpisać wyników poprzedniej wersji.
BASE_DIR = Path(__file__).resolve().parent.parent
PLOTS_DIR = BASE_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. Segment Analysis and Trajectory Metrics
# ============================================================

def extract_segments(states):
    """
    Wyodrębnia ciągłe segmenty stanów D*, E, H*.
    """

    states = np.asarray(states, dtype=int)

    if len(states) == 0:
        return pd.DataFrame(columns=["state_code", "state", "start", "end", "duration"])

    rows = []

    start = 0
    current = states[0]

    for i in range(1, len(states)):
        if states[i] != current:
            rows.append({
                "state_code": current,
                "state": STATE_LABELS[current],
                "start": start + 1,
                "end": i,
                "duration": i - start,
            })

            start = i
            current = states[i]

    rows.append({
        "state_code": current,
        "state": STATE_LABELS[current],
        "start": start + 1,
        "end": len(states),
        "duration": len(states) - start,
    })

    return pd.DataFrame(rows)


def transition_matrix(states):
    """
    Macierz przejść między stanami D*, E, H*.
    """

    order = [STATE_D, STATE_E, STATE_H]

    matrix = pd.DataFrame(
        0,
        index=[STATE_LABELS[o] for o in order],
        columns=[STATE_LABELS[o] for o in order],
        dtype=int,
    )

    states = np.asarray(states, dtype=int)

    for a, b in zip(states[:-1], states[1:]):
        matrix.loc[STATE_LABELS[a], STATE_LABELS[b]] += 1

    return matrix


def summarize_trajectory(df, params):
    """
    Liczy podstawowe metryki jednej trajektorii.
    """

    states = df["state_code"].to_numpy()
    z = df["z"].to_numpy()

    segments = extract_segments(states)

    D_segments = segments[segments["state_code"] == STATE_D]
    E_segments = segments[segments["state_code"] == STATE_E]
    H_segments = segments[segments["state_code"] == STATE_H]

    T = len(df)

    summary = {
        "T": T,

        "days_D": int(np.sum(states == STATE_D)),
        "days_E": int(np.sum(states == STATE_E)),
        "days_H": int(np.sum(states == STATE_H)),

        "prop_D": float(np.mean(states == STATE_D)),
        "prop_E": float(np.mean(states == STATE_E)),
        "prop_H": float(np.mean(states == STATE_H)),

        "n_D_segments": int(len(D_segments)),
        "n_E_segments": int(len(E_segments)),
        "n_H_segments": int(len(H_segments)),

        "mean_D_duration": float(D_segments["duration"].mean()) if len(D_segments) > 0 else 0.0,
        "mean_H_duration": float(H_segments["duration"].mean()) if len(H_segments) > 0 else 0.0,

        "max_D_duration": int(D_segments["duration"].max()) if len(D_segments) > 0 else 0,
        "max_H_duration": int(H_segments["duration"].max()) if len(H_segments) > 0 else 0,

        "n_transitions": int(np.sum(states[1:] != states[:-1])),

        # Całkowite obciążenie afektywne
        "auc_negative": float(np.sum(np.maximum(0, -z))),
        "auc_positive": float(np.sum(np.maximum(0, z))),

        # Obciążenie względem progów wyjścia
        "depressive_threshold_load": float(np.sum(np.maximum(0, params.theta_D_out - z))),
        "hypomanic_threshold_load": float(np.sum(np.maximum(0, z - params.theta_H_out))),

        "first_D_day": int(D_segments["start"].iloc[0]) if len(D_segments) > 0 else -1,
        "first_H_day": int(H_segments["start"].iloc[0]) if len(H_segments) > 0 else -1,
    }

    return summary


# ============================================================
# 7. Visualizations
# ============================================================

def plot_trajectory(df, params, title="Reprezentatywna trajektoria afektywna"):
    """
    Wykres z_t, y_t i progów histerezy.
    """

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(df["day"], df["z"], label=r"$z_t$")
    ax.plot(df["day"], df["y_cont"], alpha=0.45, label=r"$y_t$")

    ax.axhline(params.theta_D_in, linestyle="--", label=r"$\theta_D^{in}$")
    ax.axhline(params.theta_D_out, linestyle=":", label=r"$\theta_D^{out}$")
    ax.axhline(params.theta_H_in, linestyle="--", label=r"$\theta_H^{in}$")
    ax.axhline(params.theta_H_out, linestyle=":", label=r"$\theta_H^{out}$")
    ax.axhline(0, linewidth=0.8)

    ax.set_xlabel("Day")
    ax.set_ylabel("Model value")
    ax.set_title(title)
    ax.legend(loc="upper right")

    fig.tight_layout()

    return fig, ax


def plot_state_track(df, title="Dyskretny stan modelowy"):
    """
    Wykres stanu s_t.
    """

    fig, ax = plt.subplots(figsize=(12, 2.5))

    ax.step(df["day"], df["state_code"], where="post", label=r"$s_t$")

    ax.set_yticks([STATE_D, STATE_E, STATE_H])
    ax.set_yticklabels([r"$D^*$", "E", r"$H^*$"])

    ax.set_xlabel("Day")
    ax.set_ylabel("State")
    ax.set_title(title)
    ax.legend(loc="upper right")

    fig.tight_layout()

    return fig, ax


def plot_hysteresis_comparison(
    df_hysteresis,
    df_no_hysteresis,
    title="Comparison of classifications with and without hysteresis",
):
    """
    Porównuje stany s_t dla modelu z histerezą i bez histerezy.
    """

    fig, ax = plt.subplots(figsize=(12, 3))

    ax.step(
        df_hysteresis["day"],
        df_hysteresis["state_code"],
        where="post",
        label="with hysteresis",
    )

    ax.step(
        df_no_hysteresis["day"],
        df_no_hysteresis["state_code"] + 0.06,
        where="post",
        alpha=0.7,
        label="without hysteresis",
    )

    ax.set_yticks([STATE_D, STATE_E, STATE_H])
    ax.set_yticklabels([r"$D^*$", "E", r"$H^*$"])

    ax.set_xlabel("Day")
    ax.set_ylabel("State")
    ax.set_title(title)
    ax.legend(loc="upper right")

    fig.tight_layout()

    return fig, ax


def plot_sensitivity_heatmap(matrix, xlabel, ylabel, title):
    """
    Heatmapa analizy czułości.
    """

    fig, ax = plt.subplots(figsize=(7, 5))

    im = ax.imshow(matrix.values, aspect="auto", origin="lower")

    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels([f"{x:.2f}" for x in matrix.columns], rotation=45, ha="right")

    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels([f"{y:.2f}" for y in matrix.index])

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    fig.colorbar(im, ax=ax, label="Score")

    fig.tight_layout()

    return fig, ax


# ============================================================
# 8. Monte Carlo
# ============================================================

def run_monte_carlo(n, params, seed=42, n_pulses=4):
    """
    Uruchamia wiele symulacji i zbiera metryki.
    """

    master_rng = np.random.default_rng(seed)

    records = []

    for sim_id in range(n):
        cov_seed = int(master_rng.integers(0, 2**32 - 1))
        sim_seed = int(master_rng.integers(0, 2**32 - 1))

        cov_rng = np.random.default_rng(cov_seed)

        covariates = generate_covariates(
            params.T,
            cov_rng,
            n_pulses=n_pulses,
        )

        df = simulate_trajectory(
            params,
            covariates=covariates,
            seed=sim_seed,
        )

        summary = summarize_trajectory(df, params)
        summary["sim_id"] = sim_id

        records.append(summary)

    return pd.DataFrame(records)


# ============================================================
# 9. Sensitivity analysis
# ============================================================

def sensitivity_grid(
    base_params,
    param_x,
    values_x,
    param_y,
    values_y,
    outcome="prop_D",
    n_per_cell=100,
    seed=42,
):
    """
    Analiza czułości dla dwóch parametrów.

    outcome może być np.:
    - "prop_D"
    - "prop_H"
    - "n_transitions"
    - "auc_negative"
    - "auc_positive"
    - "p_any_D"
    - "p_any_H"
    """

    master_rng = np.random.default_rng(seed)

    values_x = list(values_x)
    values_y = list(values_y)

    grid = np.zeros((len(values_y), len(values_x)))

    for iy, value_y in enumerate(values_y):
        for ix, value_x in enumerate(values_x):

            params = replace(
                base_params,
                **{
                    param_x: float(value_x),
                    param_y: float(value_y),
                },
            )

            cell_seed = int(master_rng.integers(0, 2**32 - 1))

            mc = run_monte_carlo(
                n=n_per_cell,
                params=params,
                seed=cell_seed,
            )

            if outcome == "p_any_D":
                value = float((mc["n_D_segments"] > 0).mean())

            elif outcome == "p_any_H":
                value = float((mc["n_H_segments"] > 0).mean())

            else:
                value = float(mc[outcome].mean())

            grid[iy, ix] = value

    return pd.DataFrame(
        grid,
        index=values_y,
        columns=values_x,
    )




# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# ============================================================
# 9b. Optional reproduction of entry-threshold calibration
# ============================================================

def prepare_calibration_bank(params, n=3000, seed=20261220):
    """
    Raz generuje bank trajektorii i obliczone średnie kroczące.
    Każda kolumna odpowiada jednej rocznej realizacji.
    Progi wejścia i wyjścia nie wpływają na z_t, dlatego można używać
    dokładnie tych samych realizacji przy wszystkich progach.
    Ziarna są generowane w ten sam sposób jak w run_monte_carlo().
    """
    if n < 1:
        raise ValueError("n musi być dodatnie.")

    rng = np.random.default_rng(seed)
    mean_D = np.empty((params.T, n))
    mean_H = np.empty((params.T, n))

    for i in range(n):
        cov_seed = int(rng.integers(0, 2**32 - 1))
        sim_seed = int(rng.integers(0, 2**32 - 1))
        covariates = generate_covariates(
            params.T, np.random.default_rng(cov_seed)
        )
        df = simulate_trajectory(params, covariates, seed=sim_seed)
        mean_D[:, i] = df["zbar_D"].to_numpy()
        mean_H[:, i] = df["zbar_H"].to_numpy()

    return mean_D, mean_H


# ================================================================================================================
# 9b. Calibration and sensitivity to mu — BD-II reference data
# ================================================================================================================
# Reference: Tondo L, Vázquez GH, Baldessarini RJ. Depression and Mania in Bipolar Disorder.
# Curr Neuropharmacol. 2017;15(3):353–358. DOI: 10.2174/1570159X14666160606210811.
# Table 2, BD-II subgroup (n=464): 26.7% depression, 9.55% hypomania, D/H=2.80.
# These are episode occupancy values in clinically treated patients, not untreated natural-history data.
# D*, E, H* are mathematical states. Matching occupancy does not validate clinical episode duration.

TARGET_D, TARGET_H = 97.5, 34.9
TARGET_E = 365 - TARGET_D - TARGET_H
N_CAL, SEED_CAL = 3000, 20261220
N_VAL, SEED_VAL = 5000, 20261221
WIDTH_D, WIDTH_H = 0.35, 0.65


def batch_hysteresis_states(mean_D, mean_H, params):
    """Wektorowa wersja classify_hysteresis; wiersze=dni, kolumny=realizacje."""
    if mean_D.shape != mean_H.shape or mean_D.ndim != 2:
        raise ValueError("Macierze średnich muszą mieć ten sam kształt (T, n).")
    states = np.full(mean_D.shape[1], STATE_E, dtype=np.int8)
    history = np.empty(mean_D.shape, dtype=np.int8)
    for t, (d, h) in enumerate(zip(mean_D, mean_H)):
        keep_D = (states == STATE_D) & (d < params.theta_D_out)
        keep_H = (states == STATE_H) & (h > params.theta_H_out)
        enter_D = d < params.theta_D_in
        enter_H = h > params.theta_H_in
        excess_D = np.abs(d - params.theta_D_in) / (abs(params.theta_D_in) + 1e-8)
        excess_H = np.abs(h - params.theta_H_in) / (abs(params.theta_H_in) + 1e-8)
        choose_D = enter_D & (~enter_H | (excess_D >= excess_H))
        states = np.where(keep_D, STATE_D, np.where(keep_H, STATE_H,
                          np.where(choose_D, STATE_D, np.where(enter_H, STATE_H, STATE_E))))
        history[t] = states
    return history


def batch_hysteresis_days(mean_D, mean_H, params):
    history = batch_hysteresis_states(mean_D, mean_H, params)
    return (history == STATE_D).sum(axis=0), (history == STATE_H).sum(axis=0)


def fit_thresholds(params, mean_D, mean_H, preserve_width=True,
                   target_D=TARGET_D, target_H=TARGET_H):
    """Dopasowanie dwóch niezależnych parametrów z zachowaniem kolejności progów.

    preserve_width=True: przesunięcie par progów, stałe szerokości 0.35 i 0.65.
    preserve_width=False: tylko progi wejścia, progi wyjścia -0.35 i +0.35.
    Cel: minimalizacja (średnia D*-cel D*)² + (średnia H*-cel H*)².
    Optymalizator bez pochodnych: liczba dni ma charakter dyskretny.
    """
    from scipy.optimize import minimize
    if params.T != 365 or params.mu != 0:
        raise ValueError("Kalibrację przeprowadzamy dla T=365 i mu=0.")
    if min(target_D, target_H) < 0 or target_D + target_H > params.T:
        raise ValueError("Niepoprawne cele.")

    def candidate(x):
        d, h = map(float, x)
        return replace(params, theta_D_in=d, theta_H_in=h,
                       theta_D_out=round(d + WIDTH_D, 12) if preserve_width else -0.35,
                       theta_H_out=round(h - WIDTH_H, 12) if preserve_width else 0.35)

    def objective(x):
        d, h = batch_hysteresis_days(mean_D, mean_H, candidate(x))
        return float((d.mean() - target_D)**2 + (h.mean() - target_H)**2)

    fit = minimize(objective, x0=[-0.56, 1.05] if preserve_width else [-0.38, 1.08],
                   method="Powell", bounds=[(-1.3, -0.351),
                   (0.651 if preserve_width else 0.351, 1.70)],
                   options={"xtol": 0.0001, "ftol": 0.000001, "maxiter": 25})
    if not fit.success:
        raise RuntimeError(f"Niepowodzenie kalibracji: {fit.message}")
    # Zaokrąglenie do tysięcznych; nie sugerujemy klinicznej precyzji progów.
    rounded_x = np.round(fit.x, 3)
    fitted = candidate(rounded_x)
    assert fitted.theta_D_in < fitted.theta_D_out < 0 < fitted.theta_H_out < fitted.theta_H_in
    return fitted


def calibrate_entry_thresholds(params, target_D=TARGET_D, target_H=TARGET_H,
                               n=N_CAL, seed=SEED_CAL, preserve_width=True):
    """Samodzielne powtórzenie kalibracji (API podobne do wcześniejszego skryptu)."""
    params = replace(params, mu=0.0, T=365)
    mean_D, mean_H = prepare_calibration_bank(params, n=n, seed=seed)
    fitted = fit_thresholds(params, mean_D, mean_H, preserve_width, target_D, target_H)
    result = summarize_bank(batch_hysteresis_states(mean_D, mean_H, fitted))
    return fitted, pd.DataFrame([{**threshold_fields(fitted), **result}])


def threshold_fields(p):
    return {"theta_D_in": p.theta_D_in, "theta_D_out": p.theta_D_out,
            "theta_H_in": p.theta_H_in, "theta_H_out": p.theta_H_out,
            "width_D": round(p.theta_D_out - p.theta_D_in, 12),
            "width_H": round(p.theta_H_in - p.theta_H_out, 12)}


def summarize_bank(history):
    """Zajętość roczna, SD, 95% CI średniej Monte Carlo oraz liczba segmentów."""
    T, n = history.shape
    result = {"n": n}
    counts = []
    for state, label in [(STATE_D, "D"), (STATE_E, "E"), (STATE_H, "H")]:
        days = (history == state).sum(axis=0)
        counts.append(days)
        sd = days.std(ddof=1)
        se = sd / np.sqrt(n)
        segments = (history[0] == state).astype(int) + ((history[1:] == state) &
                   (history[:-1] != state)).sum(axis=0)
        result.update({f"days_{label}": days.mean(), f"percent_{label}": 100 * days.mean() / T,
                       f"sd_{label}": sd, f"se_{label}": se,
                       f"ci95_low_{label}": days.mean() - 1.96 * se,
                       f"ci95_high_{label}": days.mean() + 1.96 * se,
                       f"q025_{label}": np.quantile(days, 0.025),
                       f"q975_{label}": np.quantile(days, 0.975),
                       f"p_any_{label}": (days > 0).mean(),
                       f"segments_{label}": segments.mean(),
                       f"pooled_segment_duration_{label}": days.sum() / segments.sum() if segments.sum() else np.nan})
    assert np.all(np.sum(counts, axis=0) == T)
    result["ratio_D_H"] = result["days_D"] / result["days_H"] if result["days_H"] else np.nan
    result["mean_transitions"] = (history[1:] != history[:-1]).sum(axis=0).mean()
    result["direct_D_H_per_year"] = (np.abs(history[1:] - history[:-1]) == 2).sum(axis=0).mean()
    return result


def analyze_mu(params, mean_D, mean_H, mu_values):
    """Wspólne losowania dla wszystkich mu. Progi pozostają bez zmian."""
    if params.mu != 0:
        raise ValueError("Bank musi być wygenerowany dla mu=0.")
    results = []
    for mu in mu_values:
        # z_t(mu) = z_t(0) + mu; średnie kroczące przesuwają się o to samo mu.
        history = batch_hysteresis_states(mean_D + mu, mean_H + mu, params)
        results.append({"mu": float(mu), **summarize_bank(history)})
    return pd.DataFrame(results)


def verify_batch_operator(p):
    """Kontrola zgodności ścieżek z oryginalnym operatorem skalarnym."""
    for seed in range(10):
        base = simulate_trajectory(replace(p, mu=0.0), seed=seed)
        for mu in [-0.5, 0.0, 0.5]:
            scalar = simulate_trajectory(replace(p, mu=mu), seed=seed)
            batch = batch_hysteresis_states(base["zbar_D"].to_numpy()[:, None] + mu,
                                            base["zbar_H"].to_numpy()[:, None] + mu, p)
            np.testing.assert_array_equal(batch[:, 0], scalar["state_code"].to_numpy())
            np.testing.assert_allclose(scalar["z"], base["z"] + mu, atol=1e-12, rtol=0)


def plot_calibration_and_mu(comparison, sensitivity):
    """Porównanie kalibracji oraz krzywe odporności względem mu."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.3), gridspec_kw={"width_ratios": [1, 1.35]})
    colors = {"D": "#3565A3", "E": "#35836C", "H": "#D06A2D"}
    desired = np.array([TARGET_D, TARGET_E, TARGET_H])
    previous = comparison.loc[comparison["variant"] == "previous"].iloc[0]
    rec = comparison.loc[comparison["variant"] == "preserved_widths"].iloc[0]
    keys = ["days_D", "days_E", "days_H"]
    x = np.arange(3)
    for offset, vals, label, color in [(-0.25, previous[keys].astype(float), "Previous model", "#B0B9C1"),
                                       (0, desired, "Reference target", "#172A43"),
                                       (0.25, rec[keys].astype(float), "Calibrated model", "#35947D")]:
        bars = ax1.bar(x + offset, vals, width=0.23, color=color, label=label)
        ax1.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax1.set_xticks(x, ["D*", "E", "H*"])
    ax1.set_ylim(0, 310)
    ax1.set_ylabel("Mean days per year")
    ax1.set_title("A. Calibration at μ = 0", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right", fontsize=9)
    ax2.axvline(0, lw=1.2, ls="--", color="#747E88")
    for k, label, target in [("D", "D*", TARGET_D), ("E", "E", TARGET_E), ("H", "H*", TARGET_H)]:
        xx = sensitivity["mu"].to_numpy()
        ax2.plot(xx, sensitivity[f"days_{k}"], color=colors[k], marker="o", markersize=3.0, lw=2.0, label=label)
        ax2.fill_between(xx, sensitivity[f"ci95_low_{k}"], sensitivity[f"ci95_high_{k}"], color=colors[k], alpha=.15)
        ax2.scatter([0], [target], marker="D", s=48, facecolors="white", edgecolors=colors[k], zorder=5)
    ax2.set(xlabel="Individual baseline μ (model units)", ylabel="Mean days per year", ylim=(0,365))
    ax2.set_title("B. Sensitivity to individual baseline", loc="left", fontweight="bold")
    ax2.legend(frameon=False, ncol=3, loc="upper right")
    for ax in [ax1, ax2]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.text(.5, .012, f"Independent verification: {int(rec['n']):,} simulated years | Shading: 95% MC CI of the mean | Diamonds: targets", ha="center", fontsize=10)
    fig.tight_layout(rect=(0,0.04,1,1))
    return fig


def run_bdii_calibration(calibration_bank=None, validation_bank=None):
    """Pełny eksperyment: dopasowanie, niezależna weryfikacja, analiza mu."""
    base = replace(ModelParams(), mu=0.0, T=365)
    previous = replace(base, theta_D_in=-0.70, theta_D_out=-0.35,
                       theta_H_in=1.00, theta_H_out=0.35)
    print(f"Kalibracja: {N_CAL} trajektorii, seed={SEED_CAL}", flush=True)
    a, b = prepare_calibration_bank(base, N_CAL, SEED_CAL) if calibration_bank is None else calibration_bank
    minimal = fit_thresholds(base, a, b, preserve_width=False)
    recommended = fit_thresholds(base, a, b, preserve_width=True)
    verify_batch_operator(recommended)
    print(f"Weryfikacja: {N_VAL} nowych trajektorii, seed={SEED_VAL}", flush=True)
    va, vb = prepare_calibration_bank(base, N_VAL, SEED_VAL) if validation_bank is None else validation_bank
    comparison_rows = []
    for name, p in [("previous", previous), ("entry_only", minimal), ("preserved_widths", recommended)]:
        train = summarize_bank(batch_hysteresis_states(a, b, p))
        val = summarize_bank(batch_hysteresis_states(va, vb, p))
        comparison_rows.append({"variant": name, **threshold_fields(p),
                                "train_days_D": train["days_D"], "train_days_E": train["days_E"],
                                "train_days_H": train["days_H"], **val})
    comparison = pd.DataFrame(comparison_rows)
    sensitivity = analyze_mu(recommended, va, vb, np.round(np.linspace(-0.5, 0.5, 21), 3))
    assert np.allclose(sensitivity[["days_D", "days_E", "days_H"]].sum(axis=1), 365)


    fig = plot_calibration_and_mu(comparison, sensitivity)
    fig.savefig(PLOTS_DIR / "kalibracja_i_mu_BDII.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("\nPorównanie (niezależna weryfikacja):")
    print(comparison[["variant", "theta_D_in", "theta_D_out", "theta_H_in", "theta_H_out", "days_D", "days_E", "days_H", "ratio_D_H"]].round(3).to_string(index=False))
    print("\nWpływ mu przy niezmienionych progach:")
    print(sensitivity[["mu", "days_D", "days_E", "days_H", "ratio_D_H"]].round(2).to_string(index=False))
    return recommended, comparison, sensitivity


def run_original_experiments(params):
    """Pięć eksperymentów z code_all.py, przy zadanych nowych parametrach."""
    # 10. Representative simulation
    # ============================================================

    print("[1/5] Reprezentatywna trajektoria roczna", flush=True)

    df = simulate_trajectory(
        params=params,
        seed=42,
    )

    summary = summarize_trajectory(df, params)
    segments = extract_segments(df["state_code"])
    transitions = transition_matrix(df["state_code"])

    print("Podsumowanie trajektorii:")
    display(pd.DataFrame([summary]))

    print("Segmenty stanów:")
    display(segments)

    print("Macierz przejść:")
    display(transitions)

    fig, ax = plot_trajectory(
        df,
        params,
        title="A representative trajectory of a hidden affective state"
    )

    fig.savefig(PLOTS_DIR / "figure_trajectory_z_y_thresholds.png", dpi=300, bbox_inches="tight")
    print("    Zapisano: figure_trajectory_z_y_thresholds.png", flush=True)
    plt.close(fig)

    fig, ax = plot_state_track(
        df,
        title="Discrete state model"
    )

    fig.savefig(PLOTS_DIR / "figure_state_track.png", dpi=300, bbox_inches="tight")
    print("    Zapisano: figure_state_track.png", flush=True)
    plt.close(fig)

    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

    #%%
    # ============================================================
    # 11. Comparison of models with and without hysteresis
    # ============================================================

    print("[2/5] Porównanie z histerezą i bez histerezy", flush=True)
    params_hysteresis = params

    params_no_hysteresis = replace(
        params_hysteresis,
        theta_D_out=params_hysteresis.theta_D_in,
        theta_H_out=params_hysteresis.theta_H_in,
    )

    # Te same czynniki zewnętrzne i ten sam szum, żeby różnica wynikała z histerezy
    rng_cov = np.random.default_rng(123)
    covariates = generate_covariates(params_hysteresis.T, rng_cov)

    df_hysteresis = simulate_trajectory(
        params_hysteresis,
        covariates=covariates,
        seed=999,
    )

    df_no_hysteresis = simulate_trajectory(
        params_no_hysteresis,
        covariates=covariates,
        seed=999,
    )

    summary_hysteresis = summarize_trajectory(df_hysteresis, params_hysteresis)
    summary_no_hysteresis = summarize_trajectory(df_no_hysteresis, params_no_hysteresis)

    comparison = pd.DataFrame([
        {"model": "z histerezą", **summary_hysteresis},
        {"model": "bez histerezy", **summary_no_hysteresis},
    ])

    display(comparison[[
        "model",
        "days_D",
        "days_E",
        "days_H",
        "n_D_segments",
        "n_H_segments",
        "n_transitions",
        "mean_D_duration",
        "mean_H_duration",
    ]])


    fig, ax = plot_hysteresis_comparison(
        df_hysteresis,
        df_no_hysteresis,
    )

    fig.savefig(PLOTS_DIR / "figure_hysteresis_vs_no_hysteresis.png", dpi=300, bbox_inches="tight")
    print("    Zapisano: figure_hysteresis_vs_no_hysteresis.png", flush=True)
    plt.close(fig)

    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

    #%%
    # ============================================================
    # 12. Controlled Distress: Stress and Sleep Deprivation
    # ============================================================

    print("[3/5] Kontrolowane zakłócenia: stres i utrata snu", flush=True)
    perturbations = [
        {
            "var": "stress",
            "start": 90,
            "end": 130,
            "magnitude": 1.5,
        },
        {
            "var": "sleep_loss",
            "start": 220,
            "end": 235,
            "magnitude": 1.8,
        },
    ]

    controlled_covariates = make_controlled_covariates(
        T=params.T,
        perturbations=perturbations,
    )

    df_controlled = simulate_trajectory(
        params=params,
        covariates=controlled_covariates,
        seed=77,
    )

    summary_controlled = summarize_trajectory(df_controlled, params)

    display(pd.DataFrame([summary_controlled]))


    fig, ax = plot_trajectory(
        df_controlled,
        params,
        title="Trajectory under controlled disturbances $X_t$"
    )

    fig.savefig(PLOTS_DIR / "figure_controlled_perturbation_trajectory.png", dpi=300, bbox_inches="tight")
    print("    Zapisano: figure_controlled_perturbation_trajectory.png", flush=True)
    plt.close(fig)

    fig, ax = plot_state_track(
        df_controlled,
        title="Model states under controlled disturbances $X_t$"
    )

    fig.savefig(PLOTS_DIR / "figure_controlled_perturbation_states.png", dpi=300, bbox_inches="tight")
    print("    Zapisano: figure_controlled_perturbation_states.png", flush=True)
    plt.close(fig)



    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

    #%%
    # ============================================================
    # 13. Monte Carlo: many synthetic trajectories
    # ============================================================

    print("[4/5] Monte Carlo: 1000 trajektorii rocznych", flush=True)
    mc_results = run_monte_carlo(
        n=1000,
        params=params,
        seed=2026,
    )

    display(mc_results.head())

    display(mc_results[[
        "days_D",
        "days_E",
        "days_H",
        "prop_D",
        "prop_E",
        "prop_H",
        "n_D_segments",
        "n_H_segments",
        "n_transitions",
        "mean_D_duration",
        "mean_H_duration",
        "auc_negative",
        "auc_positive",
    ]].describe().T)


    assert (mc_results[["days_D","days_E","days_H"]].sum(axis=1) == params.T).all()
    # Dodatkowy wykres eksperymentu Monte Carlo (oryginalny skrypt zapisywał tylko CSV).
    fig, ax = plt.subplots(figsize=(8, 5))
    cols = ["days_D", "days_E", "days_H"]
    means = mc_results[cols].mean().to_numpy()
    errors = mc_results[cols].std(ddof=1).to_numpy() / np.sqrt(len(mc_results))
    bars = ax.bar(["D*", "E", "H*"], means, yerr=errors, capsize=4,
                  color=["#3565A3", "#35836C", "#D06A2D"])
    ax.bar_label(bars, fmt="%.1f", padding=4)
    ax.set_ylabel("Mean days per year")
    ax.set_title(f"Annual state occupancy (Monte Carlo, N={len(mc_results)})")
    ax.set_ylim(0, max(means + errors) * 1.18)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "figure_monte_carlo_days.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("    Zapisano: figure_monte_carlo_days.png", flush=True)


    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++



    #%%
    # ============================================================
    # 14. Sensitivity analysis: sigma_z × A_B
    # ============================================================

    print("[5/5] Analiza czułości: 4 mapy, po 8 × 8 × 100 symulacji", flush=True)
    sigma_values = np.linspace(0.03, 0.35, 8)
    A_B_values = np.linspace(0.20, 1.00, 8)

    print("    5a/4 – fraction D*", flush=True)
    sensitivity_D = sensitivity_grid(
        base_params=params,
        param_x="sigma_z",
        values_x=sigma_values,
        param_y="A_B",
        values_y=A_B_values,
        outcome="prop_D",
        n_per_cell=100,
        seed=111,
    )

    display(sensitivity_D)


    fig, ax = plot_sensitivity_heatmap(
        sensitivity_D,
        xlabel=r"$\sigma_z$ — process noise",
        ylabel=r"$A_B$ — amplitude of the slow component",
        title=r"Average time spent on $D^*$"
    )

    fig.savefig(PLOTS_DIR / "figure_sensitivity_prop_D_sigma_A_B.png", dpi=300, bbox_inches="tight")
    print("    Zapisano: figure_sensitivity_prop_D_sigma_A_B.png", flush=True)
    plt.close(fig)


    print("    5b/4 – fraction H*", flush=True)
    sensitivity_H = sensitivity_grid(
        base_params=params,
        param_x="sigma_z",
        values_x=sigma_values,
        param_y="A_B",
        values_y=A_B_values,
        outcome="prop_H",
        n_per_cell=100,
        seed=222,
    )

    display(sensitivity_H)


    fig, ax = plot_sensitivity_heatmap(
        sensitivity_H,
        xlabel=r"$\sigma_z$ — process noise",
        ylabel=r"$A_B$ — amplitude of the slow component",
        title=r"Average time spent on $H^*$"
    )

    fig.savefig(PLOTS_DIR / "figure_sensitivity_prop_H_sigma_A_B.png", dpi=300, bbox_inches="tight")
    print("    Zapisano: figure_sensitivity_prop_H_sigma_A_B.png", flush=True)
    plt.close(fig)




    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

    #%%
    # ============================================================
    # 15. The probability of at least one D* or H* occurring
    # ============================================================

    print("    5c/4 – probability D*", flush=True)
    p_any_D = sensitivity_grid(
        base_params=params,
        param_x="sigma_z",
        values_x=sigma_values,
        param_y="A_B",
        values_y=A_B_values,
        outcome="p_any_D",
        n_per_cell=100,
        seed=333,
    )



    fig, ax = plot_sensitivity_heatmap(
        p_any_D,
        xlabel=r"$\sigma_z$ — process noise",
        ylabel=r"$A_B$ — amplitude of the slow component",
        title=r"The probability of at least one $D^*$"
    )

    fig.savefig(PLOTS_DIR / "figure_sensitivity_p_any_D.png", dpi=300, bbox_inches="tight")
    print("    Zapisano: figure_sensitivity_p_any_D.png", flush=True)
    plt.close(fig)


    print("    5d/4 – probability H*", flush=True)
    p_any_H = sensitivity_grid(
        base_params=params,
        param_x="sigma_z",
        values_x=sigma_values,
        param_y="A_B",
        values_y=A_B_values,
        outcome="p_any_H",
        n_per_cell=100,
        seed=444,
    )



    fig, ax = plot_sensitivity_heatmap(
        p_any_H,
        xlabel=r"$\sigma_z$ — process noise",
        ylabel=r"$A_B$ — amplitude of the slow component",
        title=r"The probability of at least one $H^*$"
    )

    fig.savefig(PLOTS_DIR / "figure_sensitivity_p_any_H.png", dpi=300, bbox_inches="tight")
    print("    Zapisano: figure_sensitivity_p_any_H.png", flush=True)
    plt.close(fig)


# ================================================================================================================
# 16. Main: wszystkie eksperymenty z pierwotnego code_all.py są uruchamiane domyślnie.
# ================================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Pełny model BD-II: 5 eksperymentów i kalibracja")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--experiments-only", action="store_true",
                       help="Tylko 5 eksperymentów artykułowych; bez ponownego dopasowania progów.")
    group.add_argument("--calibration-only", action="store_true", help="Tylko kalibracja i analiza mu.")
    args = parser.parse_args()
    if not args.calibration_only:
        # Użycie stałych skalibrowanych progów; użytkownik może edytować ModelParams.
        run_original_experiments(ModelParams())
    if not args.experiments_only:
        # Osobny eksperyment dla mu=0, bez nadpisywania ModelParams ani wyników sekcji 10–15.
        print("[DODATEK] Ponowna kalibracja i analiza zmienności mu", flush=True)
        run_bdii_calibration()
    print(f"Gotowe. Wykresy: {PLOTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
