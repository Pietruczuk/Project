#%%
# ==============================================================================================================
# A HYBRID MODEL OF AFFECTIVE TRANSITIONS IN TYPE II BIPOLAR DISORDER
# Hybrid multiscale hysteretic model for bipolar II disorder
#
# WERSJA SKALIBROWANA: asymetria progów wejścia D*/H*
# Cel projektowy (mu = 0, T = 365): średnio 57 dni D* i 42 dni H*.
# Zmieniono tylko theta_D_in oraz theta_H_in; trajektoria z_t i
# obserwacja y_t pozostają identyczne przy tych samych losowaniach.
# D*, H* są stanami matematycznymi, a nie diagnozami klinicznymi.
# ==============================================================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass, replace
from typing import Tuple
from pathlib import Path

from IPython.display import display

# Osobne katalogi, aby nie nadpisać wyników poprzedniej wersji.
BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots_calibrated"
RESULTS_DIR = BASE_DIR / "results_calibrated"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================================================================
# 1. Constants and model parameters
# ================================================================================================================

STATE_D = -1   # D* — modelowy stan depresyjny
STATE_E = 0    # E  — eutymia
STATE_H = 1    # H* — modelowy stan hipomaniakalny

STATE_LABELS = {
    STATE_D: "D*",
    STATE_E: "E",
    STATE_H: "H*",
}


@dataclass(frozen=True)
class ModelParams:
    """
    Parametry hybrydowego modelu dynamiki afektywnej.

    z_t — ukryty stan afektywny (latent affective state)
    y_t — obserwowany pomiar nastroju (observed mood measurement)
    s_t — dyskretny stan modelowy (discrete model state)
    """

    # czas symulacji
    T: int = 365

    # indywidualny punkt równowagi afektywnej
    mu: float = 0.0

    # wolna komponenta podatności afektywnej B_t
    A_B: float = 0.60
    T_B: float = 180.0
    phi_B: float = 0.0

    # szybka komponenta labilności R_t
    T_R: float = 14.0
    phi_R: float = 0.0

    # amplituda labilności A_t
    a0: float = -1.20
    a1: float = 0.30
    T_A: float = 60.0
    phi_A: float = 0.0

    # wpływ czynników zewnętrznych X_t na z_t
    # kolejność: stress, sleep_loss, rhythm_irregularity
    beta: Tuple[float, ...] = (-0.35, 0.30, 0.00)

    # wpływ czynników zewnętrznych X_t na amplitudę labilności A_t
    # kolejność: stress, sleep_loss, rhythm_irregularity
    a2: Tuple[float, ...] = (0.15, 0.20, 0.25)

    # szum procesu ukrytego
    sigma_z: float = 0.12

    # Progi histerezy: jedyne zmienione parametry modelu.
    # D*: wejście łatwiejsze (-0.85 -> -0.70).
    # H*: wejście trudniejsze (+0.85 -> +1.00).
    # Progi wyjścia zachowano: -0.35 i +0.35.
    # Asymetria dotyczy klasyfikacji stanów przy niezmienionym z_t.
    theta_D_in: float = -0.70
    theta_D_out: float = -0.35
    theta_H_in: float = 1.00
    theta_H_out: float = 0.35

    # okna decyzyjne
    L_D: int = 14
    L_H: int = 4

    # warstwa obserwacyjna
    alpha: float = 0.0
    lambda_y: float = 1.0
    sigma_y: float = 0.25


# ============================================================
# 2. Support functions
# ============================================================

def softplus(x):
    """
    Gładka dodatnia funkcja aktywacji:
    softplus(x) = log(1 + exp(x))
    """
    return np.logaddexp(0, x)


def trailing_mean_exact(x, window):
    """
    Średnia krocząca z pełnego okna.
    Dla pierwszych punktów, gdzie nie ma pełnego okna, zwraca NaN.
    """
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)

    if window < 1:
        raise ValueError("Parametr window musi być >= 1.")

    cumsum = np.cumsum(np.insert(x, 0, 0.0))
    values = (cumsum[window:] - cumsum[:-window]) / window
    out[window - 1:] = values

    return out


def standardize(x, eps=1e-8):
    """
    Standaryzacja zmiennej do średniej 0 i odchylenia standardowego 1.
    """
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + eps)


# ============================================================
# 3. Generating external factors X_t
# ============================================================

def ar1_process(T, rng, phi=0.85, sigma=0.35):
    """
    Prosty proces autoregresyjny AR(1).
    Służy do generowania realistycznie skorelowanych w czasie zmiennych.
    """
    x = np.zeros(T)
    noise = rng.normal(0, sigma, T)

    for t in range(1, T):
        x[t] = phi * x[t - 1] + noise[t]

    return x


def add_random_pulses(
    x,
    rng,
    n_pulses=4,
    min_len=3,
    max_len=14,
    ampl_range=(0.8, 1.8),
):
    """
    Dodaje losowe okresy wzrostu danej zmiennej, np. stresu lub deprywacji snu.
    To nie są zaplanowane epizody choroby, lecz niezależne zakłócenia X_t.
    """
    x = x.copy()
    T = len(x)

    for _ in range(n_pulses):
        length = int(rng.integers(min_len, max_len + 1))
        start = int(rng.integers(0, max(1, T - length)))
        amplitude = float(rng.uniform(*ampl_range))

        x[start:start + length] += amplitude

    return x


def generate_covariates(T, rng, n_pulses=4):
    """
    Generuje niezależne czynniki zewnętrzne X_t.

    stress              — stres
    sleep_loss          — utrata snu / deprywacja snu
    rhythm_irregularity — nieregularność rytmu dobowego

    Ważne:
    X_t nie jest generowane na podstawie stanów D* lub H*.
    Dzięki temu unikamy tautologii, że model „wie”, kiedy ma wystąpić epizod.
    """

    stress = ar1_process(T, rng, phi=0.85, sigma=0.30)
    stress = add_random_pulses(
        stress,
        rng,
        n_pulses=n_pulses,
        min_len=5,
        max_len=21,
        ampl_range=(0.8, 1.6),
    )

    sleep_loss = ar1_process(T, rng, phi=0.75, sigma=0.25)
    sleep_loss = add_random_pulses(
        sleep_loss,
        rng,
        n_pulses=max(1, n_pulses // 2),
        min_len=2,
        max_len=10,
        ampl_range=(0.7, 1.5),
    )

    rhythm_irregularity = ar1_process(T, rng, phi=0.80, sigma=0.25)
    rhythm_irregularity = add_random_pulses(
        rhythm_irregularity,
        rng,
        n_pulses=max(1, n_pulses // 2),
        min_len=3,
        max_len=14,
        ampl_range=(0.5, 1.2),
    )

    covariates = pd.DataFrame({
        "stress": standardize(stress),
        "sleep_loss": standardize(sleep_loss),
        "rhythm_irregularity": standardize(rhythm_irregularity),
    })

    return covariates


def make_controlled_covariates(T, perturbations=None):
    """
    Tworzy kontrolowane zakłócenia X_t do eksperymentu scenariuszowego.

    Przykład perturbacji:
    perturbations = [
        {"var": "stress", "start": 90, "end": 130, "magnitude": 1.5},
        {"var": "sleep_loss", "start": 220, "end": 235, "magnitude": 1.8},
    ]
    """

    covariates = pd.DataFrame({
        "stress": np.zeros(T),
        "sleep_loss": np.zeros(T),
        "rhythm_irregularity": np.zeros(T),
    })

    if perturbations is None:
        return covariates

    for p in perturbations:
        var = p["var"]
        start = int(p["start"])
        end = int(p["end"])
        magnitude = float(p.get("magnitude", 1.0))

        if var not in covariates.columns:
            raise ValueError(f"Nieznana zmienna X_t: {var}")

        start = max(0, start)
        end = min(T, end)

        covariates.loc[start:end - 1, var] += magnitude

    return covariates


# ============================================================
# 4. Hysteresis gate operator
# ============================================================

def classify_hysteresis(z, params):
    """
    Klasyfikuje ukryty stan afektywny z_t do stanów:
    D* — modelowy stan depresyjny
    E  — eutymia
    H* — modelowy stan hipomaniakalny

    Klasyfikacja używa:
    - histerezy,
    - oddzielnych progów wejścia i wyjścia,
    - średnich kroczących dla D* i H*.
    """

    z = np.asarray(z, dtype=float)
    T = len(z)

    zbar_D = trailing_mean_exact(z, params.L_D)
    zbar_H = trailing_mean_exact(z, params.L_H)

    states = np.full(T, STATE_E, dtype=int)

    for t in range(T):
        previous_state = states[t - 1] if t > 0 else STATE_E

        d_value = zbar_D[t]
        h_value = zbar_H[t]

        keep_D = (
            previous_state == STATE_D
            and not np.isnan(d_value)
            and d_value < params.theta_D_out
        )

        keep_H = (
            previous_state == STATE_H
            and not np.isnan(h_value)
            and h_value > params.theta_H_out
        )

        if keep_D:
            states[t] = STATE_D
            continue

        if keep_H:
            states[t] = STATE_H
            continue

        enter_D = (
            not np.isnan(d_value)
            and d_value < params.theta_D_in
        )

        enter_H = (
            not np.isnan(h_value)
            and h_value > params.theta_H_in
        )

        if enter_D and enter_H:
            excess_D = abs(d_value - params.theta_D_in) / (abs(params.theta_D_in) + 1e-8)
            excess_H = abs(h_value - params.theta_H_in) / (abs(params.theta_H_in) + 1e-8)

            states[t] = STATE_D if excess_D >= excess_H else STATE_H

        elif enter_D:
            states[t] = STATE_D

        elif enter_H:
            states[t] = STATE_H

        else:
            states[t] = STATE_E

    return states, zbar_D, zbar_H


# ============================================================
# 5. Simulation of a single trajectory
# ============================================================

def simulate_trajectory(params, covariates=None, seed=42):
    """
    Generuje jedną trajektorię modelu.

    Zwraca DataFrame zawierający:
    B_t       — wolna komponenta
    A_t       — amplituda labilności
    R_t       — szybka komponenta
    z_t       — ukryty stan afektywny
    y_t       — obserwowany pomiar nastroju
    s_t       — stan dyskretny
    X_t       — czynniki zewnętrzne
    """

    rng = np.random.default_rng(seed)
    T = params.T

    if covariates is None:
        covariates = generate_covariates(T, rng)

    covariates = covariates.copy()
    X = covariates.to_numpy(dtype=float)

    beta = np.asarray(params.beta, dtype=float)
    a2 = np.asarray(params.a2, dtype=float)

    if X.shape[1] != len(beta) or X.shape[1] != len(a2):
        raise ValueError("Liczba kolumn X_t musi odpowiadać długości beta i a2.")

    t = np.arange(T)

    # Wolna komponenta podatności afektywnej
    B_t = params.A_B * np.sin(
        (2 * np.pi * t / params.T_B) + params.phi_B
    )

    # Zmienna amplituda labilności nastroju
    A_raw = (
        params.a0
        + params.a1 * np.sin((2 * np.pi * t / params.T_A) + params.phi_A)
        + X @ a2
    )

    A_t = softplus(A_raw)

    # Szybka komponenta labilności
    R_t = A_t * np.sin(
        (2 * np.pi * t / params.T_R) + params.phi_R
    )

    # Szum procesu ukrytego
    epsilon_t = rng.normal(0, params.sigma_z, T)

    # Ukryty stan afektywny
    z_t = params.mu + B_t + R_t + X @ beta + epsilon_t

    # Warstwa obserwacyjna
    eta_t = rng.normal(0, params.sigma_y, T)

    y_cont = params.alpha + params.lambda_y * z_t + eta_t

    # Przykład dzienniczka nastroju od -5 do +5
    y_ord = np.clip(np.rint(y_cont), -5, 5).astype(int)

    # Dyskretne stany modelowe
    states, zbar_D, zbar_H = classify_hysteresis(z_t, params)

    result = pd.DataFrame({
        "day": np.arange(1, T + 1),
        "B_slow": B_t,
        "A_lability": A_t,
        "R_fast": R_t,
        "z": z_t,
        "zbar_D": zbar_D,
        "zbar_H": zbar_H,
        "y_cont": y_cont,
        "y_ord": y_ord,
        "state_code": states,
        "state": [STATE_LABELS[s] for s in states],
    })

    result = pd.concat(
        [result, covariates.reset_index(drop=True)],
        axis=1,
    )

    return result


# ============================================================
# 6. Segment Analysis and Trajectory Metrics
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
    ax.plot(df["day"], df["y_cont"], alpha=0.35, label=r"$y_t$")
    # Operator histerezy porównuje z progami średnie kroczące,
    # nie każdy pojedynczy punkt z_t.
    ax.plot(df["day"], df["zbar_D"], linewidth=1.5, label=r"$\bar{z}_{D,t}$")
    ax.plot(df["day"], df["zbar_H"], linewidth=1.3, label=r"$\bar{z}_{H,t}$")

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

def prepare_calibration_bank(params, n=1500, seed=20261219):
    """
    Raz generuje bank trajektorii i obliczone średnie kroczące.
    Każda kolumna odpowiada jednej rocznej realizacji.
    Progi wejścia nie wpływają na z_t, dlatego można używać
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


def batch_hysteresis_days(mean_D, mean_H, params):
    """
    Wektorowa wersja operatora classify_hysteresis(), stosowana
    wyłącznie do szybkiego strojenia parametrów na banku trajektorii.
    Zwraca liczbę dni D* i H* dla każdej trajektorii.
    Kolejność warunków oraz rozstrzyganie konfliktu D*/H*
    są takie same jak w oryginalnym operatorze.
    """
    if mean_D.shape != mean_H.shape or mean_D.ndim != 2:
        raise ValueError("Macierze średnich muszą mieć ten sam kształt (T, n).")

    n = mean_D.shape[1]
    states = np.full(n, STATE_E, dtype=int)
    days_D = np.zeros(n, dtype=int)
    days_H = np.zeros(n, dtype=int)

    for d, h in zip(mean_D, mean_H):
        # Porównanie z NaN daje False, tak jak w oryginalnym operatorze.
        keep_D = (states == STATE_D) & (d < params.theta_D_out)
        keep_H = (states == STATE_H) & (h > params.theta_H_out)
        enter_D = d < params.theta_D_in
        enter_H = h > params.theta_H_in

        excess_D = np.abs(d - params.theta_D_in) / (abs(params.theta_D_in) + 1e-8)
        excess_H = np.abs(h - params.theta_H_in) / (abs(params.theta_H_in) + 1e-8)

        choose_D = enter_D & (~enter_H | (excess_D >= excess_H))

        states = np.where(
            keep_D, STATE_D,
            np.where(
                keep_H, STATE_H,
                np.where(choose_D, STATE_D,
                         np.where(enter_H, STATE_H, STATE_E))
            )
        )
        days_D += (states == STATE_D)
        days_H += (states == STATE_H)

    return days_D, days_H


def calibrate_entry_thresholds(
    params,
    target_D=57.0,
    target_H=42.0,
    n=1500,
    seed=20261219,
):
    """
    Opcjonalna kalibracja dwóch progów wejścia przy mu = 0,
    poprzez minimalizację sumy kwadratów odchyleń od celów
    średniej liczby dni D* i H*.

    Wymaga SciPy tylko podczas tej dodatkowej kalibracji.
    Nie jest uruchamiana automatycznie.
    Weryfikacja końcowa odbywa się w sekcji 13 zwykłym
    run_monte_carlo(), na innych ziarnach.
    """
    from scipy.optimize import least_squares

    params = replace(params, mu=0.0, T=365)
    if not (0 <= target_D and 0 <= target_H and target_D + target_H <= params.T):
        raise ValueError("Niepoprawne cele liczby dni.")
    mean_D, mean_H = prepare_calibration_bank(params, n=n, seed=seed)

    def residuals(x):
        candidate = replace(
            params, theta_D_in=float(x[0]), theta_H_in=float(x[1])
        )
        d, h = batch_hysteresis_days(mean_D, mean_H, candidate)
        return np.array([d.mean() - target_D, h.mean() - target_H])

    # Zakresy odpowiadają dostrajaniu oryginalnego modelu
    # w kierunku większej częstości D* i mniejszej częstości H*.
    # Zachowują prawidłowy porządek progów przy theta_D_out=-0.35,
    # theta_H_out=+0.35.
    if params.theta_D_out <= -0.50 or params.theta_H_out >= 0.86:
        raise ValueError("Zakresy optymalizacji wymagają dostosowania do progów wyjścia.")

    fit = least_squares(
        residuals,
        x0=[-0.79, 0.93],
        bounds=([-0.84, 0.86], [-0.50, 1.30]),
        diff_step=0.005,
        xtol=1e-5,
    )

    fitted_D, fitted_H = map(float, fit.x)
    fitted = replace(params, theta_D_in=fitted_D, theta_H_in=fitted_H)
    rounded = replace(params, theta_D_in=round(fitted_D, 1),
                      theta_H_in=round(fitted_H, 1))

    results = []
    for label, candidate in [
        ("dopasowanie numeryczne", fitted),
        ("progi zaokrąglone", rounded),
    ]:
        d, h = batch_hysteresis_days(mean_D, mean_H, candidate)
        results.append({
            "wariant": label,
            "theta_D_in": candidate.theta_D_in,
            "theta_H_in": candidate.theta_H_in,
            "mean_days_D": float(d.mean()),
            "mean_days_H": float(h.mean()),
            "mean_days_E": float(params.T - d.mean() - h.mean()),
        })

    return rounded, pd.DataFrame(results)


# Aby samodzielnie powtórzyć kalibrację, odkomentuj:
# params_fitted, calibration_table = calibrate_entry_thresholds(ModelParams())
# display(calibration_table)
#
# Wynik dopasowania: około -0.70429 i +1.01351.
# Do dalszych eksperymentów wybrano proste progi -0.70 i +1.00.
# Nie używamy zbioru weryfikacyjnego do dopasowywania tych progów.


# ============================================================
# 10. Representative simulation
# ============================================================

params = ModelParams()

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

fig, ax = plot_state_track(
    df,
    title="Discrete state model"
)

fig.savefig(PLOTS_DIR / "figure_state_track.png", dpi=300, bbox_inches="tight")






# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#%%
# ============================================================
# 11. Comparison of models with and without hysteresis
# ============================================================

params_hysteresis = ModelParams()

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









# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#%%
# ============================================================
# 12. Controlled Distress: Stress and Sleep Deprivation
# ============================================================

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

fig, ax = plot_state_track(
    df_controlled,
    title="Model states under controlled disturbances $X_t$"
)

fig.savefig(PLOTS_DIR / "figure_controlled_perturbation_states.png", dpi=300, bbox_inches="tight")



# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#%%
# ============================================================
# 13. Monte Carlo: independent verification of calibration
# ============================================================

# Kalibracja: 1500 trajektorii, ziarno 20261219.
# Weryfikacja: 2000 niezależnych trajektorii, ziarno 2026.
# W obu porównywanych wersjach używamy tego samego ziarna weryfikacji,
# więc realizacje X_t, epsilon_t i eta_t są parami identyczne.
N_MC = 2000
SEED_MC = 2026

# Poprzedni model różni się wyłącznie dwoma progami wejścia.
params_original = replace(
    params,
    theta_D_in=-0.85,
    theta_H_in=0.85
)

mc_original = run_monte_carlo(
    n=N_MC,
    params=params_original,
    seed=SEED_MC,
)

mc_results = run_monte_carlo(
    n=N_MC,
    params=params,
    seed=SEED_MC,
)

# Pełne wyniki modelu skalibrowanego.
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

# Porównanie średnich, odchylenia standardowego i błędu standardowego
# (zmienność Monte Carlo, a nie niepewność kliniczna).
comparison_rows = []

for model_name, results in [
    ("Poprzedni model", mc_original),
    ("Model skalibrowany", mc_results),
]:
    for state, column in [("D*", "days_D"), ("E", "days_E"), ("H*", "days_H")]:
        values = results[column]
        comparison_rows.append({
            "model": model_name,
            "state": state,
            "mean_days": values.mean(),
            "sd_days": values.std(ddof=1),
            "se_mean": values.std(ddof=1) / np.sqrt(len(values)),
            "n": len(values),
        })

mc_comparison = pd.DataFrame(comparison_rows)

print("Porównanie rocznej liczby dni (średnia z Monte Carlo):")
display(mc_comparison.round(3))

print("Średnie liczby segmentów modelowych:")
display(pd.DataFrame({
    "Poprzedni model": mc_original[["n_D_segments", "n_H_segments"]].mean(),
    "Model skalibrowany": mc_results[["n_D_segments", "n_H_segments"]].mean(),
}).round(3))

# Sprawdzenie, że każdy dzień należy dokładnie do jednego ze stanów.
for results in [mc_original, mc_results]:
    assert (results[["days_D", "days_E", "days_H"]].sum(axis=1) == params.T).all()

mc_original.to_csv(RESULTS_DIR / "monte_carlo_results_original.csv", index=False)
mc_results.to_csv(RESULTS_DIR / "monte_carlo_results_calibrated.csv", index=False)
mc_comparison.to_csv(RESULTS_DIR / "monte_carlo_comparison.csv", index=False)

# Wykres średniej liczby dni w roku (poprzedni i nowy model).
# Słupki błędu oznaczają SE średniej, nie rozrzut pojedynczego pacjenta.
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(3)
width = 0.35
cols = ["days_D", "days_E", "days_H"]

for offset, results, label, color in [
    (-width / 2, mc_original, "Original", "#9CA3AF"),
    (width / 2, mc_results, "Calibrated", "#42877C"),
]:
    means = results[cols].mean().to_numpy()
    errors = results[cols].std(ddof=1).to_numpy() / np.sqrt(len(results))
    bars = ax.bar(
        x + offset, means, width, yerr=errors,
        capsize=3, label=label, color=color
    )
    ax.bar_label(bars, fmt="%.1f", padding=4)

ax.set_xticks(x)
ax.set_xticklabels(["D*", "E", "H*"])
ax.set_ylabel("Mean days per year")
ax.set_title(f"Annual state occupancy (Monte Carlo, N={N_MC})")
ax.set_ylim(0, max(mc_original["days_E"].mean(),
                  mc_results["days_E"].mean()) * 1.18)
ax.legend()
fig.tight_layout()
fig.savefig(PLOTS_DIR / "figure_calibrated_annual_days.png", dpi=300,
            bbox_inches="tight")


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++



#%%
# ============================================================
# 14. Sensitivity analysis: sigma_z × A_B
# ============================================================

sigma_values = np.linspace(0.03, 0.35, 8)
A_B_values = np.linspace(0.20, 1.00, 8)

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




# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#%%
# ============================================================
# 15. The probability of at least one D* or H* occurring
# ============================================================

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






