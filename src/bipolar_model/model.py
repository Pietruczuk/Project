from dataclasses import dataclass

import pandas as pd
import numpy as np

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
    beta: tuple[float, ...] = (-0.35, 0.30, 0.00)

    # wpływ czynników zewnętrznych X_t na amplitudę labilności A_t
    # kolejność: stress, sleep_loss, rhythm_irregularity
    a2: tuple[float, ...] = (0.15, 0.20, 0.25)

    # szum procesu ukrytego
    sigma_z: float = 0.12

    # Nowe progi (zaokrąglone do 3 miejsc po kalibracji).
    # Szerokość pętli D*: 0.35; szerokość pętli H*: 0.65.
    # Asymetria dotyczy klasyfikacji stanów przy niezmienionym z_t.
    theta_D_in: float = -0.524
    theta_D_out: float = -0.174
    theta_H_in: float = 1.050
    theta_H_out: float = 0.400

    # okna decyzyjne
    L_D: int = 14
    L_H: int = 4

    # warstwa obserwacyjna
    alpha: float = 0.0
    lambda_y: float = 1.0
    sigma_y: float = 0.25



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


def softplus(x):
    """
    Gładka dodatnia funkcja aktywacji:
    softplus(x) = log(1 + exp(x))
    """
    return np.logaddexp(0, x)


def standardize(x, eps=1e-8):
    """
    Standaryzacja zmiennej do średniej 0 i odchylenia standardowego 1.
    """
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + eps)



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
