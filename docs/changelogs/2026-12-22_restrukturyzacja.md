# Changelog — commit `2dbdb8d` „Restructured programme”

**Data:** 2026-12-22
**Autor:** jprzewocki

## Podsumowanie

Program został podzielony na bibliotekę i skrypt. Rdzeń modelu (parametry, generowanie czynników zewnętrznych, operator histerezy, symulacja trajektorii) przeniesiono z monolitycznego pliku `code_all_BDII.py` do pakietu `bipolar_model` w katalogu `src/`. Skrypt z eksperymentami trafił do katalogu `scripts/` i importuje model z pakietu. Logika i wartości parametrów modelu się nie zmieniły.

## Zmiany w strukturze projektu

| Przed | Po |
|---|---|
| `code_all_BDII.py` (w katalogu głównym) | `scripts/code_all_BDII.py` |
| — | `src/bipolar_model/__init__.py` (nowy, pusty) |
| — | `src/bipolar_model/model.py` (nowy, 402 linie) |

## `src/bipolar_model/model.py` (nowy moduł)

Trafił tu kod, który wcześniej stanowił sekcje 1–5 pliku `code_all_BDII.py`:

- **Stałe stanów:** `STATE_D`, `STATE_E`, `STATE_H`, `STATE_LABELS`.
- **`ModelParams`:** zamrożona dataclass z parametrami modelu (wartości domyślne, w tym skalibrowane progi histerezy `theta_*`, bez zmian).
- **Funkcje pomocnicze:** `softplus`, `trailing_mean_exact`, `standardize`.
- **Generowanie czynników zewnętrznych X_t:** `ar1_process`, `add_random_pulses`, `generate_covariates`, `make_controlled_covariates`.
- **Operator histerezy:** `classify_hysteresis`.
- **Symulacja:** `simulate_trajectory`.

Drobne zmiany techniczne:
- adnotacje typów `Tuple[float, ...]` z modułu `typing` zastąpiono wbudowanym `tuple[float, ...]` (Python ≥ 3.9; projekt wymaga ≥ 3.13),
- funkcje są ułożone w innej kolejności niż wcześniej (np. `softplus`, `generate_covariates`), co nie wpływa na działanie.

## `scripts/code_all_BDII.py`

- Usunięto definicje przeniesione do pakietu i dodano import:
  ```python
  from bipolar_model.model import (
      simulate_trajectory,
      STATE_E, STATE_H, STATE_D, STATE_LABELS,
      generate_covariates,
      make_controlled_covariates,
      ModelParams,
  )
  ```
- Usunięto nieużywane już importy `dataclass` i `typing.Tuple` (zostaje `replace` z `dataclasses`).
- `BASE_DIR` wskazuje teraz katalog nadrzędny skryptu (`Path(__file__).resolve().parent.parent`), więc wykresy dalej zapisują się do `plots/` w katalogu głównym projektu.
- Numeracja sekcji zaczyna się od nowa: dawna sekcja „6. Segment Analysis and Trajectory Metrics” ma teraz numer 1.
- Kod uruchomieniowy przeniesiono z bloku `if __name__ == "__main__":` do funkcji `main()`; `import argparse` jest teraz na początku pliku.
- **Interfejs CLI:** usunięto flagę `--full`. Domyślne zachowanie się nie zmienia: bez flag uruchamiane są wszystkie eksperymenty i kalibracja. Zostają flagi `--experiments-only` i `--calibration-only`.

## `pyproject.toml`

- Dodano sekcję `[build-system]` (setuptools), dzięki czemu projekt można instalować jako pakiet.
- Dodano `[tool.setuptools.packages.find]` z `where = ["src"]` (układ *src layout*).
- Dodano drugiego autora: Janusz Przewocki.

## Uwagi dla użytkowników

- Przed uruchomieniem skryptu pakiet trzeba zainstalować w trybie edytowalnym, aby import `bipolar_model` działał:
  ```bash
  pip install -e .
  ```
- Nowa ścieżka uruchomienia: `python scripts/code_all_BDII.py [--experiments-only | --calibration-only]`.
- Wywołania z flagą `--full` trzeba zmienić: wystarczy uruchomić skrypt bez flag.
