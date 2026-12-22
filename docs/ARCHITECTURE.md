# Architektura projektu

Projekt `chad-simulation` implementuje hybrydowy, wieloskalowy model histerezowy przebiegu choroby afektywnej dwubiegunowej typu II. Kod składa się z dwóch warstw:

- **biblioteki** (`src/bipolar_model/`): sam model, bez wykresów i zapisu plików,
- **skryptu** (`scripts/`): eksperymenty, kalibracja i wykresy do artykułu, zbudowane na bibliotece.

```
pakiet bipolar_model  ──►  scripts/code_all_BDII.py  ──►  plots/*.png
(model i symulacja)        (eksperymenty, kalibracja)      (wyniki)
```

## Pliki

```
Article/
├── src/bipolar_model/
│   ├── __init__.py
│   └── model.py
├── scripts/
│   └── code_all_BDII.py
├── notebooks/
├── parametry_v1.ipynb
├── parametry_v2.ipynb
├── plots/
├── docs/
├── pyproject.toml
└── requirements.txt
```

### `src/bipolar_model/`

Pakiet Pythona z rdzeniem modelu, instalowany poleceniem `pip install -e .`.

- **`__init__.py`**: oznacza katalog jako pakiet.
- **`model.py`**: cały model matematyczny. Zawiera parametry (`ModelParams`), generowanie czynników zewnętrznych (stres, utrata snu, nieregularność rytmu dobowego), symulację ukrytego stanu afektywnego z_t i obserwowanego nastroju y_t oraz operator histerezy, który przypisuje każdemu dniowi stan D*, E albo H*. Główny punkt wejścia to `simulate_trajectory`.

### `scripts/`

- **`code_all_BDII.py`**: program uruchamiający wszystkie analizy do artykułu: 5 eksperymentów (trajektoria reprezentatywna, porównanie z histerezą i bez niej, kontrolowane perturbacje, Monte Carlo, analiza wrażliwości), kalibrację progów histerezy do danych klinicznych (Tondo i wsp., 2017) i analizę wpływu poziomu bazowego mu. Wyniki zapisuje jako wykresy w `plots/`. Flagi `--experiments-only` i `--calibration-only` pozwalają uruchomić tylko jedną część.

### `notebooks/`

Wcześniejsze wersje kodu i materiały robocze. Mają własne kopie modelu i nie korzystają z pakietu `bipolar_model`.

- **`260529_article.ipynb` / `.py`**: wersja kodu do artykułu z maja 2026 (notatnik i jego odpowiednik `.py` synchronizowany przez Jupytext).
- **`code_all.py`**: pierwotna pełna wersja programu, z której powstały pakiet i skrypt.
- **`code_calibrated.py`**: wcześniejszy wariant kalibracji z asymetrycznymi progami wejścia.
- **`code.ipynb`**: pusty notatnik roboczy.

### Notatniki z parametrami

- **`parametry_v1.ipynb`**: odczytuje parametry `ModelParams` ze wskazanego pliku z kodem i pokazuje je w tabeli.
- **`parametry_v2.ipynb`**: to samo, dodatkowo z opisem znaczenia każdego parametru.

### Pozostałe

- **`plots/`**: wykresy generowane przez skrypt.
- **`docs/`**: dokumentacja, changelogi i lista TODO.
- **`pyproject.toml`**: metadane projektu, zależności i konfiguracja pakietu (układ `src/`).
- **`requirements.txt`**: zamrożone wersje zależności, generowane przez `pip-compile`.
