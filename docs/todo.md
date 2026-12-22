# TODO

## Dokumentacja

- [ ] Uzupełnij opisy funkcjonalności w katalogu `docs/features/`. Każdy plik powinien zawierać: cel, matematykę (równania i parametry).
  - [ ] `01-model.md` — `ModelParams`, równania z_t (B_t, R_t, A_t), warstwa obserwacji y_t
  - [ ] `02-czynniki-zewnetrzne.md` — X_t: AR(1), losowe impulsy, kontrolowane perturbacje
  - [ ] `03-histereza.md` — stany D*/E/H*, progi wejścia/wyjścia, okna L_D i L_H
  - [ ] `04-metryki-trajektorii.md` — segmenty, macierz przejść, `summarize_trajectory`
  - [ ] `05-monte-carlo.md` — `run_monte_carlo`, wynik `monte_carlo_results.csv`
  - [ ] `06-analiza-wrazliwosci.md` — `sensitivity_grid`, mapy ciepła
  - [ ] `07-kalibracja.md` — dopasowanie progów do Tondo i wsp. (2017), analiza mu
  - [ ] `08-wizualizacje.md` — wykresy z `plots/`: co pokazują i która funkcja je tworzy

Możesz użyć czata do wygenerowania ten dokumentacji. Ważne, żeby w tym jednym miejscu znalazł się opis. 

## Do zastanowienia
- [ ] Jak dobierać parametry `beta` dla zmiennych towarzyszących (X_t)?