# Task_3_Big_Shots
# Now your chance to ~~be~~ find a big shot!
# interfero-relief

Командный Python-проект (ФФ НГУ, 2026) для пакетного анализа интерферограмм и рельефа поверхности: предобработки карт высот с учётом масок и `NaN`, расчёта базовых параметров шероховатости и построения гистограмм выступов.

Репозиторий: `https://github.com/aprokofev2-beeque/Task_3_Big_Shots.git`
# Файлы которые использовались в курсовой в папке: `data_csv`

## Возможности

- **Модель карты высот (`HeightMap`):** неизменяемый контейнер с двумерным массивом высот (`float64`), шагом `pixel_size_um` (мкм/пиксель) и опциональной булевой маской невалидных пикселей (`True` — исключённый пиксель).
- **Предобработка (`preprocess.py`):**
  - `valid_mask` — маска конечных и незамаскированных пикселей;
  - `remove_plane_tilt` — выравнивание наклона МНК по валидным точкам (`z = ax + by + c`) с сохранением `NaN` и маски;
  - `clip_outliers_mad` — пометка выбросов в маске по критерию MAD (по умолчанию `sigma_thresh=6.0`) без изменения исходных высот.
- **Метрики и гистограммы (`metrics.py`):**
  - `compute_roughness` — `Ra`, `Rq`, `Rz` (по 5% пиков и 5% впадин, минимум 1 точка), `peak_to_valley` и `valid_count`;
  - `compute_protrusion_histogram` — гистограмма по строго возрастающим границам `bin_edges`, опциональный порог `min_height`, модальный интервал (`modal_interval`) и частота (`modal_count`).
- **Ввод-вывод и визуализация:** чтение `.npy`/`.csv`, экспорт `*_summary.json` и `*_histogram.csv`, сохранение PNG-гистограмм без `plt.show()`.
- **Качество и изоляция:** `src`-layout, строгая типизация (`mypy --strict`), отсутствие побочных эффектов при импорте, проверки `ruff` и `pytest` в CI (Python `3.10`, `3.11`, `3.12`), сборка через `Dockerfile`.

## Установка

Требуется Python `>= 3.10`.

```bash
git clone [https://github.com/aprokofev2-beeque/Task_3_Big_Shots.git](https://github.com/aprokofev2-beeque/Task_3_Big_Shots.git)
cd Task_3_Big_Shots
python -m pip install --upgrade pip
pip install -e ".[dev]"
