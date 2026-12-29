# Публичный API `interfero-relief`

## Единицы измерения

- **Высота (`heights`)** — микрометры (мкм).
- **`pixel_size_um`** — размер пикселя в микрометрах (мкм/пиксель).
- **Метрики шероховатости (`ra`, `rq`, `rz`, `peak_to_valley`)** — микрометры (мкм).

## Ядро (`preprocess` и `metrics`)

### `HeightMap`
Неизменяемый контейнер карты высот:
- `heights: np.ndarray` — двумерный массив высот;
- `pixel_size_um: float` — шаг сетки в мкм;
- `mask: np.ndarray | None` — булева маска невалидных пикселей (`True` — пиксель исключён).

### `valid_mask(height_map) -> np.ndarray`
Возвращает булеву маску конечных и незамаскированных пикселей.

### `remove_plane_tilt(height_map) -> HeightMap`
Вычитает плоскость наименьших квадратов по валидным точкам.

### `clip_outliers_mad(height_map, sigma_thresh=6.0) -> HeightMap`
Помечает выбросы по критерию MAD в маске `HeightMap`. Возвращает новый `HeightMap`.

### `compute_roughness(height_map, zero_mean=True) -> RoughnessMetrics`
Возвращает `ra`, `rq`, `rz`, `peak_to_valley`, `valid_count`.

### `compute_protrusion_histogram(height_map, bin_edges, min_height=None) -> ProtrusionHistogram`
Строит гистограмму по массиву границ интервалов `bin_edges`.
Возвращает `bin_edges`, `counts`, `modal_interval`, `modal_count`.

## Ввод-вывод (`io`)

- `load_height_map(path, pixel_size_um) -> HeightMap` — чтение `.npy` или `.csv`.
- `write_summary_json(path, roughness, histogram)` — экспорт сводки в JSON.
- `write_histogram_csv(path, histogram)` — экспорт таблицы интервалов в CSV.

## Графики (`plotting`)

- `plot_protrusion_histogram(histogram, output_path, ...)` — сохранение PNG-гистограммы без вызова `plt.show()`.

## CLI (`cli`)

Запуск через модуль (пока пакет не установлен):

```powershell
$env:PYTHONPATH = "src"
python -m interfero_relief.cli --help