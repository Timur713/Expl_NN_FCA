# Expl_NN_FCA — Animals with Attributes 2

**Автор:** Isanbirdin Timur.

Сравниваем, насколько бинарные контексты активаций и выходных весов сохраняют предсказания MLP и позволяют объяснить её решения. Использованы готовые эмбеддинги ResNet101 для всех 50 классов AwA2 и три активации последнего скрытого слоя: ReLU, Swish и Tanh.

## Материалы для проверки

| Файл | Содержание |
| --- | --- |
| [Основной notebook](AwA2_FCA.ipynb) | Выполненный эксперимент: данные, модели, FCA, правила, сравнения и устойчивость |
| [Отчёт](output/pdf/report.pdf) | Методика, таблицы fidelity и различимости классов, оба фрагмента решёток и интерпретация |
| [Презентация](output/pdf/slides_academic_en.pdf) | Финальный английский PDF. Слайды 1–14 для доклада, 15–19 для вопросов |
| [Результаты](output/results.zip) | 9 чекпойнтов, O/W, таблицы метрик, решётки, импликации и правила |

Точность MLP на тесте составляет 90,6–91,4%. Для Tanh бинарный 1-NN с нулевым порогом в среднем повторяет 95,6% предсказаний MLP. Contrast-MI улучшает нулевой baseline для ReLU и Swish, но по средней тестовой fidelity не обходит лучший простой порог.

## Проверка и воспроизведение

Notebook и PDF можно открыть сразу. Для запуска тестов нужен Python 3.12:

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements-lock.txt
make check
```

`make check` распаковывает сохранённый запуск в `build/` и проверяет код и артефакты. Скачивать данные или переобучать модели для этого не нужно. `make unpack` даёт прямой доступ к моделям и CSV, а `make notebook` выполняет основной notebook по сохранённым результатам в чистой копии.

Для полного повторения эксперимента используйте `make reproduce`. Команда скачивает метаданные и готовые эмбеддинги с сайта AwA2, проверяет SHA256 и сохраняет новый запуск в `build/` без замены архива для сдачи. Исходные фотографии для расчётов не нужны. Эксперимент выполнен на CPU под macOS ARM64. На другой платформе побитовое совпадение не гарантируется.

В архиве `threshold_survey.csv` содержит сравнение порогов и различимость классов, `surrogates.csv` и `local_comparison.csv` — глобальное и локальное сравнения, `fca_metrics.csv` и `stability.csv` — метрики понятий и устойчивости. Фрагменты, импликации и связи с атрибутами сохранены в JSON и в `figures/`.

## Источники

- [ТЗ Expl_NN_FCA](https://github.com/MariiaZueva/Expl_NN_FCA)
- [Animals with Attributes 2](https://cvml.ista.ac.at/AwA2/)
- [Hirth & Hanika, Conceptual Views of Neural Networks](https://arxiv.org/abs/2209.13517)
- Фото в презентации (Creative Commons по метаданным AwA2): [mkooiman](https://www.flickr.com/photos/mkooiman/359002213/), [brian.gratwicke](https://www.flickr.com/photos/briangratwicke/14831622823/) (кадрировано на обложке), [orca_bc](https://www.flickr.com/photos/101951515@N07/10219227735/).
