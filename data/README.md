# Данные

## Numenta Anomaly Benchmark

Семь CSV из [realKnownCause](https://github.com/numenta/NAB/tree/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/realKnownCause) и [combined_windows.json](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/labels/combined_windows.json) взяты из одной версии NAB. [Лицензия на данные](NAB-LICENSE.txt).

Внутри каждого окна, включая обе границы, точка получает метку 1. Повторные значения с одинаковой меткой времени усредняются до разбиения. Порядок хронологический. Первые 10% наблюдений используются для обучения, следующие 5% для калибровки порога, оставшиеся 85% для теста. Числа в [таблице разбиений](../results/nab_split.csv) относятся к отдельным временным рядам. В проекте оценивается F1. Официальная метрика NAB учитывает время первого срабатывания иначе.

## Mars Science Laboratory

Файл [labeled_anomalies.csv из Telemanom](https://github.com/khundman/telemanom/blob/2e6c5b6c3558e7835601519b7bdef37c649bdbdc/labeled_anomalies.csv) сохранён как `nasa.csv`. [Лицензия Telemanom](Telemanom-LICENSE.txt).

Используются только строки с `spacecraft == "MSL"`. Для каждого из 27 каналов строится бинарная маска длины `num_values`. Правая граница эпизода включена. Для опыта со случайными оценками достаточно разметки, поэтому показания приборов не загружаются.

Оба набора читает [pa/data.py](../pa/data.py).
