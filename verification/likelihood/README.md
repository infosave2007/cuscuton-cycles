# Подгонка V8 к данным

[Скрипт](fit_v8.py) · [Результат](../data/v8_likelihood_fits.json) · [Записка V8](../../research_notes/LQC_CUSCUTON_V8_DATA_COMPARISON_RU.md)

Эта подгонка не входит в `run_verification.py` и CI: ей нужны CAMB и около 100 МБ внешних таблиц. Модуль V8 читает готовый JSON и заново проверяет по нему фон, цикл и возмущения.

Из этой папки, в отдельном окружении. Каталог для данных лучше держать вне репозитория:

```bash
python -m pip install camb==1.6.0 "scipy>=1.11"
python fit_v8.py --data ~/cuscuton-data --download
python fit_v8.py --data ~/cuscuton-data
```

`--download` берёт файлы из закреплённых коммитов и сверяет SHA-256. Второй запуск сначала проверяет расчёт, затем выполняет 26 подгонок и **перезаписывает** `v8_likelihood_fits.json`. После этого надо обновить эталон V8.

| Данные | Источник |
|---|---|
| Planck 2018 plik-lite, TT при $\ell<30$, линзирование, DESI DR2 | [сборка в `vmf`](https://github.com/infosave2007/vmf/tree/cf2aa70467d1425c8be3cbbcec51ad7cfb8dbf4d/verification/data) |
| Pantheon+, Union3, DES 5 лет, DES-Dovekie | [`CobayaSampler/sn_data`](https://github.com/CobayaSampler/sn_data/tree/61d96434cafc2770928322c38e5a750e686368ae) |

Сами таблицы в этот репозиторий не скопированы: они принадлежат своим авторам.
