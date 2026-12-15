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

## V9: уравнения кускутона и полные погрешности

[Записка V9](../../research_notes/LQC_CUSCUTON_V9_ACTION_POSTERIORS_RU.md) · [Результат](../data/v9_class_posteriors.json)

Нужен CLASS 3.4.5 с [правкой](class_v9_cuscuton.patch): она добавляет `fluid_equation_of_state = cuscuton` и таблицу фона `cuscuton_file`. С `use_ppf = no` решаются уравнения модели, только в синхронной калибровке и плоском пространстве.

```bash
git clone https://github.com/lesgourg/class_public
git -C class_public checkout 9c8c7f6fa9db61d82859cd381b62ecfd360eb554
git -C class_public apply "$PWD/class_v9_cuscuton.patch"
python -m pip install numpy scipy sympy cython setuptools wheel camb==1.6.0
python -m pip install --no-build-isolation ./class_public
```

Данные те же, что для V8. Рабочий каталог хранит обучающие точки, поэтому прерванный расчёт можно продолжить. На 8 процессах всё вместе заняло около 6 часов:

```bash
D=~/cuscuton-data; W=~/cuscuton-v9
python mcmc_v9.py --data $D --work $W --model lcdm --rounds 2 --count 500 --importance 400 --output $W/lcdm.json
python mcmc_v9.py --data $D --work $W --model strong_screening --output $W/s1.json
python mcmc_v9.py --data $D --work $W --model strong_screening --delta0 0.3 --c-de-max 3.4 --x-s-max 10 --output $W/s03.json
python record_v9.py --work $W $W/lcdm.json $W/s1.json $W/s03.json
```

Последняя команда **перезаписывает** `v9_class_posteriors.json`. После этого надо обновить эталон V9.

### Сходимость и значимость

[Скрипт](significance_v9.py) · [Результат](../data/v9_significance.json)

Скрипт использует только обучающие точки из рабочего каталога, CLASS не нужен. Для каждого набора данных и $\delta_0$ он запускает четыре независимых ансамбля цепей, два из них — с краёв интервала $x_s$. Затем он строит распределение $\Delta\chi^2$ для 400 000 искусственных наборов данных, сгенерированных из ΛCDM:

```bash
python significance_v9.py --work $W
```

Команда **перезаписывает** `v9_significance.json`. После этого надо обновить эталон V9.
