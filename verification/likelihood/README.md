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

## Условная проверка трёх точек излучения

[Метод, результаты и ограничения](../../docs/JOINT_RADIATION_RU.md). Из этой папки после получения архива Planck + DESI (сверхновые не нужны) и установки CAMB 1.6.0:

```bash
python joint_radiation.py --data ~/cuscuton-data/planck2018_plik_lite_lensing_desi_dr2.npz --jobs 4
python cycle_closure.py
```

Первая команда читает [локальный расчёт трёх точек](../vmf_comparison.json), проверяет SHA-256 архива и тестовый спектр, затем перезаписывает [joint_radiation.json](../data/joint_radiation.json). Вторая использует полученные параметры E1_1 и перезаписывает [cycle_closure.json](../data/cycle_closure.json). Они не меняют эталоны V8/V9. Без CAMB модульные тесты проверяют формулы и согласованность сохранённых результатов, но не повторяют подгонки.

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

## Проверка E1_1 в CLASS

[Научный итог и ограничения](../../docs/E1_V9_RESULTS_RU.md). В этом разделе пересчитываются фиксированные точки без изменения эталонов V9. [Новая подгонка слабой ветви](#подгонка-слабой-ветви-e1_1) следует за этим этапом.

Нужны Python 3.12 с зависимостями проекта, CAMB 1.6.0 и отдельная **чистая** сборка CLASS. Из каталога `verification/likelihood` в отдельном окружении:

~~~bash
D=~/cuscuton-data
python -m pip install camb==1.6.0 cython setuptools wheel
python fit_v8.py --data "$D" --download
C=$(mktemp -d)/class_public
git clone https://github.com/lesgourg/class_public.git "$C"
git -C "$C" checkout --detach 9c8c7f6fa9db61d82859cd381b62ecfd360eb554
git -C "$C" apply "$PWD/class_v9_cuscuton.patch"
git -C "$C" apply "$PWD/class_v9_radiation.patch"
python -m pip install --no-build-isolation --no-deps "$C"
~~~

Если исходные JSON уже есть в репозитории, отдельный шаг можно повторить независимо. Для полной последовательности сначала выполните [проверку трёх точек](#условная-проверка-трёх-точек-излучения), затем:

~~~bash
python pivot_closure.py
python production_closure.py
python supernova_holdout.py --data "$D"
python class_radiation.py --data "$D/planck2018_plik_lite_lensing_desi_dr2.npz" --jobs 4
python screening_path.py --data "$D" --jobs 4
~~~

Каждая команда перезаписывает свой одноимённый файл в `../data/`. Если меняются входы, пересчитайте зависящие от них шаги. Без внешних решателей можно запускать модульные тесты из корня; они проверяют формулы и записанные результаты, а не повторяют интегрирование в CLASS.

| Скрипт | Назначение |
|---|---|
| [pivot_closure.py](pivot_closure.py) | Две калибровки кинетического показателя χ и связи g на подогнанных циклах, проверка зависимости от начала интегрирования |
| [production_closure.py](production_closure.py) | По 176 мод для обновления вклада квантов; две параллельные задачи, без обратной подстановки |
| [supernova_holdout.py](supernova_holdout.py) | Расстояния CAMB для четырёх выборок по отдельности, без подгонки космологии |
| [class_radiation.py](class_radiation.py) | Переход PPF → уравнения V9 → раздельные начальные данные частиц → модуляция поля; проверки чувствительности |
| [screening_path.py](screening_path.py) | Девять значений экранирования при заданном угловом размере звукового горизонта; проверка расстояний в CLASS |

Второй патч добавляет два параметра, оба по умолчанию равны нулю. `thermal_ncdm_nid=1` компенсирует начальные моменты безмассовых и массивных реликтов в колонке NID. `cuscuton_phi_ini` задаёт начальное возмущение замороженного поля на единицу адиабатической моды, только при `use_ppf=no`. Обычная сборка CLASS без этих правок для новых расчётов не подходит.

## Подгонка слабой ветви E1_1

[Вывод и границы интерпретации](../../docs/E1_WEAK_FIT_RU.md). Используйте каталог `verification/likelihood`, окружение с **обоими** патчами CLASS 3.4.5 и входные JSON из предыдущего раздела. Нужны все файлы `fit_v8.py --download`, а не только Planck. Для повторения с записанными входами:

~~~bash
D=~/cuscuton-data
W=~/cuscuton-e1-weak
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python e1_prior.py
python e1_posterior.py --data "$D" --work "$W" --jobs 7 --count 400
python radiation_feedback.py
python e1_feedback.py
python e1_return.py --data "$D"
~~~

- `e1_prior.py` строит калибровку χ из решений для длинных волн. Для одного запуска подгонки достаточно сохранённого [e1_prior.json](../data/e1_prior.json).
- `e1_posterior.py` сам вызывает [e1_fit.py](e1_fit.py): 168 обучающих решений, пять подгонок, прямая оценка кандидатов и одной общей выборки из 400 новых точек. Не объединяйте выборки сверхновых. Рабочий каталог хранит невязки и вспомогательные цепи. Прерванный расчёт можно продолжить той же командой, а `--count` увеличить. Для другой версии решателя, исходников или окружения используйте **новый** каталог.
- Публикуются [описание и результаты](../data/e1_fit.json) и [выборка с вкладами в χ²](../data/e1_fit.npz). Это не 200 тысяч прямых решений CLASS. В NPZ строки `points`, `derived`, `blocks` и `log_proposal` упорядочены одинаково; столбцы перечислены в JSON (`bounds`, `derived_order`, `block_order`). В `profile_*` идут пары кандидатов до и после применения ограничений в порядке `results`, **не** образцы для интервалов. Изменение калибровки требует заново сформировать оба файла.
- `radiation_feedback.py` независимо считает две серии по четыре цикла на прежнем фоне (два процесса). `e1_feedback.py` берёт из новой подгонки профиль Planck + DESI и считает три цикла на его фоне. `e1_return.py` проверяет возвращённое состояние, повторяет CLASS на двух сетках и проверяет пять прежних точек ΛCDM. Это не повторная оптимизация.
- Команды перезаписывают соответствующие результаты в `verification/data`, не эталоны V8/V9. Без внешних решателей из корня репозитория: `python -m unittest discover -s verification -p 'test_e1_*.py'` и `python -m unittest discover -s verification -p 'test_radiation_feedback.py'`. Они проверяют формулы, сохранённые результаты и пересчёт интервалов, но не воспроизводят спектры CLASS.

## Длинные серии E1_1

[Результаты и физические ограничения](../../docs/E1_STABILITY_RU.md) · [Отбор 45 узлов](../../docs/E1_REGION_RU.md). Работайте из `verification/likelihood` в том же окружении CAMB 1.6.0 и CLASS 3.4.5 с обоими патчами, что выше. Нужны входные файлы предыдущего этапа, включая `e1_feedback.json`. Команды перезаписывают **дополнительные** результаты в `verification/data`, не эталоны V1–V9.

~~~bash
D=~/cuscuton-data
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python e1_long.py
python ../e1_region.py --jobs 3 --write
python ../e1_cross.py --jobs 4
python e1_modes.py --jobs 2
python e1_continuous.py --jobs 2
python e1_screen.py --data "$D" --jobs 2
python e1_transport.py
~~~

- `e1_long.py` — две серии по 50 циклов с дискретной передачей заряда. Контроль спектра на циклах 1, 2, 10, 25, 40, 50. Между ними сохраняется последний интеграл производства.
- `e1_region.py` — исходный масштаб экранирования; `e1_cross.py` — новые масштабы с повторной калибровкой V4 и теми же критериями. Проверка идеальных жидкостей не заменяет профиль V9.
- `e1_modes.py` готовит [входные состояния](../data/e1_modes.json) коротких волн для исходной точки. `e1_continuous.py` совместно интегрирует их с фоном, выполняет проверки точности и строит [таблицу 51 отскока](../data/e1_continuous.json). Для замены связанной скалярной пары пробным полем используется контроль V8. Это модель с конечной полосой частот.
- `e1_screen.py` — скан масштаба, повторная калибровка χ, CLASS на двух сетках для выбранных точек и ещё две длинные серии при s = 0,08. Используется таблица фона с действительным значением s, без ограничения снизу из акустической аппроксимации старого V9. `e1_transport.py` берёт конечное состояние после 50 циклов и переносит фиксированный ансамбль возмущений.
- Без внешних решателей из корня проекта: `python -W error::RuntimeWarning -m unittest discover -s verification -p 'test_e1_*.py'`. Включены расчёт одного связанного отскока с 176 модами, проверка закона сохранения и пересчёт диагностик сохранённых серий.
