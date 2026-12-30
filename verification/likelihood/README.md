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

[Научный итог и ограничения](../../docs/E1_V9_RESULTS_RU.md). Расчёты дополнительны к V1–V9: пересчитывают фиксированные точки, **не запускают новые цепи** и не изменяют опубликованные эталоны V9.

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
