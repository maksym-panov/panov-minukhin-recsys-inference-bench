# Бенчмарк інференсу рекомендаційної моделі для хмарних платформ

Незалежний від хмарної платформи бенчмарк обслуговування сесійної рекомендаційної моделі. Він містить:

* **фіксоване навантаження**: 210 000 запитів для сканування конкурентності в закритому циклі та 30 001 запит із моментами надсилання для вибухового прогону у відкритому циклі, у звичайному JSON;
* **один контейнерний образ** (модель NISER-проксі та HTTP-сервер на стандартній бібліотеці), що без змін працює на віртуальних машинах, контейнерних сервісах, SageMaker, Vertex AI, Azure ML, а з невеликим варіантом – і на AWS Lambda;
* **клієнт** (`python -m bench`), що програє навантаження на будь-який HTTP(S)-ендпойнт і підтримує AWS SigV4, bearer-токени та заголовки з API-ключем;
* **підсумок**, який однаково для всіх платформ рахує p50/p95/p99 з bootstrap-довірчими інтервалами, пропускну здатність і вартість 1 000 запитів;
* **дашборд** із графіками, аналізом річної вартості та деревом рішень, що рекомендує найдешевшу платформу.

Інструкції з розгортання для AWS, Google Cloud та Azure – у `DEPLOY.md`.

## Вимоги

* Python 3.10 або новіший для клієнта; перевірено на 3.10 (Docker) і 3.13, 3.14, 3.15 (macOS);
* Docker для збирання образу сервера (усередині образу Python 3.12 і PyTorch 2.11 для CPU);
* для хмарних прогонів – CLI та облікові дані платформи, див. `DEPLOY.md`.

Усі команди виконуйте з кореня репозиторію.

## Швидкий старт (локально)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

docker build -f serving/Dockerfile -t recsys-proxy .
docker run -d -p 8080:8080 recsys-proxy

python -m bench check     --target targets/local.json
python -m bench run       --target targets/local.json --mode stationary --levels 1,2,4,8 --requests-per-level 2000
python -m bench run       --target targets/local.json --mode bursty --max-seconds 120
python -m bench summarize
```

## Приклад: AWS SageMaker

Той самий образ як real-time endpoint SageMaker. Потрібні Docker, AWS CLI з обліковими даними та роль виконання SageMaker (`ROLE_ARN`), наприклад із політикою `AmazonSageMakerFullAccess`.

```bash
export AWS_REGION=eu-central-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REPO=$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/recsys-proxy
ROLE_ARN=arn:aws:iam::$ACCOUNT:role/<sagemaker-execution-role>

docker buildx build --platform linux/amd64 --provenance=false -f serving/Dockerfile -t $REPO:1.0 --load .
aws ecr create-repository --repository-name recsys-proxy
aws ecr get-login-password | docker login --username AWS --password-stdin ${REPO%%/*}
docker push $REPO:1.0

aws sagemaker create-model --model-name recsys-proxy \
  --primary-container Image=$REPO:1.0 --execution-role-arn $ROLE_ARN
aws sagemaker create-endpoint-config --endpoint-config-name recsys-proxy-c5xl \
  --production-variants VariantName=main,ModelName=recsys-proxy,InstanceType=ml.c5.xlarge,InitialInstanceCount=1
aws sagemaker create-endpoint --endpoint-name recsys-proxy-c5xl --endpoint-config-name recsys-proxy-c5xl
aws sagemaker wait endpoint-in-service --endpoint-name recsys-proxy-c5xl

export SAGEMAKER_ENDPOINT=recsys-proxy-c5xl
python -m bench check     --target targets/aws-sagemaker.json
python -m bench run       --target targets/aws-sagemaker.json --mode stationary --requests-per-level 2000
python -m bench run       --target targets/aws-sagemaker.json --mode bursty
python -m bench summarize

aws sagemaker delete-endpoint --endpoint-name recsys-proxy-c5xl
aws sagemaker delete-endpoint-config --endpoint-config-name recsys-proxy-c5xl
aws sagemaker delete-model --model-name recsys-proxy
aws ecr delete-repository --repository-name recsys-proxy --force
```

Запити підписуються вашими обліковими даними AWS (SigV4), тож потрібен дозвіл `sagemaker:InvokeEndpoint`. Endpoint тарифікується щогодини, доки його не видалено.

Для інших платформ розгорніть образ за `DEPLOY.md`, візьміть або скопіюйте файл із `targets/`, задайте змінні середовища, на які він посилається (наприклад, `EC2_HOST`), і виконайте ті самі команди `bench`.

## Структура

```
workload/stationary.json   210 000 запитів, по 30 000 на рівні конкурентності 1, 2, 4, 8, 16, 32, 64
workload/bursty.json       30 001 запит із моментами надсилання: база 20 запитів/с, сплески 4× і 8×, 15 хв
workload/profile.json      параметри навантаження (рівні, фази, інтенсивності, seed)
generate_workload.py       необов'язковий: скрипт, яким створено workload/; для запуску бенчмарку не потрібен
bench/                     клієнт бенчмарку: check, run, summarize, report
targets/                   приклади описів цілей для локального запуску, AWS, Google Cloud і Azure
serving/                   HTTP-сервер, обробник моделі, Dockerfile, Dockerfile.lambda
model/                     визначення моделі, детермінований скрипт експорту, model.pt
DEPLOY.md                  кроки розгортання для кожної платформи
```

## Формат навантаження

Навантаження фіксоване: `workload/stationary.json` і `workload/bursty.json` входять до репозиторію, і `python -m bench run` надсилає саме ці запити в порядку, заданому у файлі. Під час прогону нічого не генерується і не перемішується.

Обидва файли – JSON-масиви, по одному запиту на рядок. Кожен запит містить одну сесію користувача (розмір батча 1) у полі `session`: ідентифікатори товарів, які користувач щойно переглянув, 4–24 ідентифікатори з каталогу на 10 000 позицій (ідентифікатори 1–10 000; 0 – доповнення). Модель повертає 20 товарів, які варто порекомендувати далі.

```json
{"request_id":"s04-00017","concurrency":4,"order":17,"worker":1,"worker_seq":4,"session":[812,77,...]}
{"request_id":"b-00017","order":17,"t_send_s":0.912345,"phase":"base1","session":[...]}
```

* **Стаціонарне.** `worker` і `worker_seq` задають потік кожного з `concurrency` клієнтів у закритому циклі: клієнт надсилає наступний запит, щойно отримав відповідь на попередній. `order = worker_seq × concurrency + worker`.
* **Вибухове.** `t_send_s` – номінальний момент надсилання від початку прогону; запити надсилаються в ці моменти незалежно від відповідей (відкритий цикл). `phase` – `base1`, `spike4x`, `base2`, `spike8x` або `base3`.

Модель отримує `{"sessions": [session]}` і повертає топ-20 товарів та `elapsed_ms` – час обчислення моделі на сервері.

## Модель

`model/niser_proxy.py` відтворює обчислювальний профіль NISER: вбудовування товарів (10 001 × 128), позиційні вбудовування, один Transformer-блок (4 голови, FFN 512), L2-нормалізований вектор сесії, оцінений за всім каталогом, топ-20. Разом 1 482 496 параметрів із випадковими вагами (seed 0). `model/export_model.py` щоразу дає той самий `model.pt`. Сервер доповнює сесії нулями зліва до 32 позицій, тож кожен запит обробляється на тензорі `1 × 32`, і обчислювальна вартість не залежить від вмісту сесії. Модель призначена для вимірювання затримки й вартості обслуговування, а не якості рекомендацій.

## Результати

`python -m bench run` записує `results/<назва цілі>/stationary.csv`, `bursty.csv` і `meta.json`:

| стовпець | зміст |
|---|---|
| experiment | `stationary` або `bursty` |
| concurrency | рівень конкурентності стаціонарного прогону |
| phase | фаза вибухового прогону |
| request_id | ідентифікатор із навантаження |
| t_send_s | момент надсилання, секунди від початку рівня або прогону |
| rtt_ms | час «запит–відповідь», виміряний клієнтом |
| server_ms | час обчислення моделі, повідомлений сервером |
| status | HTTP-статус, 0 для помилок з'єднання |
| ok | 1, якщо статус 2xx і відповідь містить час обчислення |
| error | перші 200 символів помилки, якщо вона є |

`meta.json` фіксує ціль без секретів, середовище клієнта, SHA-256 файлу навантаження, кількість прогрівальних запитів і тривалість кожного рівня. Прогрівальні запити (`--warmup`, за замовчуванням 50) надсилаються до вимірювань і не записуються.

`python -m bench summarize` записує `results/summary_stationary.csv`, `summary_bursty.csv` і `summary.md`. Метрики:
* перцентилі `rtt_ms` за успішними запитами;
* 95-відсотковий довірчий інтервал p95 за 1 000 bootstrap-вибірками, seed 123;
* пропускна здатність `rps = concurrency × 1000 / середній rtt_ms`, а також `rps_measured` – кількість успішних запитів, поділена на фактичну тривалість;
* вартість 1 000 запитів:
  * для цілей `per_hour` – погодинна ціна, розподілена на `rps`;
  * для цілей `per_request` – `usd_per_request + usd_per_second × оплачувана тривалість`.

## Дашборд

```bash
pip install -r requirements-report.txt
python -m bench report
```

`python -m bench report` читає всі прогони в `results/` і записує `results/report/dashboard.html` – одну самодостатню сторінку, а також графіки у форматі PNG:
* таблиці: продуктивність і вартість за конкурентності 8 (`--ref-concurrency`), зростання затримки від найнижчого до найвищого рівня, p95 за фазами вибухового навантаження;
* графіки: затримка p50, p95 і p99, пропускна здатність і вартість 1 000 запитів залежно від конкурентності; час «запит–відповідь» упродовж вибухового прогону;
* річна вартість: таблиця для 1, 2, 5 і 10 млн запитів на добу, криві вартості залежно від добового обсягу, обсяги беззбитковості між постійними цілями та цілями з оплатою за запит, розподіл Monte Carlo за невизначеного добового обсягу (`--mc-median`, `--mc-sigma`);
* дерево рішень, що рекомендує найдешевшу ціль для заданого добового обсягу, бюджету затримки p95 і співвідношення пікового та середнього трафіку, або показує, що в бюджет не вкладається жодна ціль (`--budget-range`, `--volume-range`); дерево також записується текстом у `decision_tree.txt`.

Вартість і рекомендації враховують лише цілі з ціною у файлі цілі. Постійній цілі потрібно стільки інстансів, скільки вимагає піковий трафік: `ceil(пікові запити/с ÷ максимальні виміряні запити/с)`, де пікові запити/с = добовий обсяг ÷ 86 400 × `--peak-factor` (за замовчуванням 2). Рівні, на яких успішних запитів менше 99%, не враховуються. Сторінка перелічує всі припущення, які використовує.

## Зіставність результатів

* Запускайте клієнт у тому самому регіоні, що й ендпойнт, і на машині, яка не є вузьким місцем. Якщо `rps_measured` помітно менший за `rps`, пропускну здатність обмежують клієнт або мережа.
* Разом із результатами вказуйте тип інстансу, регіон, дату та джерело тарифів. Ціни в `targets/aws-*.json` – тарифи on-demand для eu-central-1 станом на 2026 р. Цілі Google Cloud та Azure мають `usd_per_hour: null`; заповніть їх для свого регіону.
* Керовані serverless-платформи мають квоти конкурентності; зменште `--levels`, якщо ваш акаунт не дозволяє 64.

## Що таке generate_workload.py

**Для запуску бенчмарку він не потрібен.** Це скрипт, яким створено файли в `workload/`; він лежить у репозиторії, щоб будь-хто міг побачити, як отримано навантаження, і перевірити його.

Сесії у файлах синтетичні: під час створення файлів скрипт вибрав випадково довжини сесій та ідентифікатори товарів, а для вибухового навантаження – моменти надсилання як пуассонівський потік. Генератори випадкових чисел мають фіксовані seed:
* `random.Random(42 + concurrency)` для кожного стаціонарного рівня, з похідним генератором для кожного воркера;
* `random.Random(2024)` для вибухового навантаження.

Тому `python generate_workload.py` записує ті самі файли байт у байт, і так можна перевірити, що `workload/` не змінювали.

Скрипт також створює **інші** навантаження, в окрему папку:

```bash
python generate_workload.py --out workload_small --requests-per-level 2000 --base-rps 1
```

* `--requests-per-level` – запитів на стаціонарний рівень замість 30 000;
* `--base-rps` – базова інтенсивність вибухового навантаження замість 20 запитів/с, наприклад для акаунтів із низькими квотами serverless.

Для коротшого прогону нове навантаження не потрібне: `bench run` може взяти початок наявних файлів:
* `--requests-per-level N` – перші N запитів кожного стаціонарного рівня;
* `--max-seconds S` – перші S секунд вибухового розкладу.

Разом із результатами вказуйте, яке навантаження і яку його частину ви використали.

## Ліцензія

* Код, визначення моделі, ваги моделі, документація та файли цілей – MIT, див. `LICENSE`.
* Дані навантаження в `workload/` – CC BY 4.0, див. `LICENSE-DATA`.

## Цитування

Метадані для цитування – у `CITATION.cff` (GitHub показує їх як «Cite this repository») і `.zenodo.json`. Якщо ви використовуєте бенчмарк, посилайтеся на цей репозиторій; модель побудована за архітектурою NISER:

> Gupta P., Garg D., Malhotra P., Vig L., Shroff G. NISER: Normalized Item and Session Representations to Handle Popularity Bias. 1st International Workshop on Graph Representation Learning and its Applications (GRLA), CIKM 2019. arXiv:1909.04276. https://doi.org/10.48550/arXiv.1909.04276
