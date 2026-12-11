# Видеодемонстрация

https://rutube.ru/video/private/118057ba68c19d0e059ee66d6a9254c1/?p=n_e6fUz3XxPDDbPvjfgXHg

# Диагностика пневмосистемы Scania

Классификатор определяет, связан ли зафиксированный сбой грузовика с пневмосистемой APS. Для мастерской две ошибки имеют разную цену: лишняя проверка стоит 10 условных единиц, а пропущенный отказ — 500. После переобучения решение принимается по стоимости ошибок на отдельном A/B replay.

## Запуск стенда

Нужны Git и Docker Desktop в режиме Linux-контейнеров либо Docker Engine с Compose v2. Python 3.11 и зависимости устанавливаются в venv внутри Docker-образа. Команды запускаются из корня проекта.

```powershell
Copy-Item .env.example .env
New-Item -ItemType Directory -Force runtime | Out-Null
docker compose build airflow
docker compose up -d
docker compose exec -T airflow /opt/aps-venv/bin/python -m maintenance.cli prepare
docker compose exec -T airflow /opt/aps-venv/bin/python -m maintenance.cli bootstrap
```

`prepare` скачивает архив UCI, сверяет SHA-256 и сохраняет окна в `runtime/data/`. При сбое сети можно скопировать [официальный архив](https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip) командой `docker compose cp <архив> airflow:/tmp/aps.zip` и добавить `--archive /tmp/aps.zip` к команде `prepare`. На Linux каталог `runtime/` должен быть доступен для записи пользователю контейнера с UID 50000.

| Сервис | Адрес | Что смотреть |
| --- | --- | --- |
| Airflow | http://localhost:8087 | DAG `scania_aps_retraining`, вкладки Grid, Graph и Logs |
| MLflow | http://localhost:5007 | Эксперименты `Scania APS - PyCaret CV` и `Scania APS - registered candidates`, модель `scania_aps_diagnostics` |
| Flask | http://localhost:8007/health | Состояние сервиса. `GET /schema` показывает формат входа и активную версию |

Логин Airflow — `admin`. Пароль создаётся при первом запуске и хранится в локальном томе.

```powershell
docker compose exec -T airflow cat /opt/airflow/state/standalone_admin_password.txt
```

### Два прогона

В интерфейсе Airflow откройте DAG и нажмите **Trigger DAG**. Сначала укажите `stable` в поле `window` и дождитесь завершения. Выполняется ветка `keep_production`. Затем запустите DAG с `current` и проверьте задачи от `train_candidate` до `apply_decision`. В демонстрационной конфигурации расписание отключено, чтобы сохранить порядок показов. Для ежедневной проверки задайте `APS_DAILY_SCHEDULE=true` в `.env` и выполните `docker compose up -d airflow`. Суточный прогон использует `current` в 06:00 UTC.

Те же запуски из PowerShell. Дождитесь завершения первого перед вторым.

```powershell
'{"window":"stable"}' | docker compose exec -T airflow python -c 'import json,sys; from airflow.api.common.trigger_dag import trigger_dag; trigger_dag(sys.argv[1],run_id=sys.argv[2],conf=json.load(sys.stdin))' scania_aps_retraining stable-demo
'{"window":"current"}' | docker compose exec -T airflow python -c 'import json,sys; from airflow.api.common.trigger_dag import trigger_dag; trigger_dag(sys.argv[1],run_id=sys.argv[2],conf=json.load(sys.stdin))' scania_aps_retraining current-demo
```

Результаты каждого прогона лежат в отдельной папке `runtime/runs/`. После успешного A/B эталон соответствует новой Production-версии. Для воспроизведения обоих исходов с исходной версией можно поднять отдельный Compose-проект с собственными портами и каталогом `APS_RUNTIME_DIR`.

## Поток данных

```mermaid
flowchart LR
    W["CSV рабочего окна"] --> S["Airflow FileSensor"]
    R["Эталон Production"] --> P["PSI"]
    S --> P
    P -->|"PSI ≤ 0.20"| K["Сохранить Production"]
    P -->|"PSI > 0.20 · новое окно"| T["PyCaret AutoML"]
    T --> V["Проверка ROC-AUC и recall"]
    V -->|"Пороги достигнуты"| M["MLflow Staging"]
    M --> F["Flask A/B"]
    E["Отдельный тест UCI"] --> F
    F --> L["SQLite · прогнозы и метки"]
    L --> D["A/B отчёт и решение"]
    D -->|"Все критерии выполнены"| N["Новая Production"]
```

- **Окна.** Историческую когорту смещаем в сторону меньших значений анонимного признака `aa_000`. Стабильное окно берётся из той же когорты. Текущее окно состоит из других записей официального train. Официальный test UCI используется только в replay. Значения телеметрии и метки сохранены.
- **PSI.** Для шести признаков сравниваются доли записей в квантильных корзинах эталона. Пропуски получают отдельную корзину. Триггер срабатывает на максимальном PSI при строгом превышении порога. Обработанное окно для той же Production-версии повторно не запускает обучение.
- **AutoML.** Шесть алгоритмов сравниваются по ROC-AUC на трёх стратифицированных фолдах. Отдельная калибровочная выборка задаёт порог решения по стоимости ошибок, а валидационная выборка проверяет кандидата перед Staging.
- **Registry.** MLflow хранит параметры, метрики, модель с предобработкой и контрольные суммы данных и исходников. Версия 2.x сохраняет стадии из задания. После успешного A/B предыдущая Production-версия переходит в Archived.

## Flask API

Прогноз принимает `subject_id`, необязательный `request_id` и объект `features` со всеми полями из `GET /schema`. Пропуск передаётся как `null`. При передаче `experiment_id` используется закреплённая пара версий A/B, по умолчанию запрос обслуживает текущая Production.

```powershell
$api = 'http://localhost:8007'
$record = Import-Csv runtime/data/replay.csv | Select-Object -First 1
$features = @{}
foreach ($name in (Invoke-RestMethod "$api/schema").features) {
    $value = $record.$name
    $features[$name] = if ($value -eq '') { $null } else { [double]$value }
}
$payload = @{subject_id='example-01'; features=$features} | ConvertTo-Json -Depth 4
Invoke-RestMethod "$api/predict" -Method Post -ContentType 'application/json' -Body $payload
```

| Метод и путь | Назначение |
| --- | --- |
| `PUT /experiments/<id>` | Открыть эксперимент для текущей пары `version_a` (Production) и `version_b` (Staging). Версии передаются строками, `share_b` целым числом |
| `PATCH /experiments/<id>` | Изменить `{"share_b":30}` для новых субъектов. Существующие назначения сохраняются |
| `POST /predict/batch` | Передать `experiment_id` и до 128 объектов прогноза в массиве `items` |
| `POST /outcomes` | Добавить фактическую метку `actual` (0 или 1) по `request_id` в массиве `items` |
| `GET /experiments/<id>` | Показать закреплённые версии, распределение и число меток |
| `POST /experiments/<id>/close` | Закрыть приём новых прогнозов. Точный повтор запроса возвращает сохранённый результат |
| `GET /experiments/<id>/results` | Получить записи с прогнозами и подтверждёнными метками для расчёта метрик |

Журнал SQLite сохраняет группу, версию, входные признаки, положительную вероятность, предсказание и время. Airflow replay передаёт фактические метки отдельным запросом после прогноза. Прогон для решения использует фиксированный split 50/50. Управление процентом показывается отдельным экспериментом.

## Результаты и защита

- [Отчёт прогона](reports/REPORT.md)
- [Доклад до 5 минут](reports/Scania_APS_Доклад.pptx)
- [Демонстрация работы со скриншотами](reports/Scania_APS_Демонстрация.pptx)

Данные: **APS Failure at Scania Trucks**, Scania CV AB, UCI Machine Learning Repository, 2016. [DOI 10.24432/C51S51](https://doi.org/10.24432/C51S51)

Остановка сервисов: `docker compose down`. Состояние MLflow, Airflow и журнала сохраняется в именованных томах. Сервисы слушают localhost. Production обозначает состояние Registry в рамках ретроспективного испытания.
