# Интеллектуальный консультант в области защиты информации

Прототип локального RAG-консультанта по нормативным документам и внутренним
документам организации. Разработан в рамках выпускной квалификационной работы
по специальности 10.05.01 «Компьютерная безопасность».

Репозиторий: <https://github.com/Wizard-leonid/diploma-project>

Система отвечает на вопросы по-русски, ссылается на документ и фрагмент,
учитывает утратившие силу нормы и работает без передачи данных во внешние
сервисы.

## Что умеет

- Отвечает по локальной базе нормативных документов и внутренних документов
  организации.
- Показывает источники и раскрывает фрагмент, на котором основан ответ.
- Поддерживает три механизма поиска: векторный, по реквизитам документа и
  лексический BM25; выдача объединяется через RRF и переранжируется
  кросс-кодировщиком.
- Работает с утратившими силу документами: хранит статус, причину и документ
  замену, показывает их в интерфейсе и передаёт модели.
- Загружает внутренние документы через веб-интерфейс, ведёт реестр и
  показывает статус индексации.
- Поддерживает строгий режим (ответ только по найденным фрагментам) и
  стандартный режим (фрагменты плюс общие знания модели).
- Ведёт журнал вопросов, ответов и источников по сессиям в `logs/`.

## Архитектура

```
Сайты регуляторов -> Go-парсеры -> legal_docs + metadata.json/outdated.json
                                        |
                              ingest.py: извлечение текста, OCR,
                              чанкинг, эмбеддинги BGE-M3
                                        |
                                   ChromaDB
                                        |
Вопрос -> Streamlit -> переформулировка -> гибридный поиск -> реранкер
       -> LLM (Qwen4 через Strata или GGUF через llama.cpp) -> ответ + источники
```

Внутренние документы проходят отдельный путь: загрузка через интерфейс,
заполнение метаданных, реестр, затем `ingest.py` индексирует их в ту же
ChromaDB. Журнал взаимодействий хранится в `logs/`.

Основные компоненты:

| Компонент | Назначение |
|---|---|
| `app.py` | Интерфейс Streamlit, поиск, генерация, источники, журнал |
| `🛡_Консультант.py` | Точная копия `app.py`; её запускает Docker |
| `ingest.py` | Извлечение текста, OCR, чанкинг, векторизация, манифест |
| `internal_docs.py` | Реестр и загрузка внутренних документов |
| `normalize_texts.py` | Нормализация артефактов OCR в кэше текстов |
| `docs_parser/` | Go-парсеры ФСТЭК, ГОСТ, дополнительных источников и `run-all` |
| `pages/` | Страницы «Документы», «Логи», «Внутренние документы» |
| `eval/` | Локальные скрипты оценки качества (в репозиторий не входят) |
| `docker/` | Dockerfile, compose-файлы и entrypoint контейнера |
| `chroma_db_legal_advanced/` | Векторная база ChromaDB и манифест индексации |

Стек: Python 3.11, Streamlit, ChromaDB, LangChain, Sentence Transformers,
PyMuPDF, Tesseract, Go для парсеров. Генерация: Qwen4-35B-A3B Compact через
Strata; альтернативно любая GGUF-модель через `llama-server`. Эмбеддинги:
`BAAI/bge-m3`; переранжирование: `BAAI/bge-reranker-v2-m3`.

## Требования

### Аппаратное обеспечение

| Компонент | Рекомендуемый минимум | Проверено и пояснения |
|---|---|---|
| Видеокарта | NVIDIA, 16 ГБ видеопамяти | RTX 5070 Ti 16 ГБ, драйвер 620.85. Qwen4-35B-A3B Compact занимает около 13 ГБ видеопамяти при контексте 32k. Для 12 ГБ и меньше Qwen4 не подходит; для Qwythos-9B Q8 достаточно 8-12 ГБ |
| Оперативная память | 32 ГБ | На тестовой машине 48 ГБ. PLE-таблица Qwen4 занимает 20,3 ГиБ и при нехватке памяти читается с диска. 16 ГБ хватит только для экспериментов с Qwythos; при 32 ГБ уже рабочий вариант, 48-64 ГБ комфортнее |
| Процессор | 8 ядер, 16 потоков, AVX2 | AMD Ryzen 7 7800X3D (8 ядер, 16 потоков). Для CPU-режима желательно 16 потоков |
| Диск | 64 ГБ свободно, SSD/NVMe | Модель Qwen4: около 34 ГБ; Docker-образ: около 12 ГБ; кэш Hugging Face: около 6,5 ГБ; база и документы: около 0,4 ГБ. Без Docker достаточно около 50 ГБ. Для варианта только с Qwythos: 25-30 ГБ. NVMe желателен: PLE-таблица читается с диска |
| ОС | Linux x86_64 | Проверено на Linux. Для GPU нужны драйвер NVIDIA и CUDA, поддерживаемые Strata или сборкой llama.cpp |

Без видеокарты система тоже работает, но медленно. Подробности и замеры ниже.

### Программное обеспечение

- Python 3.11 (в Docker используется `python:3.11-slim`).
- Системные пакеты для OCR и PDF: `tesseract-ocr`, `tesseract-ocr-rus`,
  `poppler-utils`, `libgl1`, `libglib2.0-0` (в Docker ставятся в образ).
- Python-зависимости закреплены в `requirements.txt`; версии сверены с
  тестовым окружением (`uv pip check` без конфликтов). Для GPU-режима
  PyTorch ставится с CUDA из `requirements.txt`, драйвер NVIDIA
  ставится отдельно.
- Docker и Docker Compose (необязательно; основной способ поставки, но запуск на хосте тоже описан).
- Go 1.27+ нужен только для пересборки парсеров. Готовые бинарники уже лежат
  в `docs_parser/`.
- Доступ в интернет нужен только на этапе подготовки: установка зависимостей,
  скачивание моделей, сбор документов парсерами. Сама система работает
  локально (см. раздел «Закрытый контур»).

### Модели

| Назначение | Модель | Где взять | Объём и примечание |
|---|---|---|---|
| Генерация | Qwen4-35B-A3B Compact, Q4 | Пак Strata `qwen4-35b-a3b-compact`; установщик или каталог моделей Strata | Около 11,5 ГБ `Qwen4-35B-A3B-Compact.strata` + 21,8 ГБ `Qwen4-35B-A3B-PLE-Q8_0.gguf`, плюс MTP и Vision. В репозиторий не входит |
| Генерация без GPU | Qwythos-9B-v2, Q8 | <https://huggingface.co/empero-ai/Qwythos-9B-v2-GGUF> | Около 9,2 ГБ; проверялась в llama.cpp, в том числе на CPU |
| Эмбеддинги | `BAAI/bge-m3` | <https://huggingface.co/BAAI/bge-m3> | Кэш после загрузки около 4,3 ГБ |
| Переранжирование | `BAAI/bge-reranker-v2-m3` | <https://huggingface.co/BAAI/bge-reranker-v2-m3> | Кэш около 2,2 ГБ |
| OCR (EasyOCR) | EasyOCR ru: CRAFT + cyrillic_g2 | Скачивается EasyOCR при первом запуске | Около 94 МБ в `~/.EasyOCR/model`; нужен при индексации, даже если выбран Tesseract |

Qwen4-35B-A3B Compact не скачивается приложением и не входит в Docker-образ.
Её нужно установить через Strata заранее. В тестовой среде пак установлен как
`qwen4-35b-a3b-compact`; ориентир для установки:

```bash
strata install --family qwen4-35b-a3b --model Compact --yes
```

Флаги установщика зависят от версии Strata, поэтому при отличии используйте
мастер установки. Для работы приложения нужны файлы из
`~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/` и
`~/.local/share/strata/Strata-data/packs/qwen4-35b-a3b-compact/`.

PLE-таблица Qwen4 (`Qwen4-35B-A3B-PLE-Q8_0.gguf`, 21 ГБ, 160 003 086 строк)
целиком в RAM или VRAM не загружается. Это n-граммовая таблица, которую
модель читает рядом с весами: движок берёт из файла только нужные строки,
а ОС кэширует затронутые страницы и может их вытеснять. Поэтому в рабочем
процессе около 6 ГБ RAM, а не 20+ ГБ. `--ple q4` (11,5 ГБ) можно выбрать
вместо q8, если мало памяти или диска; q8 точнее и включается сам, когда
RAM хватает. Закрепить таблицу в RAM можно через `mlock` (`ulimit -l
unlimited` или `LimitMEMLOCK=infinity` в systemd), это ускоряет декод до 6%;
на тестовой машине лимит был нулевой, и таблица читалась из файла с
кэшированием ОС.

Модели BGE загружаются автоматически при первом запуске `ingest.py` или
интерфейса. Если модели уже лежат в кэше Hugging Face, повторное скачивание
не требуется.

## Развёртывание на хосте (без Docker)

### 1. Код и окружение

```bash
git clone https://github.com/Wizard-leonid/diploma-project.git
cd diploma-project

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Системные пакеты (Debian/Ubuntu):

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-rus poppler-utils \
    libgl1 libglib2.0-0
```

### 2. Сервер модели

Вариант с Qwen4 и Strata (рекомендуемый):

```bash
export PATH="$HOME/.local/bin:$PATH"
strata launch --model compact --family qwen4-35b-a3b \
    --context 32k --vision off --tune skip \
    --access local --port 8080 --thinking off --no-tui --yes
```

Проверка:

```bash
curl -s http://127.0.0.1:8080/v1/models
```

Контекст именно 32k. С 128k модель занимает всю видеопамять, и запросы
падают с ошибкой `gdn_chunk: workspace alloc failed`. Остановить сервер:
`strata launch --stop`.

Вариант с llama.cpp и GGUF (например, Qwythos-9B-v2 Q8):

```bash
llama-server --model /путь/Qwythos-9B-v2-Q8_0.gguf \
    --n-gpu-layers 99 --ctx-size 16384 \
    --host 127.0.0.1 --port 8080 --chat-template chatml
```

Для запуска только на процессоре используйте `--n-gpu-layers 0`.

### 3. База знаний

В репозитории нет `chroma_db_legal_advanced/` и `legal_docs/`: они исключены
в `.gitignore`. Если вы получили готовую базу вместе с проектом, этот шаг
можно пропустить. Если базы нет, её нужно перенести или собрать, см. раздел
«База знаний».

### 4. Запуск интерфейса

```bash
export LLM_BASE_URL="http://127.0.0.1:8080/v1"
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
streamlit run app.py --server.port 8501
```

Открыть <http://127.0.0.1:8501>. Для доступа с других машин добавьте
`--server.address 0.0.0.0`, но помните, что аутентификации в системе нет.
Проверка готовности: `curl -fsS http://127.0.0.1:8501/_stcore/health`.

Docker запускает `🛡_Консультант.py`. Это точная копия `app.py`, нужна
для красивого отображения в интерфейсе.

### 5. Постоянная работа на хосте

Для эксплуатации без Docker удобно завести отдельного пользователя (в
примере `consultant`) и каталог `/opt/ib-project`, а запуск оформить
systemd-юнитами. Модель и интерфейс могут работать от одного пользователя.

Скопируйте проект в `/opt/ib-project` и создайте `.env` из примера:

```bash
sudo useradd -r -m -d /home/consultant -s /usr/sbin/nologin consultant
sudo cp -a . /opt/ib-project
sudo cp -a /opt/ib-project/.env.example /opt/ib-project/.env
sudo chown -R consultant:consultant /opt/ib-project
sudo chmod 600 /opt/ib-project/.env
```

Для запуска на хосте приложение читает `LLM_BASE_URL` (например,
`http://127.0.0.1:8080/v1`). Переменные `LLM_HOST` и `LLM_PORT` нужны
только Docker: из них compose собирает `LLM_BASE_URL`. Если модель стоит на
другой машине, обновите `LLM_BASE_URL` для хоста и `LLM_HOST`/`LLM_PORT`
для compose.

Запись нужна каталогам `legal_docs/`, `docs_parser/`, `chroma_db_legal_advanced/`,
`markdown_cache/`, `internal_incoming/`, `logs/`. Если сервер модели и
индексация запускаются с GPU, пользователь должен иметь доступ к
видеокарте (`video` в группах) и драйверу NVIDIA; для `llama-server` это
обычный системный драйвер, для PyTorch ставятся CUDA из
`requirements.txt`.

Юнит для интерфейса (`/etc/systemd/system/ib-consultant.service`):

```ini
[Unit]
Description=IB Consultant (Streamlit)
After=network-online.target
Wants=network-online.target

[Service]
User=consultant
Group=consultant
WorkingDirectory=/opt/ib-project
EnvironmentFile=/opt/ib-project/.env
Environment=STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
ExecStart=/opt/ib-project/.venv/bin/streamlit run app.py \
    --server.address=127.0.0.1 --server.port=8501 --server.headless=true
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

`EnvironmentFile` читает `.env` с `LLM_BASE_URL`, `ANSWER_MAX_TOKENS` и
другими переменными; приложение дополнительно подхватывает `.env` через
`load_dotenv()`. Для `strata launch` или `llama-server` можно сделать
аналогичный unit, либо запускать сервер модели вручную под тем же
пользователем. Пример для `llama-server`:

```ini
[Unit]
Description=llama.cpp server (Qwythos-9B Q8)
After=network-online.target

[Service]
User=consultant
Group=consultant
SupplementaryGroups=video
WorkingDirectory=/opt/ib-project
ExecStart=/opt/ib-project/llama-server --model /opt/models/Qwythos-9B-v2-Q8_0.gguf \
    --n-gpu-layers 99 --ctx-size 16384 --host 127.0.0.1 --port 8080 \
    --chat-template chatml
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Для Qwen4 через Strata команда запуска та же, что в разделе 2; следите,
чтобы `HOME` и `PATH` пользователя `consultant` содержали
`~/.local/bin/strata`, и что модель установлена для этого пользователя.

Включение и проверка:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now ib-consultant.service
systemctl status ib-consultant.service
curl -fsS http://127.0.0.1:8501/_stcore/health
```

Интерфейс слушает `127.0.0.1:8501`. Наружу его лучше выставлять через
nginx/Caddy с TLS и аутентификацией, поскольку собственной авторизации у
системы нет. Для Streamlit нужен проброс WebSocket, например:

```nginx
location / {
    proxy_pass http://127.0.0.1:8501;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
}
```

Если сеть доверенная и прокси нет, можно слушать `0.0.0.0:8501`, но
помните, что загрузка, удаление внутренних документов и журналы будут
доступны любому в сети.

Индексация от пользователя `consultant` (сервер LLM на время индексации
лучше остановить, чтобы освободить видеопамять):

```bash
sudo -u consultant env INGEST_YES=1 /opt/ib-project/.venv/bin/python \
    /opt/ib-project/ingest.py
# либо полный онлайн-цикл с парсерами:
sudo -u consultant env INGEST_YES=1 \
    PYTHON_BIN=/opt/ib-project/.venv/bin/python \
    /opt/ib-project/docs_parser/run-all
sudo systemctl restart ib-consultant.service
```

После переиндексации перезапускайте интерфейс: приложение держит
открытую ChromaDB и до перезапуска продолжает читать прежнюю базу.
`ingest.py` пишет новую базу в `chroma_db_legal_advanced.building` и
заменяет старую только после успеха, поэтому при ошибке рабочая база
остаётся на месте.

Обновление на хосте:

```bash
cd /opt/ib-project
git pull
sudo -u consultant .venv/bin/pip install -r requirements.txt
sudo systemctl restart ib-consultant.service
```

## База знаний

### Что где лежит

| Путь | Назначение |
|---|---|
| `legal_docs/` | Исходные документы (PDF, MD) и папка для внутренних документов |
| `docs_parser/metadata.json` | Реестр документов: названия, издатель, тип, номер, дата, статус |
| `docs_parser/outdated.json` | Перечень утративших силу документов и замен |
| `docs_parser/navigator.md` | Исходный справочник-навигатор; при сборке копируется в `legal_docs/navigator.md` и входит в базу как документ `navigator` |
| `chroma_db_legal_advanced/` | Коллекция ChromaDB `langchain` и `indexed_manifest.json` |
| `markdown_cache/` | Кэш извлечённого текста и хешей; ускоряет повторную индексацию |
| `markdown_cache_original/` | Локальные резервные копии текстов (в git не входят) |
| `internal_incoming/` | Промежуточная папка для загруженных, но ещё не оформленных файлов (локально, в git не входит) |
| `logs/` | Журналы сессий в JSON |

Текущая база: 336 документов, 6 064 фрагмента, около 230 МБ. В том числе
335 открытых документов и 1 внутренний (тестовый `policy romashka`). В базе
есть тестовый внутренний документ; перед реальной эксплуатацией его можно
удалить через страницу «Внутренние документы» и переиндексировать базу.

`docs_parser/metadata.json` генерируется парсерами и не хранится в git; в
архиве с данными он передаётся вместе с `legal_docs/`. В
`docs_parser/outdated.json` четыре записи: `fstek-order-17` и
`rkn-order-996` есть в базе, `fstek-order-133` и `fstek-order-134` в базе
отсутствуют.

### Сборка и индексация

`docs_parser/run-all` выполняет полный цикл: парсеры ФСТЭК, ГОСТ и
дополнительных источников, затем `ingest.py`. Последний шаг уже встроен в
`run-all`, второй раз запускать `ingest.py` после него не нужно.

`docs_parser/metadata.json` не хранится в git: его создают парсеры, а при
переносе готового архива он копируется вместе с `legal_docs/`. Если в
рабочей копии остался старый реестр от прежней загрузки, а документов нет,
на время чистой сборки его нужно убрать (см. ниже).

Полная сборка требует интернета (сайты регуляторов) и видеокарты для
индексации. Если на одной машине с моделью запущен сервер LLM, он занимает
видеопамять. Тогда эмбеддинги уйдут на процессор, и индексация может занять
десятки минут. На время индексации сервер модели лучше остановить.

```bash
source .venv/bin/activate
INGEST_YES=1 ./docs_parser/run-all
```

Если документы уже собраны и нужно только пересобрать векторную базу:

```bash
source .venv/bin/activate
INGEST_YES=1 python ingest.py
```

`ingest.py` собирает новую базу во временном каталоге
`chroma_db_legal_advanced.building`, а старую заменяет только после
успешного завершения. Если сборка упала, прежняя база остаётся на месте.
Перед запуском должны существовать `legal_docs/` и
`docs_parser/metadata.json`: без них скрипт остановится до начала сборки.
`INGEST_YES=1` отключает только запрос подтверждения; при запуске из
интерактивного терминала можно подтвердить вручную.

Во время индексации:

- сканы распознаются Tesseract, 300 dpi, русский язык; при необходимости
  движок меняется переменной `OCR_ENGINE=easyocr` (быстрее, но хуже с
  числами и таблицами), `OCR_DPI=400` повышает разрешение;
- эмбеддинги считаются BGE-M3: на GPU, если свободно не меньше 5 ГБ, иначе
  на CPU;
- в конце печатается число обработанных файлов и чанков, создаётся
  `chroma_db_legal_advanced/indexed_manifest.json`.

Ориентиры по времени на тестовой машине: полная сборка с распознаванием
сканов около 15 минут плюс до 40 минут на OCR; повторная индексация по
готовому кэшу около 4 минут. На процессоре пересборка не уложилась в 45 минут.

Если текст после OCR искажён, можно сначала почистить кэш:

```bash
python normalize_texts.py --dry-run   # посмотреть примеры
python normalize_texts.py             # применить, оригиналы в markdown_cache_original
INGEST_YES=1 python ingest.py
```

Парсеры при необходимости пересобираются из Go-исходников:

```bash
cd docs_parser
go build -o fstec-parser fstec_parser.go
go build -o gost-parser gost_parser.go
go build -o extra-parser extra_parser.go
go build -o run-all run_all.go
cd ..
```

### Сборка базы на другом ПК

Есть два пути. Первый быстрее и не требует доступа к сайтам регуляторов,
второй собирает всё с нуля.

**Путь 1. Перенести документы и пересобрать базу на другом ПК.**

Скопируйте с рабочей машины:

- `legal_docs/`;
- `docs_parser/metadata.json` и `docs_parser/outdated.json`;
- `markdown_cache/` (необязательно, но сильно ускоряет пересборку);
- `internal_incoming/` (если там есть ожидающие файлы);

На другом ПК с интернетом и видеокартой:

```bash
source .venv/bin/activate
# сервер LLM на время индексации лучше не запускать
INGEST_YES=1 python ingest.py
```

После сборки забирайте `chroma_db_legal_advanced/` целиком (вместе с
`indexed_manifest.json`). Если интернета на этом ПК нет, заранее перенесите
кэш Hugging Face и запускайте с `HF_HUB_OFFLINE=1` и `TRANSFORMERS_OFFLINE=1`
(см. «Закрытый контур»).

**Путь 2. Собрать документы парсерами с нуля.**

В репозитории нет `docs_parser/metadata.json`: парсеры считают документ
скачанным только по записи в реестре, поэтому чистая сборка начинается без
него. Если в рабочей копии остался старый реестр от прежней загрузки, а
`legal_docs/` пуст, временно уберите его:

```bash
mkdir -p legal_docs
mv docs_parser/metadata.json docs_parser/metadata.json.bak
INGEST_YES=1 ./docs_parser/run-all
```

Нужен доступ к сайтам ФСТЭК России, Росстандарта, правовым порталам и т.д.
Парсеры не проверяют TLS-сертификаты (так сделано в работе из-за
сертификатов госсайтов), это следует учитывать в защищённом контуре.
После сборки `metadata.json` будет создан заново. `navigator.md` в
`legal_docs/` `ingest.py` копирует из `docs_parser/navigator.md` сам, если
готового файла ещё нет. Тестовый внутренний документ в чистую сборку не
попадает, его загружают через интерфейс.

### Перенос базы на другой ПК

Минимальный набор для работы готового приложения без пересборки:

```
chroma_db_legal_advanced/
legal_docs/
docs_parser/metadata.json
docs_parser/outdated.json
markdown_cache/            (необязательно)
internal_incoming/         (если есть ожидающие файлы)
logs/                      (если нужна история)
```

Каталог `docs_parser/` целиком переносить не обязательно, но в Docker он
монтируется целиком, поэтому проще копировать проект вместе с ним.

У внутренних документов поле `local_path` в `metadata.json` абсолютное и
помнит машину, где шёл сбор. Страница «Внутренние документы» ищет файл по
имени в текущем `legal_docs/`, поэтому после переноса проекта или запуска в
Docker предпросмотр и удаление работают без правки реестра. Важно, чтобы
сам файл лежал в `legal_docs/`.

## Развёртывание через Docker

Docker-файлы лежат в `docker/`: `Dockerfile`, `docker-compose.yml`,
`docker-compose.offline.yml`, `docker-compose.gpu.yml`,
`docker-compose.gpu-cdi.yml` и `docker-entrypoint.sh`. Контекст сборки и данные остаются в корне проекта.
`.dockerignore` в корне - симлинк на `docker/Dockerfile.dockerignore`: Docker
читает этот файл только из корня.

Модель генерации в образ не входит и контейнером не скачивается: сервер
модели остаётся на хосте или отдельной машине, приложение обращается к нему
по `LLM_BASE_URL` (в compose он собирается из `LLM_HOST` и `LLM_PORT`). В
тестовой конфигурации сервер модели запущен на той же машине на порту 8080.
Команды ниже выполняются из корня репозитория; чтобы не повторять `-f`,
можно завести алиас: `alias dc='docker compose -f docker/docker-compose.yml'`.

### Запуск

```bash
cp .env.example .env
# при необходимости укажите LLM_HOST и LLM_PORT в .env
docker compose -f docker/docker-compose.yml up -d --build
```

Первая сборка занимает 15-25 минут и требует интернета: скачиваются
зависимости Python и PyTorch. Образ получается около 12 ГБ. Первый запуск
контейнера скачивает модели эмбеддингов и переранжировщика (около 6,5 ГБ)
в том `hf-cache`, дальше они берутся оттуда. Если кэш уже перенесён в этот
том или в каталог `hf-cache`, скачивания не будет.

Проверка:

```bash
docker compose -f docker/docker-compose.yml ps
curl -fsS http://127.0.0.1:8501/_stcore/health
docker compose -f docker/docker-compose.yml logs -f consultant
```

Healthcheck проверяет не только Streamlit, но и сервер модели. Пока модель
не запущена, контейнер будет в состоянии `unhealthy`, даже если интерфейс
открывается и показывает сообщение об ошибке. После запуска сервера модели
подождите один цикл проверки (до 30 секунд).

Интерфейс: <http://127.0.0.1:8501>.

Остановка и обновление:

```bash
docker compose -f docker/docker-compose.yml down
docker compose -f docker/docker-compose.yml up -d --build
```

Данные лежат в bind-монтированиях `../chroma_db_legal_advanced`,
`../legal_docs`, `../docs_parser`, `../markdown_cache`, `../internal_incoming`,
`../logs` относительно `docker/docker-compose.yml`, то есть в корне проекта.
Кэш моделей лежит в именованном томе `hf-cache` (полное имя
`ib-project_hf-cache`; project name закреплён в compose). Команда
`docker compose -f docker/docker-compose.yml down -v` удалит этот том, и
модели придётся скачивать заново. Каталоги должны существовать на хосте до
запуска: `docker compose` не создаёт данные сам. Каталог `internal_docs/` в
контейнер не монтируется: это локальные примеры, они в git не входят.

Модель на другой машине: укажите её адрес в `.env`:

```dotenv
LLM_HOST=10.10.10.20
LLM_PORT=8080
```

и перезапустите `docker compose -f docker/docker-compose.yml up -d`.
Контейнер работает в сети хоста (`network_mode: host`), поэтому видит и
локальный, и удалённый сервер модели. Схема рассчитана на Linux.

### Индексация при Docker-развёртывании

`docker-entrypoint.sh index` запускает `run-all` один раз: парсеры, затем
`ingest.py`. Для онлайн-сборки нужен интернет и смонтированный
`docs_parser/`:

```bash
docker compose -f docker/docker-compose.yml exec consultant \
    ./docker-entrypoint.sh index
```

GPU контейнеру по умолчанию не передаётся. Для индексации на видеокарте
есть надстройка `docker/docker-compose.gpu.yml`; она проверена на тестовой
машине (CachyOS, драйвер 620.85, RTX 5070 Ti): контейнер видит CUDA и
считает тензоры. Запуск отдельным контейнером:

```bash
docker compose -f docker/docker-compose.yml \
    -f docker/docker-compose.gpu.yml run --rm consultant index
```

Надстройка пробрасывает `/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm`,
`/dev/nvidia-uvm-tools`, `libcuda.so.1` и `libnvidia-ptxjitcompiler.so.1` с
хоста; путь к библиотекам на другом дистрибутиве может отличаться
(проверьте `ldconfig -p | grep libcuda.so.1`). Это вариант без установленного
NVIDIA Container Toolkit.

Если NVIDIA Container Toolkit установлен, используйте CDI:

```bash
# CachyOS/Arch; на Debian/Ubuntu пакет nvidia-container-toolkit ставится
# из репозитория NVIDIA
sudo pacman -S nvidia-container-toolkit
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
```

В пакете Arch есть `nvidia-cdi-refresh`: спеку обновляют после смены
драйвера. Проверочный запуск и индексация с CDI:

```bash
docker compose -f docker/docker-compose.yml \
    -f docker/docker-compose.gpu-cdi.yml run --rm consultant index
docker compose -f docker/docker-compose.yml \
    -f docker/docker-compose.gpu-cdi.yml run --rm --no-deps \
    --entrypoint python consultant -c \
    'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

На тестовой машине проверено на Docker 29.10.2, toolkit 1.20.2 и CDI-спеке
0.7.0: контейнер видит RTX 5070 Ti, `torch.cuda.is_available() == True`,
тензоры считаются. Вариант `gpus: all` на Docker 29 без nvidia-runtime
падает с ошибкой «AMD CDI spec not found» (проверено); чтобы он заработал,
нужен `sudo nvidia-ctk runtime configure --runtime=docker` и перезапуск
Docker, этот путь не проверялся. Рабочий проверенный вариант - `devices:
nvidia.com/gpu=all` в `docker-compose.gpu-cdi.yml`.

На время индексации сервер модели лучше остановить: иначе видеопамяти может
не хватить. После сборки перезапустите интерфейс, чтобы он открыл новую базу:
`docker compose -f docker/docker-compose.yml restart consultant`.

Контейнер и хост используют одни и те же каталоги, поэтому после
индексации данные сразу видны контейнеру. Если не хочется возиться с GPU
внутри Docker, индексируйте на хосте:

```bash
docker compose -f docker/docker-compose.yml stop consultant
# при необходимости остановите сервер LLM на время индексации
source .venv/bin/activate
INGEST_YES=1 python ingest.py
# при необходимости запустите сервер LLM снова
docker compose -f docker/docker-compose.yml start consultant
```

## Закрытый контур (без интернета)

Система может работать в сети без выхода в интернет. Заранее, на машине
с интернетом, нужно подготовить четыре вещи: код и базу, образ (если
используется Docker), модели генерации и кэш моделей эмбеддингов.

### 1. Модели генерации

**Qwen4 через Strata.** Скопируйте установленный дистрибутив Strata и его
данные:

- `~/.local/share/strata/` (компоненты движка, `Strata-data/models/`,
  `Strata-data/packs/`, терминал);
- `~/.local/bin/strata`;
- при необходимости: настройки запуска из `~/.local/state/strata/`.

На тестовой машине каталог `~/.local/share/strata` занимает около 34 ГБ.
Модель Qwen4 находится в `Strata-data/models/qwen4-35b-a3b/`, пак
`qwen4-35b-a3b-compact` лежит в `Strata-data/packs/`. При переносе на другого
пользователя пути в конфигурации запуска могут отличаться, поэтому
запускайте `strata launch` на новом месте заново. Обновления Strata
(`strata update`, `strata install`) в закрытом контуре не выполняются.

**Qwythos через llama.cpp.** Если Qwen4 недоступна или нужен режим без
видеокарты, подготовьте бинарник `llama-server` (собранный с нужным
бэкендом) и файл GGUF, например
`Qwythos-9B-v2-Q8_0.gguf` с указанной выше страницы Hugging Face. Запуск:
`llama-server --model ... --n-gpu-layers 0 --ctx-size 16384 ...`.

### 2. Кэш эмбеддингов и переранжировщика

На машине с интернетом:

```bash
export HF_HOME="$PWD/hf-cache"
hf download BAAI/bge-m3
hf download BAAI/bge-reranker-v2-m3
```

Если команда `hf` недоступна, используйте `huggingface-cli download` или
`python -c "from huggingface_hub import snapshot_download; ..."`. Каталог
`hf-cache/hub/` после загрузки занимает около 6,5 ГБ. `HF_TOKEN` для этих
публичных моделей не обязателен; если он нужен, задавайте его в окружении
и не коммитьте `.env`.

Для индексации без интернета, скопируйте также `~/.EasyOCR`
(около 94 МБ). `ingest.py` создаёт EasyOCR `Reader` при каждом запуске, даже
когда OCR работает через Tesseract. Для уже собранной базы эти веса не нужны:
они требуются только при индексации. Но индексация требуется для добавления
внутренних документов.

При запуске без Docker смонтируйте или скопируйте кэш в
`~/.cache/huggingface` и задайте:

```bash
export HF_HOME="$HOME/.cache/huggingface"   # или путь к перенесённому кэшу
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

При запуске в Docker используйте `docker/docker-compose.offline.yml`: он
подменяет именованный том `hf-cache` на bind-монтирование `hf-cache` в корне
проекта и включает офлайн-режим:

```bash
docker compose -f docker/docker-compose.yml \
    -f docker/docker-compose.offline.yml up -d --no-build
```

Права на `hf-cache` в корне проекта должны позволять чтение пользователю
контейнера (UID 1000). Если контейнер не видит кэш, проверьте
`docker compose -f docker/docker-compose.yml logs`.

### 3. База знаний

Скопируйте подготовленный набор из раздела «Перенос базы на другой ПК».
Если база ещё не собрана, соберите её заранее на машине с интернетом
(и желательно с видеокартой), как описано выше, и перенесите
`chroma_db_legal_advanced/`, `legal_docs/`, `docs_parser/metadata.json`,
`docs_parser/outdated.json`, `markdown_cache/` и, при необходимости,
`internal_incoming/`.

### 4. Docker-образ

Если используется Docker, образ нужно собрать на машине с интернетом и
перенести файлом:

```bash
docker compose -f docker/docker-compose.yml build
docker save ib-consultant:1.0 | gzip > ib-consultant-1.0.tar.gz
```

На целевой машине:

```bash
docker load < ib-consultant-1.0.tar.gz
docker compose -f docker/docker-compose.yml \
    -f docker/docker-compose.offline.yml up -d --no-build
```

Образ не содержит базу и `.env`: данные и настройки нужно подготовить на
целевой машине, как описано в шагах 2 и 3. `docker compose` требует `.env`
из-за `env_file`: скопируйте `.env.example` и задайте `LLM_HOST`,
`LLM_PORT`, при необходимости `HF_TOKEN`.

### 5. Проверка закрытого контура

1. Запустите сервер модели (`strata launch ...` или `llama-server ...`) и
   проверьте `curl -s http://127.0.0.1:8080/v1/models`.
2. Запустите приложение (Streamlit или контейнер) и проверьте
   `curl -fsS http://127.0.0.1:8501/_stcore/health`. Для контейнера
   `docker compose -f docker/docker-compose.yml ps` должен показать
   `healthy`; без сервера модели он остаётся `unhealthy`.
3. Откройте интерфейс, убедитесь, что в боковой панели написано «Модели
   загружены», и задайте вопрос по базе; в ответе должны быть источники.
4. При необходимости проверьте, что у процесса нет внешних сетевых
   соединений. Приложение обращается только к `LLM_BASE_URL` и локальной
   ChromaDB; при `HF_HUB_OFFLINE=1` и заполненном кэше обращений к Hugging
   Face нет.

## Работа без видеокарты

Qwen4 через Strata не имеет режима «только процессор»: движок рассчитан на
видеокарту. Проверка работы без ускорителя выполнена на Qwythos-9B-v2 Q8
через llama.cpp с параметром `--n-gpu-layers 0` и 16 потоками CPU.

| Показатель | Видеокарта (Qwythos-9B Q8) | Процессор (16 потоков) |
|---|---|---|
| Скорость генерации | около 128 ток/с | около 4,2 ток/с |
| Время полного ответа | 17-22 с | около 139 с |
| Качество на проверочных вопросах | 54,0 из 100 за набор из 50 вопросов | ответы совпали на проверенных вопросах; полного прогона на CPU не было |
| Индексация базы | около 15 минут с OCR (плюс до 40 минут на сканы); около 4 минут по кэшу | не уложилась в 45 минут, была прервана |

Отсюда практические выводы:

- сервер приложения (Streamlit, поиск, ChromaDB) может работать на обычной
  машине без видеокарты;
- видеокарта нужна там, где работает модель, и там, где выполняется
  индексация;
- для полноценной работы без GPU используйте Qwythos или другую модель
  меньшего размера; Qwen4-35B на CPU не проверялась и будет заметно
  медленнее 9B-модели;
- при CPU-индексации закладывайте часы, поэтому базу лучше собирать на
  машине с ускорителем и переносить готовой.

## Настройки

Для локального запуска переменные обычно задаются в окружении; для Docker
часть из них берётся из `.env`. Файл `.env` в репозиторий не входит.

| Переменная | Где используется | По умолчанию | Назначение |
|---|---|---|---|
| `LLM_BASE_URL` | приложение, `.env` | `http://localhost:8080/v1` | Адрес OpenAI-совместимого сервера модели (для запуска на хосте) |
| `LLM_HOST`, `LLM_PORT` | `docker/docker-compose.yml` | `127.0.0.1`, `8080` | Из них compose собирает `LLM_BASE_URL` |
| `WAIT_FOR_MODEL_SECONDS` | `docker/docker-entrypoint.sh` | `120` | Сколько ждать сервер модели при старте |
| `RERANKER_DEVICE` | приложение | авто (`cuda`, если хватает памяти, иначе `cpu`) | Устройство переранжировщика; в compose по умолчанию `cpu` |
| `RERANKER_MIN_FREE_GB` | приложение | `4` | Сколько видеопамяти должно быть свободно для запуска реранкера на GPU |
| `ANSWER_MAX_TOKENS` | приложение, compose | `1600` | Предел длины ответа модели |
| `LLM_NO_THINK` | приложение, compose | `1` | Отключает режим размышлений у Qwen3/Qwen4 |
| `APP_TIMING` | приложение | `0` | Печатает время этапов в лог |
| `EMBEDDING_DEVICE` | `ingest.py` | авто | Устройство эмбеддингов: `cuda` или `cpu` |
| `EMBEDDING_MIN_FREE_GB` | `ingest.py` | `5` | Минимум свободной видеопамяти для эмбеддингов на GPU |
| `OCR_ENGINE` | `ingest.py` | `tesseract` | Движок OCR: `tesseract` или `easyocr` |
| `OCR_DPI` | `ingest.py` | `300` | Разрешение рендера страниц для OCR |
| `INGEST_YES` | `ingest.py` | не задано | `1` отключает запрос подтверждения пересборки базы |
| `PYTHON_BIN` | `docs_parser/run-all` | `python3` | Интерпретатор для запуска `ingest.py` |
| `HF_TOKEN` | `ingest.py`, приложение | не задано | Токен Hugging Face, если нужен; для публичных BGE не обязателен |
| `HF_HOME` | Hugging Face | `~/.cache/huggingface` | Каталог кэша моделей |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | Hugging Face | не задано | `1` запрещает обращения к сети и использует только кэш |

Пример запуска с замером этапов:

```bash
APP_TIMING=1 streamlit run app.py --server.port 8501
```

В логе появятся строки вида `[timing] генерация: 7.00 с`.

## Обновление и резервные копии

- Код: `git pull`, затем перезапуск Streamlit или `docker compose -f docker/docker-compose.yml up -d --build`.
- База: после изменения документов или настроек парсеров выполните
  `INGEST_YES=1 python ingest.py` (или полный `./docs_parser/run-all`).
  Индексация всегда полная, поэтому перед обновлением сохраните копию
  `chroma_db_legal_advanced/` и `docs_parser/metadata.json`. После
  переиндексации перезапустите интерфейс (Streamlit или контейнер): он
  держит открытую ChromaDB и до перезапуска читает прежнюю базу.
- Модели и кэш Hugging Face менять не нужно при обычном обновлении кода.
- Журналы и реестр внутренних документов лежат в `logs/` и `docs_parser/`;
  при пересоздании контейнера они сохраняются за счёт монтирований.
- При обновлении зависимостей пересоберите окружение или Docker-образ.

## Ограничения и известные особенности

- Нет аутентификации и разграничения доступа: интерфейс доступен любому,
  у кого есть сетевой доступ. Развёртывать только в доверенной сети или за
  отдельным прокси с аутентификацией.
- Индексация всегда полная; инкрементального обновления нет.
- Нет контроля версий документов: хранится текущая редакция.
- Качество ответов зависит от OCR; Tesseract точнее EasyOCR по числам, но
  медленнее. Сканы с плохим качеством могут попадать в базу с искажениями.
- Оценка качества балльная, а не через точность и полноту; для последних
  нужна пофрагментная разметка.
- Строгий режим чаще отказывает на сложных вопросах; стандартный даёт
  больше ответов, но может опираться на общие знания модели.
- Парсеры не проверяют TLS-сертификаты сайтов регуляторов; при изменении
  вёрстки сайтов парсеры могут потребовать обновления.
- Контейнеру GPU по умолчанию не передан. Для индексации на видеокарте
  используйте `docker/docker-compose.gpu.yml` (проверено на тестовой машине)
  или `gpus: all` при установленном NVIDIA Container Toolkit.
- Контейнер работает от UID 1000. Каталоги `./logs`, `./docs_parser`,
  `./legal_docs`, `./internal_incoming` на хосте должны быть доступны этому
  UID на запись, иначе загрузка документов и журнал не сохранятся.

## Структура репозитория

```
.
├── app.py                     # интерфейс Streamlit
├── 🛡_Консультант.py          # та же копия, используется Docker
├── ingest.py                  # извлечение текста, OCR, чанкинг, индексация
├── internal_docs.py           # реестр внутренних документов
├── normalize_texts.py         # нормализация текста после OCR
├── pages/                     # страницы «Документы», «Логи», «Внутренние документы»
├── docs_parser/               # Go-парсеры, run-all, outdated.json, navigator.md
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── docker-compose.offline.yml  # офлайн-запуск с кэшем моделей в hf-cache
│   ├── docker-compose.gpu.yml      # ручной проброс GPU
│   ├── docker-compose.gpu-cdi.yml  # GPU через CDI (NVIDIA Container Toolkit)
│   ├── docker-entrypoint.sh
│   └── Dockerfile.dockerignore
├── .dockerignore -> docker/Dockerfile.dockerignore
├── .gitignore
├── requirements.txt
├── .env.example
├── LICENSE                         # лицензия MIT
└── README.md
```

`legal_docs/`, `chroma_db_legal_advanced/`, `markdown_cache/`, `logs/`,
`internal_incoming/`, `hf-cache/`, `docs_parser/metadata.json` - данные и
результаты сборки; в git не входят.

## Лицензия

Код проекта распространяется по лицензии MIT: полный текст в
[LICENSE](LICENSE). Copyright (c) 2026 Leonid Kazakov.

Сторонние компоненты не перелицензируются и сохраняют свои лицензии.
В частности, `PyMuPDF` в `requirements.txt` распространяется под AGPL-3.0
или по коммерческой лицензии Artifex, Poppler в Docker-образе - под
GPL-2.0, модели Qwen4, Qwythos и BGE имеют собственные условия. Для
коммерческого использования проверьте их отдельно.

## Контакты и ссылки

- Автор: Казаков Леонид Антонович, БФУ им. И. Канта, 2026.
- Репозиторий: <https://github.com/Wizard-leonid/diploma-project>
- Модели BGE: <https://huggingface.co/BAAI/bge-m3>,
  <https://huggingface.co/BAAI/bge-reranker-v2-m3>
- Qwythos-9B-v2 GGUF: <https://huggingface.co/empero-ai/Qwythos-9B-v2-GGUF>
- llama.cpp: <https://github.com/ggml-org/llama.cpp>
