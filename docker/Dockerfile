# Приложение-консультант: интерфейс, поиск, работа с базой знаний.
#
# Сервер языковой модели в этот образ не входит: он требует доступа
# к видеокарте и отдельного рантайма. Сервер запускается на этой же машине
# или на отдельной (см. docker-compose.yml и README).

FROM python:3.11-slim

# Системные пакеты: распознавание сканов и рендер PDF-страниц.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-rus \
        poppler-utils \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Сначала зависимости: слой кэшируется при изменениях только в коде.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Точка входа лежит в docker/; в образ кладём её в корень /app.
COPY docker/docker-entrypoint.sh ./docker-entrypoint.sh
RUN chmod +x ./docker-entrypoint.sh

COPY . .

# Пользователь без прав root. Каталог кэша моделей создаётся заранее
# и передаётся пользователю: иначе при монтировании тома Docker создаёт
# его от root, и загрузка моделей падает с отказом доступа.
RUN useradd -m -u 1000 appuser \
    && mkdir -p /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser/.cache
USER appuser

ENV PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8501/_stcore/health \
        && curl -fsS "${LLM_BASE_URL:-http://127.0.0.1:8080/v1}/models" \
        || exit 1

ENTRYPOINT ["./docker-entrypoint.sh"]
