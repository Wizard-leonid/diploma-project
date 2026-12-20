#!/bin/sh
# Точка входа контейнера: два режима.
#
#   serve (по умолчанию)  ждёт сервер модели и запускает интерфейс
#   index                 запускает run-all: сбор документов и индексацию
#
# Переменные задаются в .env (см. .env.example): LLM_HOST, LLM_PORT
# и прочие читает docker-compose.

set -e

APP_FILE="🛡_Консультант.py"

case "$1" in
    index)
        shift || true
        export INGEST_YES="1"
        echo "Сбор документов и индексация (run-all)..."
        if [ -x ./docs_parser/run-all ]; then
            ./docs_parser/run-all
        else
            echo "run-all не найден." >&2
            exit 1
        fi
        echo "Индексация завершена."
        exit 0
        ;;
    serve|"")
        :
        ;;
    *)
        echo "Неизвестный режим: $1" >&2
        echo "Доступно: serve (по умолчанию), index" >&2
        exit 2
        ;;
esac

MODEL_URL="${LLM_BASE_URL:-http://127.0.0.1:8080/v1}"
WAIT_SECONDS="${WAIT_FOR_MODEL_SECONDS:-120}"

echo "Проверяю сервер модели: ${MODEL_URL}/models"

i=0
while [ "$i" -lt "$WAIT_SECONDS" ]; do
    if curl -fsS --max-time 3 "${MODEL_URL}/models" >/dev/null 2>&1; then
        echo "Сервер модели отвечает."
        break
    fi
    i=$((i + 3))
    if [ "$i" -ge "$WAIT_SECONDS" ]; then
        echo "Сервер модели не отвечает за ${WAIT_SECONDS} секунд."
        echo "Интерфейс запускается всё равно: он покажет ошибку подключения."
        break
    fi
    sleep 3
done

exec streamlit run "$APP_FILE" \
    --server.port="${STREAMLIT_SERVER_PORT:-8501}" \
    --server.address=0.0.0.0 \
    --server.headless=true
