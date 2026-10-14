import streamlit as st
import json
from pathlib import Path
from datetime import datetime

st.set_page_config(page_title="Логи", page_icon="📊", layout="wide")

st.title("📊 Логи взаимодействий")

LOG_DIR = Path("./logs")
log_files = sorted(LOG_DIR.glob("session_*.json"), reverse=True)

if not log_files:
    st.warning("Логи не найдены")
else:
    # Выбор файла лога
    selected_log = st.selectbox(
        "Выберите файл лога",
        log_files,
        format_func=lambda x: x.name
    )

    # Загрузка логов
    with open(selected_log, 'r', encoding='utf-8') as f:
        logs = json.load(f)

    st.markdown(f"**Всего записей:** {len(logs)}")
    st.markdown("---")

    # Фильтры
    col1, col2 = st.columns(2)
    with col1:
        mode_filter = st.multiselect(
            "Фильтр по режиму",
            ["🛡️ Строгий (только контекст)", "💼 Стандартный (контекст + общие знания)"],
            default=["🛡️ Строгий (только контекст)", "💼 Стандартный (контекст + общие знания)"]
        )
    with col2:
        agent_filter = st.selectbox(
            "Использован агент",
            ["Все", "Да", "Нет"]
        )

    # Фильтрация
    filtered_logs = [
        log for log in logs
        if log.get('mode') in mode_filter
        and (
            agent_filter == "Все"
            or (agent_filter == "Да" and log.get('agent_used'))
            or (agent_filter == "Нет" and not log.get('agent_used'))
        )
    ]

    st.markdown(f"**Отфильтровано:** {len(filtered_logs)} записей")
    st.markdown("---")

    # Отображение логов
    for i, log in enumerate(filtered_logs, 1):
        with st.expander(f"#{i} | {log.get('timestamp', 'N/A')[:19]} | {log.get('mode', 'N/A')}"):
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**❓ Вопрос пользователя:**")
                st.info(log.get('user_question', 'N/A'))

            with col2:
                st.markdown("**💬 Ответ ассистента:**")
                st.success(log.get('assistant_response', 'N/A'))

            st.markdown("**📊 Метаданные:**")
            meta_col1, meta_col2, meta_col3 = st.columns(3)
            with meta_col1:
                st.metric("Режим", log.get('mode', 'N/A'))
            with meta_col2:
                st.metric("Агент использован", "✅ Да" if log.get('agent_used') else "❌ Нет")
            with meta_col3:
                st.metric("Длина контекста", f"{log.get('context_length_chars', 0)} символов")

            if log.get('agent_document'):
                st.markdown(f"**🎯 Документ агента:** {log.get('agent_document')}")

            if log.get('sources'):
                st.markdown("**📚 Источники:**")
                for source in log.get('sources', []):
                    st.text(f"  - {source}")
