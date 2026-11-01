import os
import re
import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sentence_transformers import CrossEncoder
from rapidfuzz import fuzz, process
import json
import hashlib
from datetime import datetime
from pathlib import Path
import streamlit.components.v1 as components

load_dotenv()

# Конфигурация страницы
st.set_page_config(page_title="ИБ-Консультант", page_icon="️", layout="wide", initial_sidebar_state="expanded")

# CSS
st.markdown("""
<style>
.main-header { font-size: 2.5rem; font-weight: 700; color: #1e3a8a; margin-bottom: 1rem; }
.mode-badge { display: inline-block; padding: 0.25rem 0.75rem; border-radius: 9999px; font-size: 0.75rem; font-weight: 600; margin-bottom: 0.75rem; }
.mode-hard { background-color: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.mode-def { background-color: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
.agent-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
    background-color: #fef3c7;
    color: #92400e;
    border: 1px solid #fcd34d;
}
.doc-badges {
    margin-bottom: 0.5rem;
}
.outdated-warning {
    background-color: #fef2f2;
    border: 1px solid #ef4444;
    border-radius: 0.5rem;
    padding: 0.75rem;
    margin: 0.5rem 0;
    color: #991b1b;
    font-size: 0.875rem;
}
</style>
""", unsafe_allow_html=True)

# Цветовая кодировка по издателям
ISSUER_COLORS = {
    'fstek': {'bg': '#3b82f6', 'text': 'white', 'icon': '🛡️', 'name': 'ФСТЭК России'},
    'government': {'bg': '#ef4444', 'text': 'white', 'icon': '🏛️', 'name': 'Правительство РФ'},
    'rf': {'bg': '#10b981', 'text': 'white', 'icon': '⚖️', 'name': 'Российская Федерация'},
    'president': {'bg': '#f59e0b', 'text': 'white', 'icon': '👑', 'name': 'Президент РФ'},
    'rosstandart': {'bg': '#8b5cf6', 'text': 'white', 'icon': '📏', 'name': 'Росстандарт'},
    'unknown': {'bg': '#6b7280', 'text': 'white', 'icon': '📄', 'name': 'Неизвестно'}
}

# Иконки по типу документа
DOC_TYPE_ICONS = {
    'ФЗ': '⚖️',
    'Закон РФ': '⚖️',
    'Приказ': '📋',
    'Постановление': '📜',
    'Указ': '👑',
    'РД': '📗',
    'Руководящий документ': '📗',
    'Методический документ': '',
    'Информационное сообщение': '📢',
    'Информационное письмо': '✉️',
    'Перечень': '📑',
    'Порядок': '📊',
    'Правила': '📐',
    'Рекомендации': '💡',
    'Решение': '✅',
    'Требования': '🔒',
    'Базовая модель': '🎯',
    'Документ': '📄',
    'ГОСТ': '📏'
}

def get_doc_badge(meta):
    """Возвращает HTML-бейдж с иконкой издателя и типа"""
    issuer_code = meta.get('issuer_code', 'unknown')
    doc_type = meta.get('doc_type', '')
    is_outdated = meta.get('is_outdated', False)

    issuer_info = ISSUER_COLORS.get(issuer_code, ISSUER_COLORS['unknown'])
    doc_icon = DOC_TYPE_ICONS.get(doc_type, '📄')

    badge_html = f'<span style="background-color: {issuer_info["bg"]}; color: {issuer_info["text"]}; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{issuer_info["icon"]} {issuer_info["name"]}</span>'
    badge_html += f'<span style="background-color: #e5e7eb; color: #374151; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{doc_icon} {doc_type}</span>'

    if is_outdated:
        badge_html += '<span style="background-color: #fca5a5; color: #991b1b; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem;">⚠️ УСТАРЕЛ</span>'

    return badge_html

def format_doc_metadata(docs):
    """Форматирует метаданные найденных документов для промпта"""
    if not docs:
        return "Метаданные недоступны"

    metadata_lines = []
    seen_sources = set()

    for doc in docs:
        source_id = doc.metadata.get('source_id', '')
        if source_id in seen_sources:
            continue
        seen_sources.add(source_id)

        is_outdated = doc.metadata.get('is_outdated', False)
        status = doc.metadata.get('status', 'неизвестно')
        superseded_by = doc.metadata.get('superseded_by', '')
        outdated_reason = doc.metadata.get('outdated_reason', '')

        line = f"- {source_id}: статус={status}"
        if is_outdated:
            line += f", УСТАРЕЛ"
            if outdated_reason:
                line += f", причина: {outdated_reason}"
            if superseded_by:
                line += f", заменён на: {superseded_by}"

        metadata_lines.append(line)

    return "\n".join(metadata_lines) if metadata_lines else "Метаданные недоступны"

# Проверка подключения к llm
def check_llm_server(base_url: str) -> bool:
    try:
        import requests
        url = f"{base_url}/models" if base_url.endswith("/v1") else f"{base_url}/models"
        return requests.get(url, timeout=5).status_code == 200
    except:
        return False

# Кеширование
@st.cache_resource
def load_models():
    status_placeholder = st.sidebar.empty()
    status_placeholder.info("🔄 Загрузка моделей...")

    llm_base_url = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")

    if not check_llm_server(llm_base_url):
        status_placeholder.error(f"❌ Нет связи с LLM-сервером")
        return None, None, None, None

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    db = Chroma(persist_directory="./chroma_db_legal_advanced", embedding_function=embeddings)
    reranker_model = CrossEncoder('BAAI/bge-reranker-v2-m3')

    llm = ChatOpenAI(
        openai_api_key="EMPTY",
        openai_api_base=llm_base_url,
        model_name="qwen",
        temperature=0.1,
        max_tokens=3000
    )

    status_placeholder.success("✅ Модели загружены")
    return embeddings, db, reranker_model, llm

embeddings, db, reranker_model, llm = load_models()

if llm is None:
    st.error("⚠️ Не удалось подключиться к LLM-серверу")
    st.stop()

# Настройка логирования
def get_client_ip():
    """Получает IP клиента"""
    try:
        if hasattr(st, 'context') and hasattr(st.context, 'headers'):
            # Получаем IP из заголовков (если за прокси)
            forwarded_for = st.context.headers.get('x-forwarded-for', '')
            if forwarded_for:
                return forwarded_for.split(',')[0].strip()

            # Или прямой IP
            return st.context.headers.get('remote-addr', 'unknown')
    except:
        pass

    # Fallback: используем хэш session_id как идентификатор
    return hashlib.md5(str(st.session_state).encode()).hexdigest()[:8]

# Получаем IP при первом запуске
if "client_ip" not in st.session_state:
    st.session_state.client_ip = get_client_ip()

LOG_DIR = Path("./logs")
LOG_DIR.mkdir(exist_ok=True)

def get_session_log_file():
    """Возвращает путь к файлу лога для текущей сессии (IP + session_id)"""
    # Получаем IP
    client_ip = st.session_state.get("client_ip", "unknown")

    # Получаем session_id из Streamlit (уникален для каждого браузера)
    # Streamlit генерирует его автоматически
    session_id = st.session_state.get("_session_id", "unknown")

    # Создаём уникальный идентификатор: IP + session_id
    unique_id = f"{client_ip}_{session_id}"

    # Хэшируем для безопасности (не храним IP в открытом виде)
    hashed_id = hashlib.sha256(unique_id.encode()).hexdigest()[:16]

    # Формат: logs/{hashed_id}.json
    return LOG_DIR / f"session_{hashed_id}.json"

def init_log_file():
    """Инициализирует файл лога для сессии"""
    log_file = get_session_log_file()

    if not log_file.exists():
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump({
                "session_hash": log_file.stem.replace("session_", ""),
                "client_ip": st.session_state.get("client_ip", "unknown"),
                "started_at": datetime.now().isoformat(),
                "interactions": []
            }, f, ensure_ascii=False, indent=2)

    return log_file

def log_interaction(data: dict):
    """Добавляет взаимодействие в файл сессии"""
    try:
        log_file = get_session_log_file()

        # Читаем существующий лог
        if log_file.exists():
            with open(log_file, 'r', encoding='utf-8') as f:
                log_data = json.load(f)
        else:
            log_data = {
                "session_hash": log_file.stem.replace("session_", ""),
                "client_ip": st.session_state.get("client_ip", "unknown"),
                "started_at": datetime.now().isoformat(),
                "interactions": []
            }

        # Добавляем метаданные
        data['timestamp'] = datetime.now().isoformat()
        data['turn_number'] = len(log_data['interactions']) + 1

        log_data['interactions'].append(data)

        # Записываем обратно
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Ошибка логирования: {e}")

# Инициализируем при запуске
LOG_FILE = init_log_file()

# История из логов
def load_history_from_logs(max_messages=5):
    """Загружает историю из последнего лога сессии"""
    log_file = get_session_log_file()

    if not log_file.exists():
        return "История пуста"

    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            log_data = json.load(f)

        interactions = log_data.get('interactions', [])

        # Берём последние N взаимодействий
        recent = interactions[-max_messages:]

        # Форматируем компактно (обрезаем длинные ответы)
        history_lines = []
        for interaction in recent:
            question = interaction.get('user_question', '')
            answer = interaction.get('assistant_response', '')

            # Обрезаем ответ до 300 символов для экономии токенов
            answer_short = answer[:300] + "..." if len(answer) > 300 else answer

            history_lines.append(f"Пользователь: {question}")
            history_lines.append(f"Ассистент: {answer_short}")

        return "\n".join(history_lines) if history_lines else "История пуста"
    except Exception as e:
        return "История пуста"

# Промты
PROMPT_HARD = ChatPromptTemplate.from_template("""Ты — СТРОГИЙ консультант по информационной безопасности.

ПРЕДЫДУЩИЙ КОНТЕКСТ ДИАЛОГА:
{history}

ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ: {last_document}

ЗАКРЕПЛЁННЫЕ ДОКУМЕНТЫ:{pinned_document_info}

КОНТЕКСТ (нормативные документы):
{context}

ВОПРОС: {question}

КРИТИЧЕСКИЕ ПРАВИЛА:
1. Если вопрос ссылается на "него", "этот документ", "закон" — используй ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ или ЗАКРЕПЛЁННЫЙ ДОКУМЕНТ.
2. Если закреплён документ — всегда упоминай его статус (действующий/устарел).
3. Анализируй КОНТЕКСТ. Если в нём есть ответ — отвечай ТОЛЬКО на его основе.
4. Если ответа нет — напиши: "В предоставленной нормативной базе нет информации."
5. ЗАПРЕЩЕНО использовать свои знания.
6. Отвечай кратко, без тегов <think>.
7. Если приводишь список, каждый пункт должен быть отделён пустой строкой. После последнего пункта списка обязательно поставь разрыв перед продолжением текста.
8. Если в контексте встречаются математические формулы или обозначения, которые выглядят как опечатки распознавания текста (например, "@i" вместо "Wi" в весовых коэффициентах), интерпретируй их как весовые коэффициенты мер защиты (W_i), но обязательно сделай сноску: "(В исходном документе возможно искажение символа из-за распознавания текста)".

ОТВЕТ:""")

PROMPT_DEFAULT = ChatPromptTemplate.from_template("""Ты — консультант по информационной безопасности.

ПРЕДЫДУЩИЙ КОНТЕКСТ ДИАЛОГА:
{history}

ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ: {last_document}

ЗАКРЕПЛЁННЫЕ ДОКУМЕНТЫ: {pinned_document_info}

КОНТЕКСТ (нормативные документы):
{context}

ВОПРОС: {question}

ИНСТРУКЦИЯ:
1. Если вопрос ссылается на "него", "этот документ" — используй ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ или ЗАКРЕПЛЁННЫЙ ДОКУМЕНТ.
2. Если закреплён документ — всегда упоминай его статус (действующий/устарел).
3. Используй КОНТЕКСТ для ответа.
4. Если информации недостаточно — напиши: "В предоставленной нормативной базе я не нашёл информацию, но вот что мне известно из общих знаний:" и дай ответ.
5. Уточни, что общие знания могут отличаться от актуальных норм. Это уточнение оформляй КУРСИВОМ и отделяй от основного текста markdown линией "---".
6. Если приводишь список, каждый пункт должен быть отделён пустой строкой. После последнего пункта списка обязательно поставь разрыв перед продолжением текста.
7. Если в контексте встречаются математические формулы или обозначения, которые выглядят как опечатки распознавания текста (например, "@i" вместо "Wi" в весовых коэффициентах), интерпретируй их как весовые коэффициенты мер защиты (W_i), но обязательно сделай сноску: "(В исходном документе возможно искажение символа из-за распознавания текста)".

ОТВЕТ:""")

def find_doc_by_numbers(question, available_docs):
    """Многоуровневый поиск документа по всем полям метаданных"""
    import re

    # Извлекаем все числа из вопроса
    numbers = re.findall(r'\d+', question)

    if not numbers:
        return None

    # Определяем тип документа из вопроса
    question_lower = question.lower()
    doc_type = None
    if "постановление" in question_lower:
        doc_type = "постановление"
    elif "приказ" in question_lower:
        doc_type = "приказ"
    elif "фз" in question_lower or "федеральный закон" in question_lower:
        doc_type = "фз"
    elif "указ" in question_lower:
        doc_type = "указ"
    elif "руководящ" in question_lower:
        doc_type = "руководящий"

    candidates = []

    for doc in available_docs:
        score = 0
        matched_numbers = []

        # Создаём поисковую строку из всех полей
        search_text = f"{doc['source_id']} {doc['source_name']} {doc['short_name']} {doc['doc_number']}".lower()

        # Прямое сопадение по doc_number (самый высокий приоритет)
        doc_number = str(doc['doc_number']).strip()
        for num in numbers:
            if doc_number and num == doc_number:
                score += 200  # Максимальный приоритет
                matched_numbers.append(num)

        # Совпадение чисел в контексте "N", "№", "номер"
        for num in numbers:
            # Ищем паттерны типа "N 117", "№ 17", "номер 117"
            patterns = [
                rf'n\s*{num}\b',
                rf'№\s*{num}\b',
                rf'номер\s*{num}\b',
                rf'приказ.*?{num}\b',
                rf'постановление.*?{num}\b',
                rf'фз.*?{num}\b',
                rf'{num}.*?фз'
            ]
            for pattern in patterns:
                if re.search(pattern, search_text, re.IGNORECASE):
                    score += 100
                    if num not in matched_numbers:
                        matched_numbers.append(num)
                    break

        # Совпадение типа документа
        if doc_type:
            if doc_type in doc['doc_type'].lower() or doc_type in doc['source_name'].lower():
                score += 50

        # Совпадение по issuer (издатель)
        if "фстэк" in question_lower and doc['issuer_code'] == 'fstek':
            score += 30

        # Штраф за устаревшие документы (если есть актуальная замена)
        if doc['is_outdated'] and doc.get('superseded_by'):
            score -= 20

        if score > 0:
            candidates.append((doc, score, matched_numbers))

    # Сортируем по убыванию score
    candidates.sort(key=lambda x: x[1], reverse=True)

    if candidates:
        best_doc, best_score, matched = candidates[0]
        st.write(f"🔍 **Кандидаты:** {[(c[0]['source_id'], c[1]) for c in candidates[:3]]}")
        return best_doc['source_id']  # Возвращаем source_id для get_full_document_chunks

    return None

def find_doc_by_agent(question, available_docs, llm):
    """Поиск документа через LLM-агента (как дополнение к числовому поиску)"""
    agent_prompt = ChatPromptTemplate.from_template("""Ты ищешь документ в базе. Верни ТОЧНОЕ название документа из списка, о котором спрашивает пользователь.

ДОСТУПНЫЕ ДОКУМЕНТЫ:
{available_docs}

ВОПРОС: {question}

Если пользователь упоминает документ по номеру или названию — найди его в списке и верни ПОЛНОЕ название.
Если документ не упоминается — верни: NO_FULL_DOC_NEEDED

ОТВЕТ (полное название или NO_FULL_DOC_NEEDED):""")

    try:
        chain = agent_prompt | llm | StrOutputParser()
        result = chain.invoke({
            "available_docs": "\n".join(available_docs[:50]),
            "question": question
        })

        # Чистим ответ
        result = re.sub(r'<think>.*?</think>', '', result, flags=re.DOTALL).strip()
        result = result.replace("NO_FULL_DOC_NEEDED", "").strip()

        # Убираем кавычки и префиксы
        result = result.strip('"').strip("'").strip()
        if ":" in result:
            result = result.split(":")[-1].strip()

        if result and result != "NO_FULL_DOC_NEEDED":
            return result
    except Exception as e:
        st.warning(f"⚠️ Ошибка агента: {e}")

    return None


def find_best_matching_doc(question, available_docs, llm):
    """Гибридный поиск: сначала числа, потом агент"""
    # Сначала ищем по числам
    number_match = find_doc_by_numbers(question, available_docs)

    if number_match:
        return number_match

    # Если числа не помогли, пробуем агента
    agent_match = find_doc_by_agent(question, [d['source_id'] for d in available_docs], llm)

    if agent_match:
        # Проверяем, что агент вернул существующий документ
        if agent_match in [d['source_id'] for d in available_docs]:
            return agent_match
        # Если агент вернул неточное название, ищем ближайшее совпадение
        from rapidfuzz import fuzz
        best = process.extractOne(agent_match, [d['source_id'] for d in available_docs], scorer=fuzz.token_sort_ratio, score_cutoff=60)
        if best:
            return best[0]

    return None

# Вспомогательные функции
def format_history(messages, max_messages=6):
    recent = messages[-max_messages:] if len(messages) > max_messages else messages
    history_lines = []
    for msg in recent:
        if msg["role"] == "user":
            history_lines.append(f"Пользователь: {msg['content']}")
        elif msg["role"] == "assistant":
            history_lines.append(f"Ассистент: {msg['content'][:200]}...")  # Обрезаем длинные ответы
    return "\n".join(history_lines) if history_lines else "Диалог начинается"

def get_available_documents_with_metadata():
    """Возвращает список документов с метаданными"""
    try:
        collection = db._collection
        all_docs = collection.get()

        # Собираем уникальные source_id с их метаданными
        docs_dict = {}
        for i, meta in enumerate(all_docs['metadatas']):
            source_id = meta.get('source_id', 'Unknown')
            if source_id not in docs_dict:
                docs_dict[source_id] = {
                    'source_id': source_id,
                    'source_name': meta.get('source_name', ''),
                    'short_name': meta.get('short_name', ''),
                    'doc_number': meta.get('doc_number', ''),
                    'doc_type': meta.get('doc_type', ''),
                    'issuer': meta.get('issuer', ''),
                    'issuer_code': meta.get('issuer_code', ''),
                    'is_outdated': meta.get('is_outdated', False),
                    'status': meta.get('status', '')
                }

        return list(docs_dict.values())
    except Exception as e:
        st.error(f"Ошибка получения метаданных: {e}")
        return []

def format_docs(docs, max_chars=12000):
    """Форматирует документы с жёстким ограничением размера"""
    if not docs: return "Контекст не найден."
    if isinstance(docs, str):
        # Если передана строка - обрезаем
        if len(docs) > max_chars:
            return docs[:max_chars] + "\n\n... [текст обрезан из-за ограничения длины]"
        return docs

    safe_docs, total_chars = [], 0

    for doc in docs:
        if isinstance(doc, dict):
            source = doc.get('source_id', 'Неизвестный источник')
            content = doc.get('content', '')
        else:
            source = doc.metadata.get('source_id', 'Неизвестный источник')
            content = doc.page_content

        if len(content) > 6000: content = content[:6000] + "\n\n... [текст обрезан]"
        formatted = f"[{source}]\n{content}"

        if total_chars + len(formatted) <= max_chars:
            safe_docs.append(formatted)
            total_chars += len(formatted)
        else:
            remaining = max_chars - total_chars
            if remaining > 100: safe_docs.append(formatted[:remaining] + "\n\n... [контекст обрезан]")
            break
    return "\n\n".join(safe_docs)

# Функция для поиска документа по номеру
def find_document_by_number(doc_number, available_docs_metadata):
    """Ищет документ по номеру в метаданных"""
    for doc_meta in available_docs_metadata:
        if doc_meta.get('doc_number', '').strip() == doc_number.strip():
            return doc_meta.get('source_id')
    return None

def clean_think_tags(text):
    """Удаляет теги <think>...</think> и всё между ними"""
    import re

    # Ищем все теги <think> и удаляем их вместе с содержимым
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)

    # Убираем лишние переносы строк
    cleaned = re.sub(r'\n\s*\n', '\n', cleaned).strip()

    # Убираем префикс "Ответ:" если есть
    if cleaned.startswith("Ответ:"):
        cleaned = cleaned[len("Ответ:"):].strip()

    return cleaned

def get_full_document_chunks(source_name, query, embeddings, top_k=15):
    """Загружает чанки документа и отбирает самые релевантные вопросу"""
    try:
        collection = db._collection
        results = collection.get(where={"source_id": source_name})

        if not results['documents']:
            return None, []

        # Получаем полные метаданные из первого чанка
        full_meta = results['metadatas'][0] if results['metadatas'] else {}

        from langchain_core.documents import Document
        doc_chunks = []
        for i, content in enumerate(results['documents']):
            # Передаём все метаданные из оригинального чанка
            chunk_meta = results['metadatas'][i] if i < len(results['metadatas']) else full_meta
            doc_chunks.append(Document(
                page_content=content,
                metadata=chunk_meta  # Полные метаданные вместо только source_id
            ))

        query_embedding = embeddings.embed_query(query)
        chunk_embeddings = embeddings.embed_documents([doc.page_content for doc in doc_chunks])

        similarities = cosine_similarity([query_embedding], chunk_embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        selected_docs = [doc_chunks[i] for i in top_indices]
        return selected_docs, [similarities[i] for i in top_indices]
    except Exception as e:
        st.error(f"Ошибка загрузки документа: {e}")
        return None, []

def get_available_documents():
    """Возвращает список всех документов в базе"""
    try:
        collection = db._collection
        all_docs = collection.get()
        sources = set()
        for meta in all_docs['metadatas']:
            sources.add(meta.get('source_id', meta.get('source', 'Unknown')))
        return sorted(sources)
    except:
        return []

def get_available_documents_with_metadata():
    """Возвращает список документов с метаданными для поиска"""
    try:
        collection = db._collection
        all_docs = collection.get()

        # Собираем уникальные source_id с их метаданными
        docs_dict = {}
        for meta in all_docs['metadatas']:
            source_id = meta.get('source_id', 'Unknown')
            if source_id not in docs_dict:
                docs_dict[source_id] = {
                    'source_id': source_id,
                    'source_name': meta.get('source_name', ''),
                    'short_name': meta.get('short_name', ''),
                    'doc_number': meta.get('doc_number', ''),
                    'doc_type': meta.get('doc_type', ''),
                    'issuer': meta.get('issuer', ''),
                    'issuer_code': meta.get('issuer_code', ''),
                    'categories': meta.get('categories', []),
                    'is_outdated': meta.get('is_outdated', False),
                    'status': meta.get('status', '')
                }

        return list(docs_dict.values())
    except Exception as e:
        st.error(f"Ошибка получения метаданных: {e}")
        return []

def rerank_docs(docs, query, reranker_model, top_k=2):
    if not docs: return []
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker_model.predict(pairs)
    scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in scored_docs[:top_k]]

# Цепочка улучшения запроса
query_rewrite_prompt = ChatPromptTemplate.from_template("""Ты — помощник для поиска по юридическим документам. Преобразуй вопрос пользователя в ПОИСКОВЫЙ ЗАПРОС, согласно истории диалога (если она нужна для контекста).
Вопрос пользователя: {question}
Закреплённый документ: {pinned_document_info}
История диалога: {history}
Поисковый запрос (только ключевые слова):""")
rewrite_chain = query_rewrite_prompt | llm | StrOutputParser()

# Инициализация сессии
if "messages" not in st.session_state: st.session_state.messages = []
if "formality" not in st.session_state: st.session_state.formality = "🛡️ Строгий (только контекст)"
if "last_document" not in st.session_state: st.session_state.last_document = None
if "pinned_document" not in st.session_state: st.session_state.pinned_document = None

# Боковая панель
with st.sidebar:
    st.title("⚙️ Настройки")

    st.subheader("Стиль ответа")
    formality = st.radio(
        "Уровень формальности",
        ["🛡️ Строгий (только контекст)", "💼 Стандартный (контекст + общие знания)"],
        index=0 if st.session_state.formality == "️ Строгий (только контекст)" else 1
    )
    st.session_state.formality = formality

    st.subheader("Параметры генерации")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)

    st.subheader("Поиск")
    top_k_retrieval = st.slider("Документов для поиска", 3, 10, 5, 1)
    top_k_rerank = st.slider("Документов после реранкинга", 1, 5, 2, 1)

    st.subheader("Память диалога")
    history_depth = st.slider(
        "Глубина истории (сообщений)",
        min_value=3,
        max_value=15,
        value=5,
        step=1,
        help="Сколько последних сообщений учитывать в контексте"
    )

    # Закрепление документа
    st.subheader("📌 Закреплённый документ")
    if st.session_state.get("pinned_document"):
        pinned_doc = st.session_state.pinned_document
        collection = db._collection
        results = collection.get(where={"source_id": pinned_doc}, limit=1)
        if results['metadatas']:
            meta = results['metadatas'][0]
            badges = get_doc_badge(meta)
            st.markdown(f"{badges} **{meta.get('short_name', '')}**", unsafe_allow_html=True)
            if meta.get('is_outdated'):
                st.error(f"⚠️ Устарел с {meta.get('outdated_date', '')}")
                if meta.get('superseded_by'):
                    st.info(f"Заменён на: {meta.get('superseded_by')}")
            else:
                st.success("✅ Действующий")
            if st.button(" Открепить"):
                st.session_state.pinned_document = None
                st.rerun()
    else:
        st.markdown("Документ не закреплён")
        search_doc = st.text_input("🔍 Найти документ для закрепления", placeholder="Введите номер или название...")
        if search_doc:
            available_docs = get_available_documents_with_metadata()
            found_id = find_document_by_number(search_doc, available_docs)
            if not found_id:
                for doc_meta in available_docs:
                    if search_doc.lower() in doc_meta.get('short_name', '').lower():
                        found_id = doc_meta.get('source_id')
                        break
            if found_id:
                st.session_state.pinned_document = found_id
                st.success("✅ Документ закреплён!")
                st.rerun()
            else:
                st.warning("❌ Документ не найден")

    # Статистика
    st.markdown("---")
    st.subheader("📊 Статистика базы")

    if "show_db_info" not in st.session_state:
        st.session_state.show_db_info = False

    toggle_label = "🔍 Показать информацию о базе" if not st.session_state.show_db_info else "🙈 Скрыть информацию о базе"
    if st.button(toggle_label):
        st.session_state.show_db_info = not st.session_state.show_db_info
        st.rerun()

    if st.session_state.show_db_info:
        try:
            collection = db._collection
            all_docs = collection.get()

            sources = set()
            for meta in all_docs['metadatas']:
                sources.add(meta.get('source_id', meta.get('source', 'Unknown')))

            total_chunks = len(all_docs['ids'])

            st.success(f"✅ Всего документов: **{len(sources)}**")
            st.info(f"📄 Всего чанков: **{total_chunks}**")
            st.markdown("---")
            st.page_link("pages/1_📚_Документы.py", label="📚 Просмотреть все документы", icon="📚")
        except Exception as e:
            st.error(f"Ошибка: {e}")

# Основной интерфейс
st.markdown('<h1 class="main-header">🛡️ ИБ-Консультант</h1>', unsafe_allow_html=True)
st.markdown("Интеллектуальная система анализа нормативных документов по информационной безопасности")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "style" in message:
            badge_class = "mode-hard" if "Строгий" in message["style"] else "mode-def"
            st.markdown(f'<span class="mode-badge {badge_class}">{message["style"]}</span>', unsafe_allow_html=True)

        if message["role"] == "assistant" and message.get("agent_mode"):
            st.markdown(f'<span class="agent-badge">📥 Загружен документ: {message["agent_mode"]}</span>', unsafe_allow_html=True)

        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            st.markdown("---\n**📚 Источники:**")
            for i, source in enumerate(message["sources"], 1):
                meta = source.get('metadata', {})
                short_name = meta.get('short_name', meta.get('source_id', source.get('source', 'Неизвестно')))
                is_outdated = meta.get('is_outdated', False)
                is_agent_loaded = source.get('is_agent_loaded', False)

                # Формируем бейджи
                badges = get_doc_badge(meta)

                # Показываем бейджи и название
                agent_marker = " 🤖" if is_agent_loaded else ""
                st.markdown(f"{i}. {badges} **{short_name}**{agent_marker}", unsafe_allow_html=True)

                # Expander для содержимого
                with st.expander("📄 Показать содержимое", expanded=False):
                    st.markdown(f"**Полное название:** {meta.get('source_name', 'Неизвестно')}")
                    st.markdown(f"**Номер:** {meta.get('doc_number', 'Не указан')}")
                    st.markdown(f"**Дата:** {meta.get('doc_date', 'Не указана')}")
                    st.markdown(f"**Статус:** {meta.get('status', 'неизвестно')}")

                    if is_outdated:
                        st.markdown(f'<div class="outdated-warning">⚠️ Документ утратил силу. {meta.get("outdated_reason", "")}</div>', unsafe_allow_html=True)
                        if meta.get('superseded_by'):
                            st.markdown(f"**Заменён на:** {meta.get('superseded_by')}")

                    if meta.get('categories'):
                        st.markdown(f"**Категории:** {', '.join(meta.get('categories', []))}")

                    st.markdown("---")
                    st.text(source['content'])

# Генерация ответа + агент
if prompt_text := st.chat_input("Задайте вопрос по нормативным документам..."):
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"): st.markdown(prompt_text)

    with st.chat_message("assistant"):
        try:
            # Определяем закреплённый документ
            pinned_doc = st.session_state.get("pinned_document")

            # Формируем контекст истории
            history_text = load_history_from_logs(max_messages=history_depth)

            # Формируем информацию о закреплённом документе
            pinned_doc_info = ""
            pinned_docs = st.session_state.get("pinned_documents", [])

            if pinned_docs:
                pinned_doc_info = "\n\nЗАКРЕПЛЁННЫЕ ДОКУМЕНТЫ:\n"
                for pinned_doc in pinned_docs:
                    collection = db._collection
                    results = collection.get(where={"source_id": pinned_doc}, limit=1)
                    if results['metadatas']:
                        meta = results['metadatas'][0]
                        pinned_doc_info += f"- {meta.get('short_name', meta.get('source_name', ''))}\n"
                        pinned_doc_info += f"  Статус: {meta.get('status', 'неизвестно')}\n"
                        if meta.get('is_outdated'):
                            pinned_doc_info += f"  ⚠️ ВНИМАНИЕ: Документ УСТАРЕЛ"
                            if meta.get('outdated_date'):
                                pinned_doc_info += f" с {meta.get('outdated_date')}"
                            if meta.get('outdated_reason'):
                                pinned_doc_info += f". {meta.get('outdated_reason')}"
                            if meta.get('superseded_by'):
                                pinned_doc_info += f". Заменён на: {meta.get('superseded_by')}"
                        pinned_doc_info += "\n"

            last_doc = st.session_state.last_document or "Не указан"

            # 1. Обычный RAG
            with st.spinner("🔄 Переформулирую запрос..."):
                raw_rewritten = rewrite_chain.invoke({"question": prompt_text, "history": history_text, "pinned_document_info": pinned_doc_info})
                clean_rewritten = re.sub(r'<think>.*?</think>', '', raw_rewritten, flags=re.DOTALL).strip()
                if "Поисковый запрос:" in clean_rewritten:
                    clean_rewritten = clean_rewritten.split("Поисковый запрос:")[-1].strip()

            with st.spinner("🔍 Поиск и реранкинг..."):
                search_k = max(top_k_retrieval, 10)
                docs = db.as_retriever(search_kwargs={"k": search_k}).invoke(clean_rewritten)
                reranked_docs = rerank_docs(docs, prompt_text, reranker_model, top_k_rerank)
                context = format_docs(reranked_docs)

            # Если нашли мало документов, расширяем поиск
            if len(docs) < 3:
                st.info("🔍 Расширяю поиск...")
                expanded_docs = db.similarity_search(prompt_text, k=15)
                if expanded_docs:
                    docs = expanded_docs
                    st.info(f"✅ Найдено {len(docs)} дополнительных фрагментов")

            # 2. Агентная проверка
            with st.spinner("🤖 Анализирую запрос..."):
                available_docs = get_available_documents_with_metadata()

                # Если документ уже закреплён - не ищем новый
                if pinned_doc:
                    st.write(f"📌 **Используем закреплённый документ:** {pinned_doc}")
                    matched_doc = pinned_doc
                else:
                    # Ищем документ по числам из вопроса
                    matched_doc = find_best_matching_doc(prompt_text, available_docs, llm)

                full_doc_context = None
                agent_mode = None

                if matched_doc:
                    st.write(f"🎯 **Найден документ:** {matched_doc}")
                    with st.spinner(f"📥 Загружаю документ: {matched_doc}..."):
                        selected_chunks, scores = get_full_document_chunks(
                            matched_doc, prompt_text, embeddings, top_k=15
                        )
                        if selected_chunks:
                            avg_score = sum(scores) / len(scores) if scores else 0
                            if avg_score < 0.25:
                                st.warning(f"⚠️ Документ может быть нерелевантен (сходство: {avg_score:.2f}). Использую обычный поиск.")
                            else:
                                agent_mode = matched_doc
                                full_doc_context = format_docs(selected_chunks, max_chars=10000)
                                context = full_doc_context
                                st.info(f"✅ Загружен документ: {agent_mode} (выбрано {len(selected_chunks)} фрагментов, сходство: {avg_score:.2f})")
                else:
                    st.write("🔍 **Конкретный документ не упоминается, использую обычный RAG**")

                if matched_doc:
                    st.write(f"✅ **Совпадение найдено:** {matched_doc}")
                else:
                    st.write(f"⚠️ **Совпадение не найдено**")

            # 3. Генерация ответа
            with st.spinner("⚡ Генерация ответа..."):
                current_temp = 0.0 if formality == "🛡️ Строгий (только контекст)" else 0.1
                current_prompt = PROMPT_HARD if formality == "️ Строгий (только контекст)" else PROMPT_DEFAULT
                generation_chain = current_prompt | llm | StrOutputParser()

                result = generation_chain.invoke({
                    "context": context,
                    "question": prompt_text,
                    "history": history_text,
                    "last_document": last_doc,
                    "pinned_document_info": pinned_doc_info
                }, config={"temperature": current_temp})

                clean_result = clean_think_tags(result)
                if clean_result.startswith("Ответ:"):
                    clean_result = clean_result[len("Ответ:"):].strip()

            badge_class = "mode-hard" if formality == "🛡️ Строгий (только контекст)" else "mode-def"
            st.markdown(f'<span class="mode-badge {badge_class}">{formality}</span>', unsafe_allow_html=True)
            st.markdown(clean_result)

            # Отображение источников с цветовой кодировкой
            sources_data = []

            # Добавляем загруженный агентом документ в источники (если он есть)
            if agent_mode and full_doc_context:
                # Получаем метаданные закреплённого документа
                collection = db._collection
                results = collection.get(where={"source_id": agent_mode}, limit=1)
                if results['metadatas']:
                    agent_meta = results['metadatas'][0]
                    sources_data.append({
                        'source': agent_meta.get('source_name', agent_mode),
                        'content': full_doc_context[:2000] + "...",  # Краткое содержимое
                        'metadata': agent_meta,
                        'is_agent_loaded': True  # Флаг, что это загруженный агентом документ
                    })

            # Добавляем докумены из RAG
            if docs:
                st.markdown("---\n**📚 Найденные документы:**")
                for i, doc in enumerate(docs[:top_k_retrieval], 1):
                    source_text = " ".join(doc.page_content.split())
                    meta = doc.metadata

                    # Получаем бейджи
                    issuer_code = meta.get('issuer_code', 'unknown')
                    doc_type = meta.get('doc_type', '')
                    is_outdated = meta.get('is_outdated', False)
                    issuer_info = ISSUER_COLORS.get(issuer_code, ISSUER_COLORS['unknown'])
                    doc_icon = DOC_TYPE_ICONS.get(doc_type, '📄')

                    # Формируем HTML бейджей
                    badges_html = f'<span style="background-color: {issuer_info["bg"]}; color: {issuer_info["text"]}; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{issuer_info["icon"]} {issuer_info["name"]}</span>'
                    badges_html += f'<span style="background-color: #e5e7eb; color: #374151; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{doc_icon} {doc_type}</span>'
                    if is_outdated:
                        badges_html += '<span style="background-color: #fca5a5; color: #991b1b; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem;">⚠️ УСТАРЕЛ</span>'

                    short_name = meta.get('short_name', meta.get('source_id', 'Неизвестно'))
                    st.markdown(f'{i}. {badges_html} {short_name}', unsafe_allow_html=True)

                    with st.expander("📄 Показать содержимое"):
                        st.markdown(f"**Полное название:** {meta.get('source_name', 'Неизвестно')}")
                        st.markdown(f"**Номер:** {meta.get('doc_number', 'Не указан')}")
                        st.markdown(f"**Дата:** {meta.get('doc_date', 'Не указана')}")
                        st.markdown(f"**Статус:** {meta.get('status', 'Неизвестно')}")

                        if is_outdated:
                            outdated_reason = meta.get('outdated_reason', '')
                            superseded_by = meta.get('superseded_by', '')
                            st.warning(f"⚠️ Документ утратил силу. {outdated_reason}")
                            if superseded_by:
                                st.info(f"Заменён на: {superseded_by}")

                        if meta.get('categories'):
                            st.markdown(f"**Категории:** {', '.join(meta.get('categories', []))}")

                        st.markdown("---")
                        st.text(source_text)

                    sources_data.append({
                        'source': meta.get('source_name', meta.get('source_id', '')),
                        'content': source_text,
                        'metadata': meta
                    })

            st.session_state.messages.append({
                "role": "assistant",
                "content": clean_result,
                "sources": sources_data,
                "style": formality,
                "agent_mode": agent_mode
            })

            # Логирование
            log_data = {
                "user_question": prompt_text,
                "assistant_response": clean_result,
                "mode": formality,
                "agent_used": agent_mode is not None,
                "agent_document": agent_mode,
                "pinned_document": pinned_doc,
                "sources": [s['source'] for s in sources_data],
                "context_length_chars": len(context),
                "history_length": len(st.session_state.messages)
            }
            log_interaction(log_data)

            # Обновляем якорь контекста (приоритет: закреплённый > агентный > RAG)
            if st.session_state.get("pinned_document"):
                # Не меняем якорь, если документ закреплён
                pass
            elif agent_mode:
                st.session_state.last_document = agent_mode
                if not st.session_state.get("pinned_document"):
                    st.session_state.pinned_document = agent_mode
                    st.success(f"📌 Документ автоматически закреплён: {agent_mode}")
            elif docs:
                from collections import Counter
                sources = [doc.metadata.get('source_id', '') for doc in docs]
                most_common = Counter(sources).most_common(1)[0][0]
                if most_common:
                    st.session_state.last_document = most_common

        except Exception as e:
            st.error(f"❌ Ошибка: {str(e)}")
