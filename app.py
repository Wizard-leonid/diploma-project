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
st.set_page_config(page_title="ИБ-Консультант", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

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
.doc-badges { margin-bottom: 0.5rem; }
.outdated-warning {
    background-color: #fef2f2;
    border: 1px solid #ef4444;
    border-radius: 0.5rem;
    padding: 0.75rem;
    margin: 0.5rem 0;
    color: #991b1b;
    font-size: 0.875rem;
}

.stChatMessage .stMarkdown h1,
.stChatMessage .stMarkdown h2,
.stChatMessage .stMarkdown h3,
.stChatMessage .stMarkdown h4,
.stChatMessage .stMarkdown h5,
.stChatMessage .stMarkdown h6 {
    font-size: 1rem !important;
    font-weight: normal !important;
    margin: 0.5rem 0 !important;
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
    'fsb': {'bg': '#1e3a5f', 'text': 'white', 'icon': '🔐', 'name': 'ФСБ России'},
    'regulator': {'bg': '#0ea5e9', 'text': 'white', 'icon': '🧭', 'name': 'Справочник'},
    'internal': {'bg': '#0f766e', 'text': 'white', 'icon': '🏢', 'name': 'Внутренний документ'},
    'unknown': {'bg': '#6b7280', 'text': 'white', 'icon': '📄', 'name': 'Неизвестно'}
}

# Иконки по типу документа
DOC_TYPE_ICONS = {
    'ФЗ': '⚖️', 'Закон РФ': '⚖️', 'Приказ': '📋', 'Постановление': '📜',
    'Указ': '👑', 'РД': '📗', 'Руководящий документ': '📗',
    'Методический документ': '📘', 'Информационное сообщение': '📢',
    'Информационное письмо': '✉️', 'Перечень': '📑', 'Порядок': '📊',
    'Правила': '📐', 'Рекомендации': '💡', 'Решение': '✅',
    'Требования': '🔒', 'Базовая модель': '🎯', 'Документ': '📄', 'ГОСТ': '📏',
    'Справочник': '🧭',
    'Политика': '🗂️', 'Регламент': '⚙️', 'Инструкция': '📝', 'Положение': '📕',
    'Методика': '📘', 'Стандарт организации': '🧾', 'План': '🗓️'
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
            forwarded_for = st.context.headers.get('x-forwarded-for', '')
            if forwarded_for:
                return forwarded_for.split(',')[0].strip()
            return st.context.headers.get('remote-addr', 'unknown')
    except:
        pass
    return hashlib.md5(str(st.session_state).encode()).hexdigest()[:8]

if "client_ip" not in st.session_state:
    st.session_state.client_ip = get_client_ip()

LOG_DIR = Path("./logs")
LOG_DIR.mkdir(exist_ok=True)

def get_session_log_file():
    """Возвращает путь к файлу лога для текущей сессии"""
    client_ip = st.session_state.get("client_ip", "unknown")
    session_id = st.session_state.get("_session_id", "unknown")
    unique_id = f"{client_ip}_{session_id}"
    hashed_id = hashlib.sha256(unique_id.encode()).hexdigest()[:16]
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
        data['timestamp'] = datetime.now().isoformat()
        data['turn_number'] = len(log_data['interactions']) + 1
        log_data['interactions'].append(data)
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Ошибка логирования: {e}")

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
        recent = interactions[-max_messages:]
        history_lines = []
        for interaction in recent:
            question = interaction.get('user_question', '')
            answer = interaction.get('assistant_response', '')
            answer_short = answer[:300] + "..." if len(answer) > 300 else answer
            history_lines.append(f"Пользователь: {question}")
            history_lines.append(f"Ассистент: {answer_short}")
        return "\n".join(history_lines) if history_lines else "История пуста"
    except Exception as e:
        return "История пуста"

# Промты
PROMPT_HARD = ChatPromptTemplate.from_template("""Ты - СТРОГИЙ консультант по информационной безопасности.

ПРЕДЫДУЩИЙ КОНТЕКСТ ДИАЛОГА:
{history}

ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ: {last_document}

ЗАКРЕПЛЁННЫЙ ДОКУМЕНТ:
{pinned_document_info}

КОНТЕКСТ (нормативные документы):
{context}

ВОПРОС: {question}

КРИТИЧЕСКИЕ ПРАВИЛА:
0. В КОНТЕКСТЕ может присутствовать Справочник-навигатор (source_id: navigator) и блок "ИНФОРМАЦИЯ ОБ УСТАРЕВШИХ ДОКУМЕНТАХ". Это мета-информация - связи между документами, аббревиатуры, типичные ошибки, замены документов. Используй их для понимания контекста.
1. Если вопрос ссылается на "него", "этот документ", "закон" - используй ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ или ЗАКРЕПЛЁННЫЙ ДОКУМЕНТ.
2. Если закреплён документ - всегда упоминай его статус (действующий/устарел).
3. Анализируй КОНТЕКСТ. Если в нём есть ответ - отвечай ТОЛЬКО на его основе.
4. Если в контексте есть информация об устаревшем документе и его замене - ОБЯЗАТЕЛЬНО упоминай замену при ответе.
5. Если в предоставленных фрагментах документов нет прямого ответа - напиши: "В предоставленных фрагментах нормативных документов нет прямого ответа на этот вопрос." ЗАПРЕЩЕНО использовать свои знания.
6. ЗАПРЕЩЕНО говорить "в базе нет упоминаний" или "документа нет в базе". Говори только о предоставленных фрагментах.
7. Отвечай кратко, без тегов <think>.
8. Если вопрос касается устаревшего документа, ОБЯЗАТЕЛЬНО скажи, что документ устарел.
9. Если приводишь список, каждый пункт должен быть отделён пустой строкой. После последнего пункта списка обязательно поставь разрыв перед продолжением текста.
10. Если в контексте встречаются математические формулы или обозначения, которые выглядят как опечатки распознавания текста (например, "@i" вместо "Wi" в весовых коэффициентах), интерпретируй их как весовые коэффициенты мер защиты (W_i), но обязательно сделай сноску: "(В исходном документе возможно искажение символа из-за распознавания текста)".

ОТВЕТ:""")

PROMPT_DEFAULT = ChatPromptTemplate.from_template("""Ты - консультант по информационной безопасности.

ПРЕДЫДУЩИЙ КОНТЕКСТ ДИАЛОГА:
{history}

ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ: {last_document}

ЗАКРЕПЛЁННЫЙ ДОКУМЕНТ:
{pinned_document_info}

КОНТЕКСТ (нормативные документы):
{context}

ВОПРОС: {question}

ИНСТРУКЦИЯ:
0. В КОНТЕКСТЕ может присутствовать Справочник-навигатор (source_id: navigator) и блок "ИНФОРМАЦИЯ ОБ УСТАРЕВШИХ ДОКУМЕНТАХ". Это мета-информация - связи между документами, аббревиатуры, типичные ошибки, замены документов. Используй их для понимания контекста.
1. Если вопрос ссылается на "него", "этот документ" - используй ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ или ЗАКРЕПЛЁННЫЙ ДОКУМЕНТ.
2. Если закреплён документ - всегда упоминай его статус (действующий/устарел).
3. Если вопрос касается устаревшего документа, ОБЯЗАТЕЛЬНО скажи, что документ устарел.
4. Используй КОНТЕКСТ для ответа. Если в контексте есть информация об устаревшем документе и его замене - ОБЯЗАТЕЛЬНО упоминай замену при ответе.
5. Если в предоставленных фрагментах документов нет прямого ответа - напиши: "В предоставленных фрагментах нормативных документов нет прямого ответа, но вот что мне известно из общих знаний:" и дай ответ.
6. ЗАПРЕЩЕНО говорить "в базе нет упоминаний" или "документа нет в базе". Говори только о предоставленных фрагментах.
7. Уточни, что общие знания могут отличаться от актуальных норм. Это уточнение оформляй КУРСИВОМ и отделяй от основного текста markdown линией "---".
8. Если приводишь список, каждый пункт должен быть отделён пустой строкой. После последнего пункта списка обязательно поставь разрыв перед продолжением текста.
9. Если в контексте встречаются математические формулы или обозначения, которые выглядят как опечатки распознавания текста (например, "@i" вместо "Wi" в весовых коэффициентах), интерпретируй их как весовые коэффициенты мер защиты (W_i), но обязательно сделай сноску: "(В исходном документе возможно искажение символа из-за распознавания текста)".

ОТВЕТ:""")

def find_doc_by_numbers(question, available_docs):
    """Многоуровневый поиск документа по всем полям метаданных"""
    import re
    numbers = re.findall(r'\d+', question)
    if not numbers:
        return None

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
        search_text = f"{doc['source_id']} {doc['source_name']} {doc['short_name']} {doc['doc_number']}".lower()

        doc_number = str(doc['doc_number']).strip()
        for num in numbers:
            if doc_number and num == doc_number:
                score += 200
                matched_numbers.append(num)

        for num in numbers:
            patterns = [
                rf'n\s*{num}\b', rf'№\s*{num}\b', rf'номер\s*{num}\b',
                rf'приказ.*?{num}\b', rf'постановление.*?{num}\b',
                rf'фз.*?{num}\b', rf'{num}.*?фз'
            ]
            for pattern in patterns:
                if re.search(pattern, search_text, re.IGNORECASE):
                    score += 100
                    if num not in matched_numbers:
                        matched_numbers.append(num)
                    break

        if doc_type:
            if doc_type in doc['doc_type'].lower() or doc_type in doc['source_name'].lower():
                score += 50

        if "фстэк" in question_lower and doc['issuer_code'] == 'fstek':
            score += 30

        if doc['is_outdated'] and doc.get('superseded_by'):
            score -= 20

        if score > 0:
            candidates.append((doc, score, matched_numbers))

    candidates.sort(key=lambda x: x[1], reverse=True)
    if candidates:
        best_doc, best_score, matched = candidates[0]
        st.write(f"🔍 **Кандидаты:** {[(c[0]['source_id'], c[1]) for c in candidates[:3]]}")
        return best_doc['source_id']
    return None

def find_doc_by_agent(question, available_docs, llm):
    """Поиск документа через LLM-агента"""
    agent_prompt = ChatPromptTemplate.from_template("""Ты ищешь документ в базе. Верни ТОЧНОЕ название документа из списка, о котором спрашивает пользователь.

ДОСТУПНЫЕ ДОКУМЕНТЫ:
{available_docs}

ВОПРОС: {question}

Если пользователь упоминает документ по номеру или названию - найди его в списке и верни ПОЛНОЕ название.
Если документ не упоминается - верни: NO_FULL_DOC_NEEDED

ОТВЕТ (полное название или NO_FULL_DOC_NEEDED):""")

    try:
        chain = agent_prompt | llm | StrOutputParser()
        result = chain.invoke({
            "available_docs": "\n".join(available_docs[:50]),
            "question": question
        })
        result = re.sub(r'<think>.*?</think>', '', result, flags=re.DOTALL).strip()
        result = result.replace("NO_FULL_DOC_NEEDED", "").strip()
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
    number_match = find_doc_by_numbers(question, available_docs)
    if number_match:
        return number_match

    agent_match = find_doc_by_agent(question, [d['source_id'] for d in available_docs], llm)
    if agent_match:
        if agent_match in [d['source_id'] for d in available_docs]:
            return agent_match
        from rapidfuzz import fuzz
        best = process.extractOne(agent_match, [d['source_id'] for d in available_docs], scorer=fuzz.token_sort_ratio, score_cutoff=60)
        if best:
            return best[0]
    return None

def format_docs(docs, max_chars=12000):
    """Форматирует документы с жёстким ограничением размера"""
    if not docs: return "Контекст не найден."
    if isinstance(docs, str):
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

def find_document_by_number(doc_number, available_docs_metadata):
    """Ищет документ по номеру в метаданных"""
    for doc_meta in available_docs_metadata:
        if doc_meta.get('doc_number', '').strip() == doc_number.strip():
            return doc_meta.get('source_id')
    return None

def clean_think_tags(text):
    """Удаляет теги <think>...<\/think>"""
    import re
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'\n\s*\n', '\n', cleaned).strip()
    if cleaned.startswith("Ответ:"):
        cleaned = cleaned[len("Ответ:"):].strip()
    return cleaned

def clean_markdown_headers(text):
    """Удаляет markdown-заголовки из текста, оставляя только содержимое"""
    import re
    # Заменяем # Заголовок на просто Заголовок
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # Заменяем **жирный** на обычный текст (опционально)
    # text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    return text

def display_document_content(doc):
    """Отображает содержимое документа с учетом таблиц"""
    # Поддержка как объектов Document (из LangChain), так и словарей
    if hasattr(doc, 'metadata'):
        meta = doc.metadata
        content = doc.page_content
    else:
        meta = doc.get('metadata', {})
        content = doc.get('content', '')

    chunk_type = meta.get('chunk_type', 'text')

    if chunk_type == 'table':
        st.markdown("📊 **Таблица**")

        # Показываем HTML версию
        if 'table_html' in meta:
            st.markdown(meta['table_html'], unsafe_allow_html=True)
    else:
        # Обычный текст
        st.text(content)

def find_all_matching_docs(question, available_docs, llm, max_docs=3):
    """Находит ВСЕ релевантные документы (не только первый)"""
    import re
    numbers = re.findall(r'\d+', question)
    if not numbers:
        return []

    question_lower = question.lower()
    doc_type = None
    if "постановление" in question_lower: doc_type = "постановление"
    elif "приказ" in question_lower: doc_type = "приказ"
    elif "фз" in question_lower: doc_type = "фз"
    elif "указ" in question_lower: doc_type = "указ"

    candidates = []
    for doc in available_docs:
        score = 0
        search_text = f"{doc['source_id']} {doc['source_name']} {doc['short_name']} {doc['doc_number']}".lower()

        doc_number = str(doc['doc_number']).strip()
        for num in numbers:
            if doc_number and num == doc_number:
                score += 200

        for num in numbers:
            patterns = [rf'n\s*{num}\b', rf'№\s*{num}\b', rf'номер\s*{num}\b',
                       rf'приказ.*?{num}\b', rf'постановление.*?{num}\b']
            for pattern in patterns:
                if re.search(pattern, search_text, re.IGNORECASE):
                    score += 100
                    break

        if doc_type and (doc_type in doc['doc_type'].lower() or doc_type in doc['source_name'].lower()):
            score += 50

        if "фстэк" in question_lower and doc['issuer_code'] == 'fstek':
            score += 30

        if score > 0:
            candidates.append((doc['source_id'], score))

    # Сортируем и берём топ-N
    candidates.sort(key=lambda x: x[1], reverse=True)
    return [c[0] for c in candidates[:max_docs]]

def get_full_document_chunks(source_name, query, embeddings, top_k=15):
    """Загружает чанки документа и отбирает самые релевантные вопросу"""
    try:
        collection = db._collection
        results = collection.get(where={"source_id": source_name})

        if not results['documents']:
            return None, []

        full_meta = results['metadatas'][0] if results['metadatas'] else {}

        from langchain_core.documents import Document
        doc_chunks = []
        for i, content in enumerate(results['documents']):
            chunk_meta = results['metadatas'][i] if i < len(results['metadatas']) else full_meta
            doc_chunks.append(Document(
                page_content=content,
                metadata=chunk_meta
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

def get_available_documents_with_metadata():
    """Возвращает список документов с метаданными"""
    try:
        collection = db._collection
        all_docs = collection.get()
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
query_rewrite_prompt = ChatPromptTemplate.from_template("""Ты - помощник для поиска по юридическим документам. Преобразуй вопрос пользователя в ПОИСКОВЫЙ ЗАПРОС, согласно истории диалога (если она нужна для контекста).

Вопрос пользователя: {question}
Закреплённый документ: {pinned_document_info}
История диалога: {history}

Поисковый запрос (только ключевые слова):""")
rewrite_chain = query_rewrite_prompt | llm | StrOutputParser()

# ===== ФУНКЦИИ ДЛЯ РАБОТЫ С УСТАРЕВШИМИ ДОКУМЕНТАМИ =====

@st.cache_data
def load_metadata_and_outdated():
    """Загружает metadata.json и outdated.json с кэшированием"""
    meta_path = Path("./docs_parser/metadata.json")
    outdated_path = Path("./docs_parser/outdated.json")

    metadata = {}
    outdated = {}

    if meta_path.exists():
        with open(meta_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for doc in data.get('documents', []):
                metadata[doc['source_id']] = doc

    if outdated_path.exists():
        with open(outdated_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in data.get('outdated', []):
                outdated[item['source_id']] = item

    return metadata, outdated


def find_outdated_docs_in_question(question, metadata):
    """Ищет в вопросе упоминания устаревших документов по номерам и ключевым словам"""
    import re

    # Извлекаем числа из вопроса
    numbers = re.findall(r'\d+', question)
    question_lower = question.lower()

    # Определяем тип документа
    doc_type = None
    if "постановление" in question_lower:
        doc_type = "постановление"
    elif "приказ" in question_lower:
        doc_type = "приказ"
    elif "фз" in question_lower or "федеральный закон" in question_lower:
        doc_type = "фз"
    elif "указ" in question_lower:
        doc_type = "указ"

    found_outdated = []

    for source_id, doc in metadata.items():
        if not doc.get('is_outdated'):
            continue

        # Проверяем совпадение по номеру
        doc_number = str(doc.get('doc_number', '')).strip()
        for num in numbers:
            if doc_number and num == doc_number:
                # Проверяем тип документа
                if doc_type:
                    if doc_type in doc.get('doc_type', '').lower() or doc_type in doc.get('source_name', '').lower():
                        found_outdated.append(source_id)
                        break
                else:
                    found_outdated.append(source_id)
                    break

        # Проверяем по короткому названию
        short_name = doc.get('short_name', '').lower()
        if short_name and any(num in short_name for num in numbers):
            if doc_type:
                if doc_type in doc.get('doc_type', '').lower() or doc_type in doc.get('source_name', '').lower():
                    if source_id not in found_outdated:
                        found_outdated.append(source_id)
            else:
                if source_id not in found_outdated:
                    found_outdated.append(source_id)

    return found_outdated


def get_outdated_doc_context(source_id, metadata, outdated):
    """Возвращает текстовое описание устаревшего документа для контекста"""
    doc = metadata.get(source_id, {})
    out_info = outdated.get(source_id, {})

    if not doc:
        return ""

    lines = []
    lines.append(f"УСТАРЕВШИЙ ДОКУМЕНТ: {doc.get('source_name', '')}")
    lines.append(f"Номер: {doc.get('doc_number', 'Не указан')}")
    lines.append(f"Дата: {doc.get('doc_date', 'Не указана')}")
    lines.append(f"Статус: ⚠️ УТРАТИЛ СИЛУ")

    if out_info.get('outdated_date'):
        lines.append(f"Дата утраты силы: {out_info['outdated_date']}")

    if out_info.get('reason'):
        lines.append(f"Причина: {out_info['reason']}")

    if out_info.get('superseded_by'):
        superseded = out_info['superseded_by']
        superseded_doc = metadata.get(superseded, {})
        lines.append(f"ЗАМЕНЁН НА: {superseded_doc.get('source_name', superseded)}")
        if superseded_doc.get('doc_date'):
            lines.append(f"  Дата замены: {superseded_doc['doc_date']}")

    return "\n".join(lines)


# ===== КОНЕЦ ФУНКЦИЙ ДЛЯ УСТАРЕВШИХ ДОКУМЕНТОВ =====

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
        index=0 if st.session_state.formality == "🛡️ Строгий (только контекст)" else 1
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

    # Диагностика
    st.subheader("🛠 Диагностика")
    st.checkbox(
        "Показать диагностику",
        key="show_diagnostics",
        help="Служебные сообщения о работе поиска: какой документ выбран, "
             "сколько фрагментов загружено, что найдено в вопросе. "
             "Обычному пользователю они не нужны."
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
            if st.button("📌 Открепить"):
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

                badges = get_doc_badge(meta)
                agent_marker = " 🤖" if is_agent_loaded else ""

                st.markdown(f"{i}. {badges} **{short_name}**{agent_marker}", unsafe_allow_html=True)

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

def show_debug_info(message: str) -> None:
    """Служебное сообщение о работе конвейера поиска.

    Показывается только при включённой диагностике в сайдбаре. Обычному
    пользователю эти строки не нужны, а при защите работы они наглядно
    показывают, какой документ выбран и сколько фрагментов загружено.
    """
    if st.session_state.get("show_diagnostics"):
        st.caption(message)


# Генерация ответа + агент
if prompt_text := st.chat_input("Задайте вопрос по нормативным документам..."):
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"): st.markdown(prompt_text)

    with st.chat_message("assistant"):
        try:
            pinned_doc = st.session_state.get("pinned_document")
            history_text = load_history_from_logs(max_messages=history_depth)

            # Формируем информацию о закреплённом документе
            pinned_doc_info = ""
            if pinned_doc:
                collection = db._collection
                results = collection.get(where={"source_id": pinned_doc}, limit=1)
                if results['metadatas']:
                    meta = results['metadatas'][0]
                    pinned_doc_info = f"- Название: {meta.get('short_name', meta.get('source_name', ''))}\n"
                    pinned_doc_info += f"- Статус: {meta.get('status', 'неизвестно')}\n"
                    if meta.get('is_outdated'):
                        pinned_doc_info += f"⚠️ ВНИМАНИЕ: Документ УСТАРЕЛ"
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

            if len(docs) < 3:
                show_debug_info("🔍 Расширяю поиск...")
                expanded_docs = db.similarity_search(prompt_text, k=15)
                if expanded_docs:
                    docs = expanded_docs
                    show_debug_info(f"✅ Найдено {len(docs)} дополнительных фрагментов")

            # 2. Агентная проверка
            with st.spinner("🤖 Анализирую запрос..."):
                available_docs = get_available_documents_with_metadata()

                # Собираем все документы для контекста
                all_matched_docs = []

                # Если документ закреплён - добавляем его
                if pinned_doc:
                    show_debug_info(f"📌 Используем закреплённый документ: {pinned_doc}")
                    all_matched_docs.append(pinned_doc)

                # Ищем дополнительные документы по числам из вопроса
                additional_doc = find_best_matching_doc(prompt_text, available_docs, llm)

                if additional_doc and additional_doc not in all_matched_docs:
                    show_debug_info(f"🎯 Найден дополнительный документ: {additional_doc}")
                    all_matched_docs.append(additional_doc)

                # Загружаем все найденные документы
                full_doc_context = None
                agent_mode = all_matched_docs[0] if all_matched_docs else None

                if all_matched_docs:
                    all_chunks = []
                    for doc_id in all_matched_docs:
                        with st.spinner(f"📥 Загружаю документ: {doc_id}..."):
                            selected_chunks, scores = get_full_document_chunks(
                                doc_id, prompt_text, embeddings, top_k=10  # Меньше чанков на документ
                            )
                            if selected_chunks:
                                avg_score = sum(scores) / len(scores) if scores else 0
                                if avg_score >= 0.25:
                                    all_chunks.extend(selected_chunks)
                                    show_debug_info(f"✅ Загружен {doc_id} ({len(selected_chunks)} фрагментов)")

                    if all_chunks:
                        full_doc_context = format_docs(all_chunks, max_chars=12000)
                        context = full_doc_context
                else:
                    show_debug_info("🔍 Конкретный документ не упоминается, использую обычный RAG")

                # 2.1. Проверка на устаревшие документы
                metadata, outdated_data = load_metadata_and_outdated()
                outdated_in_question = find_outdated_docs_in_question(prompt_text, metadata)

                if outdated_in_question:
                    show_debug_info(f"⚠️ Обнаружены устаревшие документы в вопросе: {len(outdated_in_question)}")
                    outdated_context_parts = []

                    for doc_id in outdated_in_question:
                        doc_context = get_outdated_doc_context(doc_id, metadata, outdated_data)
                        if doc_context:
                            outdated_context_parts.append(doc_context)
                            show_debug_info(f"📄 Найден устаревший документ: {doc_id}")

                    if outdated_context_parts:
                        outdated_block = "\n\n".join(outdated_context_parts)
                        outdated_info = f"\n\n=== ИНФОРМАЦИЯ ОБ УСТАРЕВШИХ ДОКУМЕНТАХ ===\n{outdated_block}\n=== КОНЕЦ ИНФОРМАЦИИ ОБ УСТАРЕВШИХ ДОКУМЕНТАХ ===\n"

                        # Добавляем информацию об устаревших документах к контексту
                        if context and context != "Контекст не найден.":
                            context += outdated_info
                        else:
                            context = outdated_info

            # 3. Генерация ответа
            with st.spinner("⚡ Генерация ответа..."):
                current_temp = 0.0 if formality == "🛡️ Строгий (только контекст)" else 0.1
                current_prompt = PROMPT_HARD if formality == "🛡️ Строгий (только контекст)" else PROMPT_DEFAULT
                generation_chain = current_prompt | llm | StrOutputParser()

                result = generation_chain.invoke({
                    "context": context,
                    "question": prompt_text,
                    "history": history_text,
                    "last_document": last_doc,
                    "pinned_document_info": pinned_doc_info
                }, config={"temperature": current_temp})

                clean_result = clean_think_tags(result)
                clean_result = clean_markdown_headers(clean_result)
                if clean_result.startswith("Ответ:"):
                    clean_result = clean_result[len("Ответ:"):].strip()

            badge_class = "mode-hard" if formality == "🛡️ Строгий (только контекст)" else "mode-def"
            st.markdown(f'<span class="mode-badge {badge_class}">{formality}</span>', unsafe_allow_html=True)
            st.markdown(clean_result)

            # Отображение источников
            sources_data = []

            if agent_mode and full_doc_context:
                collection = db._collection
                results = collection.get(where={"source_id": agent_mode}, limit=1)
                if results['metadatas']:
                    agent_meta = results['metadatas'][0]
                    sources_data.append({
                        'source': agent_meta.get('source_name', agent_mode),
                        'content': full_doc_context[:2000] + "...",
                        'metadata': agent_meta,
                        'is_agent_loaded': True
                    })

            if docs:
                st.markdown("---\n**📚 Найденные документы:**")
                for i, doc in enumerate(docs[:top_k_retrieval], 1):
                    source_text = " ".join(doc.page_content.split())
                    meta = doc.metadata

                    issuer_code = meta.get('issuer_code', 'unknown')
                    doc_type = meta.get('doc_type', '')
                    is_outdated = meta.get('is_outdated', False)
                    issuer_info = ISSUER_COLORS.get(issuer_code, ISSUER_COLORS['unknown'])
                    doc_icon = DOC_TYPE_ICONS.get(doc_type, '📄')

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
                        st.markdown(f"**Статус:** {meta.get('status', 'неизвестно')}")

                        if is_outdated:
                            outdated_reason = meta.get('outdated_reason', '')
                            superseded_by = meta.get('superseded_by', '')
                            st.warning(f"⚠️ Документ утратил силу. {outdated_reason}")
                            if superseded_by:
                                st.info(f"Заменён на: {superseded_by}")

                        if meta.get('categories'):
                            st.markdown(f"**Категории:** {', '.join(meta.get('categories', []))}")

                        st.markdown("---")
                        if meta.get('chunk_type') == 'table_reference':
                            if meta.get('table_corrupted'):
                                st.info(f"📊 Таблица на странице {meta.get('table_page')} (содержимое недоступно)")
                            else:
                                st.markdown(meta.get('table_summary', '📊 Таблица'))
                        else:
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

            # Обновляем якорь контекста
            if st.session_state.get("pinned_document"):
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
