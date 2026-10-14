import os
import re
import streamlit as st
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
</style>
""", unsafe_allow_html=True)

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

КОНТЕКСТ (нормативные документы):
{context}

ВОПРОС: {question}

КРИТИЧЕСКИЕ ПРАВИЛА:
1. Если вопрос ссылается на "него", "этот документ", "закон" — используй ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ.
2. Анализируй КОНТЕКСТ. Если в нём есть ответ — отвечай ТОЛЬКО на его основе.
3. Если ответа нет — напиши: "В предоставленной нормативной базе нет информации."
4. ЗАПРЕЩЕНО использовать свои знания.
5. Отвечай кратко, без тегов <think>.
6. Если приводишь список, каждый пункт должен быть отделён пустой строкой. После последнего пункта списка обязательно поставь разрыв перед продолжением текста.

ОТВЕТ:""")

PROMPT_DEFAULT = ChatPromptTemplate.from_template("""Ты — консультант по информационной безопасности.

ПРЕДЫДУЩИЙ КОНТЕКСТ ДИАЛОГА:
{history}

ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ: {last_document}

КОНТЕКСТ (нормативные документы):
{context}

ВОПРОС: {question}

ИНСТРУКЦИЯ:
1. Если вопрос ссылается на "него", "этот документ" — используй ПОСЛЕДНИЙ ОБСУЖДАЕМЫЙ ДОКУМЕНТ.
2. Используй КОНТЕКСТ для ответа.
3. Если информации недостаточно — напиши: "В предоставленной нормативной базе я не нашёл информацию, но вот что мне известно из общих знаний:" и дай ответ.
4. Уточни, что общие знания могут отличаться от актуальных норм в самом конце отдельной строкой.
5. Если приводишь список, каждый пункт должен быть отделён пустой строкой. После последнего пункта списка обязательно поставь разрыв перед продолжением текста.

ОТВЕТ:""")

def find_doc_by_numbers(question, available_docs):
    """Многоуровневый поиск документа по числам с контекстным анализом"""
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
        doc_lower = doc.lower()
        doc_numbers = re.findall(r'\d+', doc_lower)

        score = 0
        matched_numbers = []

        for num in numbers:
            # Ищем все вхождения числа в имени файла
            pattern = r'(?<!\d)' + num + r'(?!\d)'
            matches = list(re.finditer(pattern, doc_lower))

            for match in matches:
                pos = match.start()
                context_before = doc_lower[max(0, pos-10):pos]
                context_after = doc_lower[pos+len(num):pos+len(num)+10]

                # В приоритете числа рядом с "N", "№"
                if re.search(r'(n\s*$|№\s*$|номер\s*$|N\s*$)', context_before, re.IGNORECASE):
                    score += 100
                    matched_numbers.append(num)
                # Далее числа после типа документа (приказ/постановление и т.д.)
                elif doc_type and doc_type in context_before:
                    score += 80
                    matched_numbers.append(num)
                elif re.search(r'(январ|феврал|март|апрел|май|июн|июл|август|сентябр|октябр|ноябр|декабр|20\d{2}|19\d{2})',
                             context_before + context_after, re.IGNORECASE):
                    score += 5
                else:
                    score += 30
                    matched_numbers.append(num)

        # Бонус за совпадение типа документа
        if doc_type and doc_type in doc_lower:
            score += 50

        # Штраф, если тип документа в вопросе не совпадает с типом в имени
        if doc_type:
            type_keywords = {
                "постановление": ["постановление"],
                "приказ": ["приказ"],
                "фз": ["фз", "федеральный закон"],
                "указ": ["указ"],
                "руководящий": ["руководящ"]
            }
            if not any(kw in doc_lower for kw in type_keywords.get(doc_type, [])):
                score -= 100  # Сильный штраф за несовпадение типа

        if score > 0:
            candidates.append((doc, score, matched_numbers))

    # Сортируем по убыванию score
    candidates.sort(key=lambda x: x[1], reverse=True)

    if candidates:
        best_doc, best_score, matched = candidates[0]
        print(f"🔍 Кандидаты: {[(c[0], c[1]) for c in candidates[:3]]}")
        return best_doc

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
    agent_match = find_doc_by_agent(question, available_docs, llm)

    if agent_match:
        # Проверяем, что агент вернул существующий документ
        if agent_match in available_docs:
            return agent_match
        # Если агент вернул неточное название, ищем ближайшее совпадение
        from rapidfuzz import fuzz
        best = process.extractOne(agent_match, available_docs, scorer=fuzz.token_sort_ratio, score_cutoff=60)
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
            source = doc.get('source', 'Неизвестный источник')
            content = doc.get('content', '')
        else:
            source = doc.metadata.get('source', 'Неизвестный источник')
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
        results = collection.get(where={"source": source_name})

        if not results['documents']:
            return None, []

        # Создаём временные Document объекты
        from langchain_core.documents import Document
        doc_chunks = []
        for i, content in enumerate(results['documents']):
            doc_chunks.append(Document(
                page_content=content,
                metadata={"source": source_name, "chunk_id": i}
            ))

        # Считаем эмбеддинги для всех чанков и запроса
        query_embedding = embeddings.embed_query(query)
        chunk_embeddings = embeddings.embed_documents([doc.page_content for doc in doc_chunks])

        # Считаем косинусное сходство
        import numpy as np
        from sklearn.metrics.pairwise import cosine_similarity

        similarities = cosine_similarity([query_embedding], chunk_embeddings)[0]

        # Сортируем по убыванию сходства и берём топ-K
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
            sources.add(meta.get('source', 'Unknown'))
        return sorted(sources)
    except:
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
История диалога: {history}
Поисковый запрос (только ключевые слова):""")
rewrite_chain = query_rewrite_prompt | llm | StrOutputParser()

# Инициализация сессии
if "messages" not in st.session_state: st.session_state.messages = []
if "formality" not in st.session_state: st.session_state.formality = "🛡️ Строгий (только контекст)"
if "last_document" not in st.session_state: st.session_state.last_document = None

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
                sources.add(meta.get('source', 'Unknown'))
            total_chunks = len(all_docs['ids'])

            st.success(f"✅ Всего документов: **{len(sources)}**")
            st.info(f" Всего чанков: **{total_chunks}**")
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
            st.markdown(f'<span class="agent-badge"> Загружен документ: {message["agent_mode"]}</span>', unsafe_allow_html=True)

        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            st.markdown("---\n**📚 Источники:**")
            for i, source in enumerate(message["sources"], 1):
                with st.expander(f"{i}. {source['source']}"):
                    st.text(source['content'])

# Генерация ответа + агент
if prompt_text := st.chat_input("Задайте вопрос по нормативным документам..."):
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"): st.markdown(prompt_text)

    with st.chat_message("assistant"):
        try:
            #history_text = format_history(st.session_state.messages[:-1])
            history_text = load_history_from_logs(max_messages=history_depth)
            last_doc = st.session_state.last_document or "Не указан"
            # 1. Обычный RAG
            with st.spinner(" Переформулирую запрос..."):
                raw_rewritten = rewrite_chain.invoke({"question": prompt_text, "history": history_text})
                clean_rewritten = re.sub(r'<think>.*?</think>', '', raw_rewritten, flags=re.DOTALL).strip()
                if "Поисковый запрос:" in clean_rewritten:
                    clean_rewritten = clean_rewritten.split("Поисковый запрос:")[-1].strip()

            with st.spinner(" Поиск и реранкинг..."):
                search_k = max(top_k_retrieval, 10)
                docs = db.as_retriever(search_kwargs={"k": search_k}).invoke(clean_rewritten)
                reranked_docs = rerank_docs(docs, prompt_text, reranker_model, top_k_rerank)
                context = format_docs(reranked_docs)

            # Если нашли мало документов или они нерелевантные
            if len(docs) < 3:
                st.info("🔍 Расширяю поиск...")
                # Пробуем поиск по всем полям
                expanded_docs = db.similarity_search(prompt_text, k=15)
                if expanded_docs:
                    docs = expanded_docs
                    st.info(f"✅ Найдено {len(docs)} дополнительных фрагментов")

            # 2. Агентная проверка
            with st.spinner("🤖 Анализирую запрос..."):
                available_docs = get_available_documents()

                # Ищем документ по числам из вопроса + агент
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
                            # Проверяем релевантность
                            avg_score = sum(scores) / len(scores) if scores else 0

                            if avg_score < 0.25:
                                st.warning(f"⚠️ Документ может быть нерелевантен (сходство: {avg_score:.2f}). Использую обычный поиск.")
                            else:
                                agent_mode = matched_doc
                                full_doc_context = format_docs(selected_chunks, max_chars=10000)
                                context = full_doc_context
                                st.info(f" Загружен документ: {agent_mode} (выбрано {len(selected_chunks)} фрагментов, сходство: {avg_score:.2f})")
                else:
                    st.write("🔍 **Конкретный документ не упоминается, использую обычный RAG**")

                if matched_doc:
                    st.write(f"✅ **Совпадение найдено:** {matched_doc}")
                else:
                    st.write(f"⚠️ **Совпадение не найдено**")

            # 3. Генерация ответа


            with st.spinner("⚡ Генерация ответа..."):
                current_temp = 0.0 if formality == "🛡️ Строгий (только контекст)" else 0.1

                current_prompt = PROMPT_HARD if formality == "🛡️ Строгий (только контекст)" else PROMPT_DEFAULT
                generation_chain = current_prompt | llm | StrOutputParser()


                # Передаём температуру через config
                result = generation_chain.invoke({
                    "context": context,
                    "question": prompt_text,
                    "history": history_text,
                    "last_document": last_doc
                    },
                    config={"temperature": current_temp}
                )
                #clean_result = re.sub(r'<think>.*?</think>', '', result, flags=re.DOTALL).strip()
                #clean_result = re.sub(r'\n\s*\n', '\n', clean_result).strip()
                clean_result = clean_think_tags(result)
                if clean_result.startswith("Ответ:"): clean_result = clean_result[len("Ответ:"):].strip()

            badge_class = "mode-hard" if formality == "🛡️ Строгий (только контекст)" else "mode-def"
            st.markdown(f'<span class="mode-badge {badge_class}">{formality}</span>', unsafe_allow_html=True)
            st.markdown(clean_result)

            sources_data = []
            if docs:
                st.markdown("---\n**📚 Найденные документы:**")
                for i, doc in enumerate(docs[:top_k_retrieval], 1):
                    source_text = " ".join(doc.page_content.split())
                    with st.expander(f"{i}. {doc.metadata.get('source', 'Неизвестный источник')}"):
                        st.text(source_text)
                    sources_data.append({'source': doc.metadata.get('source'), 'content': source_text})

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
                "sources": [s['source'] for s in sources_data],
                "context_length_chars": len(context),
                "history_length": len(st.session_state.messages)
            }
            log_interaction(log_data)

            # Обновляем якорь контекста
            if agent_mode:
                st.session_state.last_document = agent_mode
            elif docs:
                # Берём самый частый источник из найденных
                from collections import Counter
                sources = [doc.metadata.get('source', '') for doc in docs]
                most_common = Counter(sources).most_common(1)[0][0]
                if most_common:
                    st.session_state.last_document = most_common

        except Exception as e:
            st.error(f"❌ Ошибка: {str(e)}")
