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
</style>
""", unsafe_allow_html=True)

# Проверка подключения к модели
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
        max_tokens=2048
    )

    status_placeholder.success("✅ Модели загружены")
    return embeddings, db, reranker_model, llm

embeddings, db, reranker_model, llm = load_models()

if llm is None:
    st.error("️ Не удалось подключиться к LLM-серверу")
    st.stop()

# Промты
PROMPT_HARD = ChatPromptTemplate.from_template("""Ты — строгий консультант по информационной безопасности. Отвечай КРАТКО и ТОЧНО исключительно на основе Контекста.

ПРАВИЛА:
1. Отвечай СРАЗУ, без рассуждений и тегов <think>.
2. Если в контексте есть ответ — сформулируй его чётко и сошлись на статью/пункт.
3. Если ответа нет — напиши: "В предоставленной нормативной базе нет информации."
4. СТРОГО ЗАПРЕЩЕНО использовать общие знания.

Контекст:
{context}

Вопрос: {question}

Ответ:""")

PROMPT_DEFAULT = ChatPromptTemplate.from_template("""Ты — консультант по информационной безопасности. Отвечай точно и полезно на основе Контекста.

ПРАВИЛА:
1. Отвечай сразу, без тегов <think>.
2. Если в контексте есть ответ — сформулируй его чётко и сошлись на статью/пункт.
3. Если ответа нет, напиши: "В предоставленной нормативной базе я не нашёл информацию, но вот что мне известно из общих знаний:" и дай аккуратный ответ.
4. Обязательно уточни, что общие знания могут отличаться от актуальных норм.

Контекст:
{context}

Вопрос: {question}

Ответ:""")

# Вспомогательные функции
def format_docs(docs):
    if not docs: return "Контекст не найден."
    safe_docs, total_chars = [], 0
    MAX_TOTAL_CHARS = 12000

    for doc in docs:
        source = doc.metadata.get('source', 'Неизвестный источник')
        content = doc.page_content
        if len(content) > 6000: content = content[:6000] + "\n\n... [текст обрезан]"
        formatted = f"[{source}]\n{content}"

        if total_chars + len(formatted) <= MAX_TOTAL_CHARS:
            safe_docs.append(formatted)
            total_chars += len(formatted)
        else:
            remaining = MAX_TOTAL_CHARS - total_chars
            if remaining > 100: safe_docs.append(formatted[:remaining] + "\n\n... [контекст обрезан]")
            break
    return "\n\n".join(safe_docs)

def rerank_docs(docs, query, reranker_model, top_k=2):
    if not docs: return []
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker_model.predict(pairs)
    scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in scored_docs[:top_k]]

# Цепочка перезаписи запроса для поиска
query_rewrite_prompt = ChatPromptTemplate.from_template("""Ты — помощник для поиска по юридическим документам. Преобразуй вопрос пользователя в ПОИСКОВЫЙ ЗАПРОС.
Вопрос пользователя: {question}
Поисковый запрос (только ключевые слова):""")
rewrite_chain = query_rewrite_prompt | llm | StrOutputParser()

# Сессия
if "messages" not in st.session_state: st.session_state.messages = []
if "formality" not in st.session_state: st.session_state.formality = "🛡️ Строгий (только контекст)"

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

    # Блок со статистикой БД
    st.markdown("---")
    st.subheader("📊 Статистика базы")

    # Инициализация состояния
    if "show_db_info" not in st.session_state:
        st.session_state.show_db_info = False

    toggle_label = " Скрыть информацию о базе" if st.session_state.show_db_info else "🔍 Показать информацию о базе"
    if st.button(toggle_label):
        st.session_state.show_db_info = not st.session_state.show_db_info
        st.rerun()

    # Показываем статистику только если включено
    if st.session_state.show_db_info:
        try:
            collection = db._collection
            all_docs = collection.get()
            sources = set()
            for meta in all_docs['metadatas']:
                sources.add(meta.get('source', 'Unknown'))
            total_chunks = len(all_docs['ids'])

            st.success(f"✅ Всего документов: **{len(sources)}**")
            st.info(f"📄 Всего чанков: **{total_chunks}**")

            st.markdown("---")
            st.page_link("pages/1_📚_Документы.py", label="📚 Просмотреть все документы", icon="📚")

        except Exception as e:
            st.error(f"Ошибка: {e}")

    if st.button("🗑️ Очистить историю"):
        st.session_state.messages = []
        st.rerun()

# Основной интерфейс
st.markdown('<h1 class="main-header">🛡️ ИБ-Консультант</h1>', unsafe_allow_html=True)
st.markdown("Интеллектуальная система анализа нормативных документов по информационной безопасности")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "style" in message:
            badge_class = "mode-hard" if "Строгий" in message["style"] else "mode-def"
            st.markdown(f'<span class="mode-badge {badge_class}">{message["style"]}</span>', unsafe_allow_html=True)

        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            st.markdown("---\n**📚 Источники:**")
            for i, source in enumerate(message["sources"], 1):
                with st.expander(f"{i}. {source['source']}"):
                    st.text(source['content'])

if prompt_text := st.chat_input("Задайте вопрос по нормативным документам..."):
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"): st.markdown(prompt_text)

    with st.chat_message("assistant"):
        try:
            with st.spinner("🔄 Переформулирую запрос..."):
                raw_rewritten = rewrite_chain.invoke({"question": prompt_text})
                clean_rewritten = re.sub(r'<think>.*?</think>', '', raw_rewritten, flags=re.DOTALL).strip()
                if "Поисковый запрос:" in clean_rewritten:
                    clean_rewritten = clean_rewritten.split("Поисковый запрос:")[-1].strip()

            with st.spinner(" Поиск и реранкинг..."):
                docs = db.as_retriever(search_kwargs={"k": top_k_retrieval}).invoke(clean_rewritten)
                reranked_docs = rerank_docs(docs, prompt_text, reranker_model, top_k_rerank)
                context = format_docs(reranked_docs)

            with st.spinner("⚡ Генерация ответа..."):
                current_prompt = PROMPT_HARD if formality == "🛡️ Строгий (только контекст)" else PROMPT_DEFAULT
                generation_chain = current_prompt | llm | StrOutputParser()

                result = generation_chain.invoke({"context": context, "question": prompt_text})
                clean_result = re.sub(r'<think>.*?</think>', '', result, flags=re.DOTALL).strip()
                clean_result = re.sub(r'\n\s*\n', '\n', clean_result).strip()
                if clean_result.startswith("Ответ:"): clean_result = clean_result[len("Ответ:"):].strip()

            badge_class = "mode-hard" if formality == "🛡️ Строгий (только контекст)" else "mode-def"
            st.markdown(f'<span class="mode-badge {badge_class}">{formality}</span>', unsafe_allow_html=True)
            st.markdown(clean_result)

            sources_data = []
            if docs:
                st.markdown("---\n** Найденные документы:**")
                for i, doc in enumerate(docs[:top_k_retrieval], 1):
                    source_text = " ".join(doc.page_content.split())
                    with st.expander(f"{i}. {doc.metadata.get('source', 'Неизвестный источник')}"):
                        st.text(source_text)
                    sources_data.append({'source': doc.metadata.get('source'), 'content': source_text})

            st.session_state.messages.append({
                "role": "assistant",
                "content": clean_result,
                "sources": sources_data,
                "style": formality
            })

        except Exception as e:
            st.error(f"❌ Ошибка: {str(e)}")
