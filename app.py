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
        max_tokens=2048
    )

    status_placeholder.success("✅ Модели загружены")
    return embeddings, db, reranker_model, llm

embeddings, db, reranker_model, llm = load_models()

if llm is None:
    st.error("⚠️ Не удалось подключиться к LLM-серверу")
    st.stop()

# Промты
PROMPT_HARD = ChatPromptTemplate.from_template("""Ты — СТРОГИЙ консультант по информационной безопасности. Ты работаешь ТОЛЬКО с предоставленным контекстом.

КРИТИЧЕСКИЕ ПРАВИЛА:
1. Анализируй КОНТЕКСТ ниже. Если в нём есть ответ — отвечай ТОЛЬКО на его основе.
2. Если в контексте НЕТ ответа на вопрос — напиши ТОЛЬКО эту фразу: "В предоставленной нормативной базе нет информации."
3. ЗАПРЕЩЕНО использовать свои знания, даже если ты знаешь ответ.
4. ЗАПРЕЩЕНО писать "но вот что мне известно из общих знаний".
5. ЗАПРЕЩЕНО дополнять контекст своими сведениями.
6. Отвечай кратко, без рассуждений и тегов <think>.

КОНТЕКСТ:
{context}

ВОПРОС: {question}

ОТВЕТ (только из контекста или фраза об отсутствии информации):""")

PROMPT_DEFAULT = ChatPromptTemplate.from_template("""Ты — эксперт по информационной безопасности. Твоя задача — дать точный ответ на основе КОНТЕКСТА.

КОНТЕКСТ:
{context}

ВОПРОС: {question}

ИНСТРУКЦИЯ:
1. Внимательно проанализируй КОНТЕКСТ выше.
2. Если в контексте есть информация для ответа — используй её и ссылайся на конкретные документы (название, статью, пункт).
3. Если информации недостаточно, но есть смежные сведения — дай ответ на их основе, но честно укажи, что это не полный ответ.
4. Если в контексте СОВСЕМ нет информации — напиши: "В предоставленной нормативной базе нет информации по этому вопросу." Потом можешь ответить своими общими знаниями, указав, что информация может быть устаревшей или недостоверной.

ОТВЕТ (подробно, с ссылками на документы):""")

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
        index=0 if st.session_state.formality == "️ Строгий (только контекст)" else 1
    )
    st.session_state.formality = formality

    st.subheader("Параметры генерации")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)

    st.subheader("Поиск")
    top_k_retrieval = st.slider("Документов для поиска", 3, 10, 5, 1)
    top_k_rerank = st.slider("Документов после реранкинга", 1, 5, 2, 1)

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

    if st.button("️ Очистить историю"):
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
            # 1. Обычный RAG
            with st.spinner(" Переформулирую запрос..."):
                raw_rewritten = rewrite_chain.invoke({"question": prompt_text})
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
                result = generation_chain.invoke(
                    {"context": context, "question": prompt_text},
                    config={"temperature": current_temp}
                )
                clean_result = re.sub(r'<think>.*?</think>', '', result, flags=re.DOTALL).strip()
                clean_result = re.sub(r'\n\s*\n', '\n', clean_result).strip()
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

        except Exception as e:
            st.error(f"❌ Ошибка: {str(e)}")
