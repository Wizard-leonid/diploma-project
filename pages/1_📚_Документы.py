import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

st.set_page_config(page_title="Документы", page_icon="📚", layout="wide")

st.markdown("""
<style>
    /* Исправляем цвета для тёмной темы */
    .doc-card {
        background-color: #1f2937;
        border: 1px solid #374151;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .doc-title {
        font-weight: 600;
        font-size: 1.1rem;
        color: #e5e7eb;
        margin-bottom: 0.5rem;
    }
    .doc-meta {
        font-size: 0.875rem;
        color: #9ca3af;
    }
    .chunk-content {
        background-color: #111827;
        border: 1px solid #374151;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
        color: #d1d5db;
        font-size: 0.875rem;
        white-space: pre-wrap;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        line-height: 1.6;
    }
    .chunk-header {
        background-color: #374151;
        color: #f9fafb;
        padding: 0.5rem 1rem;
        border-radius: 0.375rem;
        margin-bottom: 0.5rem;
        font-weight: 600;
    }
    .chunk-badge {
        display: inline-block;
        background-color: #3b82f6;
        color: white;
        padding: 0.125rem 0.5rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        margin-right: 0.5rem;
    }
    /* Исправляем заголовки для тёмной темы */
    h1, h2, h3, h4, h5, h6 {
        color: #f9fafb !important;
    }
    /* Исправляем текст в expander */
    .streamlit-expanderHeader {
        color: #e5e7eb !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("📚 База нормативных документов")
st.markdown("Просмотр всех документов и их фрагментов из векторной базы")

@st.cache_resource
def load_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    return Chroma(persist_directory="./chroma_db_legal_advanced", embedding_function=embeddings)

try:
    db = load_db()
    collection = db._collection
    all_docs = collection.get()
except Exception as e:
    st.error(f"❌ Ошибка загрузки базы: {e}")
    st.stop()

docs_by_source = {}
for i, meta in enumerate(all_docs['metadatas']):
    source = meta.get('source', 'Неизвестный источник')
    if source not in docs_by_source:
        docs_by_source[source] = []
    docs_by_source[source].append({
        'id': all_docs['ids'][i],
        'content': all_docs['documents'][i],
        'metadata': meta
    })

sources = sorted(docs_by_source.keys())

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Всего документов", len(sources))
with col2:
    st.metric("Всего чанков", len(all_docs['ids']))
with col3:
    avg_chunks = len(all_docs['ids']) // len(sources) if sources else 0
    st.metric("Среднее чанков на документ", avg_chunks)

st.markdown("---")

# Поиск и фильтры
col1, col2 = st.columns([3, 1])
with col1:
    search_query = st.text_input("🔍 Поиск по названию документа", placeholder="Введите часть названия...")
with col2:
    sort_order = st.selectbox("Сортировка", ["По имени (А-Я)", "По имени (Я-А)", "По количеству чанков"])

# Фильтрация
filtered_sources = sources
if search_query:
    filtered_sources = [s for s in filtered_sources if search_query.lower() in s.lower()]

# Сортировка
if sort_order == "По имени (А-Я)":
    filtered_sources = sorted(filtered_sources)
elif sort_order == "По имени (Я-А)":
    filtered_sources = sorted(filtered_sources, reverse=True)
elif sort_order == "По количеству чанков":
    filtered_sources = sorted(filtered_sources, key=lambda x: len(docs_by_source[x]), reverse=True)

# Список документов
if not filtered_sources:
    st.warning("📭 Документы не найдены")
else:
    st.markdown(f"### Найдено документов: {len(filtered_sources)}")

    for source in filtered_sources:
        chunks = docs_by_source[source]

        # Определяем тип документа по расширению
        file_ext = "📄"
        if ".pdf" in source.lower():
            file_ext = "📕"
        elif ".doc" in source.lower() or ".docx" in source.lower():
            file_ext = ""
        elif ".rtf" in source.lower():
            file_ext = ""
        elif ".txt" in source.lower():
            file_ext = "📃"

        with st.expander(f"{file_ext} {source} ({len(chunks)} чанков)", expanded=False):
            st.markdown(f"**Источник:** {source}")
            st.markdown(f"**Количество фрагментов:** {len(chunks)}")
            st.markdown("---")

            # Показываем все чанки с нумерацией
            for j, chunk in enumerate(chunks, 1):
                st.markdown(f'<div class="chunk-header">Фрагмент {j}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="chunk-content">{chunk["content"]}</div>', unsafe_allow_html=True)

            # Кнопка "Показать все" для больших документов
            if len(chunks) > 10:
                st.info(f"💡 Показано все {len(chunks)} фрагментов")
