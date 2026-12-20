import streamlit as st
import html
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import json
from pathlib import Path
import os

# Конфигурация
st.set_page_config(page_title="Документы", page_icon="📚", layout="wide")

# Инициализация лимита отображения в сессии
if "display_limit" not in st.session_state:
    st.session_state.display_limit = 20  # Показываем по 20 документов за раз

# CSS
st.markdown("""
<style>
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
.outdated-warning {
    background-color: #fef2f2;
    border: 1px solid #ef4444;
    border-radius: 0.5rem;
    padding: 0.75rem;
    margin: 0.5rem 0;
    color: #991b1b;
    font-size: 0.875rem;
}
.filter-tag {
    display: inline-block;
    background-color: #3b82f6;
    color: white;
    padding: 0.25rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    margin: 0.25rem;
    cursor: pointer;
}
.filter-tag.active {
    background-color: #1e40af;
}
/* Цвет заголовков не задаём: при тёмной теме он должен быть светлым,
   иначе текст сливается с фоном. */
h1, h2, h3, h4, h5, h6 {
    color: inherit;
}
.streamlit-expanderHeader {
    color: #e5e7eb !important;
}
</style>
""", unsafe_allow_html=True)

# Цвета и иконки
ISSUER_COLORS = {
    'fstek': {'bg': '#3b82f6', 'text': 'white', 'icon': '🛡️', 'name': 'ФСТЭК России'},
    'government': {'bg': '#ef4444', 'text': 'white', 'icon': '🏛️', 'name': 'Правительство РФ'},
    'rf': {'bg': '#10b981', 'text': 'white', 'icon': '⚖️', 'name': 'Российская Федерация'},
    'president': {'bg': '#f59e0b', 'text': 'white', 'icon': '👑', 'name': 'Президент РФ'},
    'rosstandart': {'bg': '#8b5cf6', 'text': 'white', 'icon': '📏', 'name': 'Росстандарт'},
    'fsb': {'bg': '#1e3a5f', 'text': 'white', 'icon': '🔐', 'name': 'ФСБ России'},
    'regulator': {'bg': '#0ea5e9', 'text': 'white', 'icon': '🧭', 'name': 'Справочник'},
    'internal': {'bg': '#0f766e', 'text': 'white', 'icon': '🏢', 'name': 'Внутренний документ'},
    'digital': {'bg': '#2563eb', 'text': 'white', 'icon': '📡', 'name': 'Минцифры России'},
    'rkn': {'bg': '#dc2626', 'text': 'white', 'icon': '👁️', 'name': 'Роскомнадзор'},
    'cbr': {'bg': '#059669', 'text': 'white', 'icon': '🏦', 'name': 'Банк России'},
    'minpromtorg': {'bg': '#7c3aed', 'text': 'white', 'icon': '🏭', 'name': 'Минпромторг России'},
    'mintrans': {'bg': '#0891b2', 'text': 'white', 'icon': '🚚', 'name': 'Минтранс России'},
    'minenergo': {'bg': '#ca8a04', 'text': 'white', 'icon': '⚡', 'name': 'Минэнерго России'},
    'sk': {'bg': '#1d4ed8', 'text': 'white', 'icon': '⚔️', 'name': 'Следственный комитет'},
    'vs': {'bg': '#6d28d9', 'text': 'white', 'icon': '🏛️', 'name': 'Верховный Суд'},
    'fapsi': {'bg': '#334155', 'text': 'white', 'icon': '🗝️', 'name': 'ФАПСИ'},
    'unknown': {'bg': '#6b7280', 'text': 'white', 'icon': '📄', 'name': 'Неизвестно'}
}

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
    doc_type = str(meta.get('doc_type', '') or '')
    is_outdated = meta.get('is_outdated', False)

    issuer_info = ISSUER_COLORS.get(issuer_code, ISSUER_COLORS['unknown'])
    doc_icon = DOC_TYPE_ICONS.get(doc_type, '📄')

    badge_html = f'<span style="background-color: {issuer_info["bg"]}; color: {issuer_info["text"]}; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{issuer_info["icon"]} {issuer_info["name"]}</span>'
    badge_html += f'<span style="background-color: #e5e7eb; color: #374151; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{doc_icon} {html.escape(doc_type)}</span>'
    if is_outdated:
        badge_html += '<span style="background-color: #fca5a5; color: #991b1b; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem;">⚠️ УСТАРЕЛ</span>'
    return badge_html

# Заголовок
st.title("📚 База нормативных документов")
st.markdown("Просмотр всех документов с цветовой кодировкой по издателям")

# Загрузка базы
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

# Группировка по источникам
docs_by_source = {}
for i, meta in enumerate(all_docs['metadatas']):
    source_id = meta.get('source_id', 'unknown')
    if source_id not in docs_by_source:
        docs_by_source[source_id] = {
            'metadata': meta,
            'chunks': []
        }
    docs_by_source[source_id]['chunks'].append({
        'id': all_docs['ids'][i],
        'content': all_docs['documents'][i]
    })

sources = sorted(docs_by_source.keys())

# Статистика
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Всего документов", len(sources))
with col2:
    st.metric("Всего чанков", len(all_docs['ids']))
with col3:
    outdated_count = sum(1 for s in sources if docs_by_source[s]['metadata'].get('is_outdated', False))
    st.metric("Устаревших", outdated_count)

st.markdown("---")

# Фильтры
st.subheader("🔍 Фильтры")

# Фильтр по издателю
issuer_codes = list(set([docs_by_source[s]['metadata'].get('issuer_code', 'unknown') for s in sources]))
selected_issuers = st.multiselect(
    "Издатель",
    options=issuer_codes,
    default=issuer_codes,
    format_func=lambda x: f"{ISSUER_COLORS.get(x, ISSUER_COLORS['unknown'])['icon']} {ISSUER_COLORS.get(x, ISSUER_COLORS['unknown'])['name']}"
)

# Фильтр по типу документа
doc_types = list(set([docs_by_source[s]['metadata'].get('doc_type', 'Неизвестно') for s in sources]))
selected_types = st.multiselect(
    "Тип документа",
    options=doc_types,
    default=doc_types,
    format_func=lambda x: f"{DOC_TYPE_ICONS.get(x, '📄')} {x}"
)

# Фильтр по статусу
status_filter = st.radio(
    "Статус",
    ["Все", "Действующие", "Устаревшие"],
    horizontal=True
)

# Фильтр по категориям
all_categories = set()
for s in sources:
    cats = docs_by_source[s]['metadata'].get('categories', [])
    all_categories.update(cats)
selected_categories = st.multiselect(
    "Категории",
    options=sorted(all_categories),
    default=[]
)

# Поиск по названию
search_query = st.text_input("🔍 Поиск по названию", placeholder="Введите часть названия...")

# Применяем фильтры
filtered_sources = []
for source_id in sources:
    meta = docs_by_source[source_id]['metadata']

    if meta.get('issuer_code', 'unknown') not in selected_issuers:
        continue
    if meta.get('doc_type', 'Неизвестно') not in selected_types:
        continue

    is_outdated = meta.get('is_outdated', False)
    if status_filter == "Действующие" and is_outdated:
        continue
    if status_filter == "Устаревшие" and not is_outdated:
        continue

    if selected_categories:
        doc_cats = set(meta.get('categories', []))
        if not doc_cats.intersection(set(selected_categories)):
            continue

    if search_query:
        short_name = meta.get('short_name', '').lower()
        source_name = meta.get('source_name', '').lower()
        if search_query.lower() not in short_name and search_query.lower() not in source_name:
            continue

    filtered_sources.append(source_id)

# Сортировка
sort_order = st.selectbox("Сортировка", ["По дате (новые)", "По дате (старые)", "По имени (А-Я)", "По имени (Я-А)"])

if sort_order == "По дате (новые)":
    filtered_sources.sort(key=lambda x: docs_by_source[x]['metadata'].get('doc_date', ''), reverse=True)
elif sort_order == "По дате (старые)":
    filtered_sources.sort(key=lambda x: docs_by_source[x]['metadata'].get('doc_date', ''))
elif sort_order == "По имени (А-Я)":
    filtered_sources.sort(key=lambda x: docs_by_source[x]['metadata'].get('short_name', ''))
elif sort_order == "По имени (Я-А)":
    filtered_sources.sort(key=lambda x: docs_by_source[x]['metadata'].get('short_name', ''), reverse=True)

# Если фильтры изменились и документов стало меньше текущего лимита, сбрасываем лимит
if len(filtered_sources) < st.session_state.display_limit and st.session_state.display_limit > 20:
    st.session_state.display_limit = 20

# Пагинация: показываем только часть документов
display_sources = filtered_sources[:st.session_state.display_limit]

# Список документов
if not filtered_sources:
    st.warning("📭 Документы не найдены")
else:
    st.markdown(f"### Показано {len(display_sources)} из {len(filtered_sources)} документов")

    for source_id in display_sources:
        doc_data = docs_by_source[source_id]
        meta = doc_data['metadata']
        chunks = doc_data['chunks']

        # Получаем бейджи
        badges = get_doc_badge(meta)

        # Формируем заголовок
        short_name = meta.get('short_name', source_id)
        is_outdated = meta.get('is_outdated', False)
        outdated_marker = " ⚠️" if is_outdated else ""

        st.markdown(f"{badges} **{html.escape(str(short_name))}**{outdated_marker} ({len(chunks)} чанков)", unsafe_allow_html=True)

        with st.expander("📄 Показать содержимое", expanded=False):
            # Полная информация
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Полное название:** {meta.get('source_name', 'Неизвестно')}")
                st.markdown(f"**Номер:** {meta.get('doc_number', 'Не указан')}")
                st.markdown(f"**Дата:** {meta.get('doc_date', 'Не указана')}")
            with col2:
                st.markdown(f"**Издатель:** {meta.get('issuer', 'Неизвестно')}")
                st.markdown(f"**Тип:** {meta.get('doc_type', 'Неизвестно')}")
                st.markdown(f"**Статус:** {meta.get('status', 'неизвестно')}")

            if meta.get('categories'):
                st.markdown(f"**Категории:** {', '.join(meta.get('categories', []))}")

            if meta.get('url'):
                st.markdown(f"**URL:** [Открыть на сайте]({meta.get('url')})")

            # Предупреждение об устаревании
            if is_outdated:
                st.markdown(f'<div class="outdated-warning">⚠️ Документ утратил силу. {html.escape(str(meta.get("outdated_reason", "")))}</div>', unsafe_allow_html=True)
                if meta.get('superseded_by'):
                    st.markdown(f"**Заменён на:** {meta.get('superseded_by')}")

            st.markdown("---")

            # Режимы просмотра
            view_mode = st.radio(
                "Режим просмотра",
                ["📄 Чанки (текст)", "📕 PDF (оригинал)"],
                horizontal=True,
                key=f"view_{source_id}"
            )

            if view_mode == "📄 Чанки (текст)":
                # Показ чанков
                for j, chunk in enumerate(chunks, 1):
                    st.markdown(f'<div class="chunk-header">Фрагмент {j}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="chunk-content">{html.escape(str(chunk["content"]))}</div>', unsafe_allow_html=True)

            else:
                # Показ PDF
                pdf_path = Path(f"./legal_docs/{source_id}.pdf")

                if pdf_path.exists():
                    file_size_mb = pdf_path.stat().st_size / (1024 * 1024)
                    st.info(f"📄 Размер файла: {file_size_mb:.2f} МБ")
                    try:
                        with open(pdf_path, "rb") as f:
                            st.pdf(f.read(), height=800)
                    except AttributeError:
                        st.warning("⚠️ Встроенный PDF-ридер недоступен.")
                        st.markdown(f"[📥 Скачать PDF](./legal_docs/{source_id}.pdf)")
                else:
                    st.error(f"❌ PDF файл не найден: {pdf_path}")

    st.markdown("---")

    # Управление пагинацией
    cols = st.columns([1, 2, 1])
    with cols[1]:
        if st.session_state.display_limit < len(filtered_sources):
            if st.button("📄 Показать ещё 20 документов", use_container_width=True):
                st.session_state.display_limit += 20
                st.rerun()
        else:
            if len(filtered_sources) > 20:
                if st.button("🔄 Сбросить и показать первые 20", use_container_width=True):
                    st.session_state.display_limit = 20
                    st.rerun()
