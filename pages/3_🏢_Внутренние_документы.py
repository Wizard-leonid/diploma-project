import html
import sys
from pathlib import Path

import streamlit as st

# Страница лежит в pages/, а модуль реестра - в корне проекта.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import internal_docs as registry

st.set_page_config(
    page_title="Внутренние документы",
    page_icon="🏢",
    layout="wide"
)

INTERNAL_COLOR = "#0f766e"
TYPE_ICONS = {
    "Политика": "🗂️",
    "Регламент": "⚙️",
    "Инструкция": "📝",
    "Положение": "📕",
    "Приказ": "📋",
    "Методика": "📘",
    "Стандарт организации": "🧾",
    "План": "🗓️",
    "Документ": "📄",
}

# Номер версии входит в ключ виджета загрузки. Меняя его, мы сбрасываем
# выбранные файлы: иначе Streamlit держит их в виджете и после регистрации
# документа форма появляется снова.
if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0


def badge(text: str, icon: str, background: str, foreground: str = "white") -> str:
    """Плашка с экранированием: названия документов вводит пользователь."""
    return (
        f'<span style="background-color:{background};color:{foreground};'
        f'padding:0.15rem 0.5rem;border-radius:0.375rem;font-size:0.75rem;'
        f'margin-right:0.4rem;">{html.escape(icon)} {html.escape(text)}</span>'
    )


def status_markup(status: str) -> str:
    if status == "indexed":
        return "✅ в базе"
    if status == "changed":
        return "🔁 изменился, нужна переиндексация"
    return "⏳ ожидает индексации"


st.title("🏢 Внутренние документы")
st.markdown(
    "Политики, инструкции, регламенты и приказы организации. Файлы сохраняются "
    "в папку `legal_docs`, сведения о них - в реестр документов. После индексации "
    "консультант отвечает по этим документам так же, как по нормативным актам."
)

internal_documents = registry.get_internal_documents()
indexed_count = sum(1 for doc in internal_documents if registry.index_status(doc) == "indexed")
pending_upload_count = len(registry.list_pending())

metric_left, metric_middle, metric_right = st.columns(3)
metric_left.metric("Внутренних документов", len(internal_documents))
metric_middle.metric("В базе", indexed_count)
metric_right.metric("Ожидают оформления", pending_upload_count)

manifest_exists = registry.MANIFEST_FILE.exists()
if not manifest_exists:
    st.info(
        "Сведения о проиндексированных документах ещё не собраны. Они появятся "
        "после первого запуска индексации."
    )

# ---------------------------------------------------------------- загрузка

st.divider()
st.subheader("1. Загрузка файлов")
st.caption(
    "Поддерживаются PDF, DOC, DOCX, RTF, TXT, MD и HTML, до "
    f"{registry.MAX_FILE_BYTES // (1024 * 1024)} МБ на файл. Файл сначала попадает "
    "в промежуточную папку и добавляется в базу знаний только после того, как вы "
    "подтвердите его данные."
)

uploaded_files = st.file_uploader(
    "Выберите файлы",
    type=[extension.lstrip(".") for extension in sorted(registry.ALLOWED_EXTENSIONS)],
    accept_multiple_files=True,
    label_visibility="collapsed",
    key=f"internal_uploader_{st.session_state.uploader_version}"
)

if uploaded_files:
    new_files = 0
    for uploaded in uploaded_files:
        try:
            _, created = registry.store_upload(uploaded.name, uploaded.getvalue())
            if created:
                new_files += 1
        except ValueError as error:
            st.error(f"{uploaded.name}: {error}")

    if new_files:
        st.success(f"Добавлено файлов: {new_files}. Заполните данные ниже.")

# ---------------------------------------------------------------- метаданные

st.divider()
st.subheader("2. Оформление метаданных")

pending_files = registry.list_pending()
if not pending_files:
    st.info("Нет файлов, ожидающих оформления.")
else:
    st.caption(
        "Поля заполнены по имени файла. Обязательно проверьте их: тип, номер, дату "
        "и название программа угадывает приблизительно, а от них зависит, как "
        "документ будет находиться и цитироваться."
    )

    taken_ids = registry.existing_source_ids()
    known_hashes = registry.existing_hashes()
    category_options = registry.existing_categories()

    for item in pending_files:
        stored_path = item["path"]
        original_name = item["original_name"]
        digest = item["hash"][:12]
        size_mb = item["size"] / (1024 * 1024)

        type_code, type_label = registry.guess_doc_type(original_name)
        number_guess = registry.extract_doc_number(original_name)
        date_guess = registry.extract_doc_date(original_name)
        title_guess = Path(original_name).stem.replace("_", " ").replace("-", " ").strip()
        source_id_guess = registry.build_source_id(
            type_code, number_guess, date_guess, title_guess, taken_ids
        )

        with st.expander(f"📄 {original_name} ({size_mb:.2f} МБ)", expanded=True):
            preview = registry.read_text_preview(stored_path)
            if preview:
                with st.popover("Показать начало документа"):
                    st.text(preview)

            with st.form(key=f"meta_{digest}"):
                left, right = st.columns(2)

                with left:
                    short_name = st.text_input(
                        "Короткое название",
                        value=title_guess,
                        help="Показывается в источниках ответа и в списке документов."
                    )
                    type_labels = list(registry.DOC_TYPE_LABELS.values())
                    type_index = type_labels.index(type_label) if type_label in type_labels else 0
                    doc_type = st.selectbox("Тип документа", type_labels, index=type_index)
                    doc_number = st.text_input("Номер", value=number_guess)
                    doc_date = st.text_input(
                        "Дата",
                        value=date_guess,
                        placeholder="ГГГГ-ММ-ДД",
                        help="Оставьте пустым, если у документа нет даты."
                    )

                with right:
                    source_id = st.text_input(
                        "Идентификатор документа",
                        value=source_id_guess,
                        help="Используется как имя файла и как ключ записи. "
                             "Менять не обязательно."
                    )
                    categories = st.multiselect(
                        "Категории",
                        options=category_options,
                        default=[registry.DEFAULT_CATEGORY]
                    )
                    extra_categories = st.text_input(
                        "Добавить категории через запятую",
                        value="",
                        help="Например: доступ, пароли, инциденты."
                    )
                    source_name = st.text_area(
                        "Полное название",
                        value=title_guess,
                        height=80,
                        help="Название так, как оно написано в самом документе."
                    )

                submitted = st.form_submit_button("Зарегистрировать", type="primary")

            if submitted:
                chosen_categories = list(categories)
                chosen_categories += [
                    part.strip() for part in extra_categories.split(",") if part.strip()
                ]

                entry = registry.make_entry(
                    source_id=source_id.strip().lower(),
                    short_name=short_name,
                    source_name=source_name,
                    doc_type=doc_type,
                    doc_number=doc_number,
                    doc_date=doc_date.strip(),
                    categories=chosen_categories,
                    stored_path=stored_path
                )

                errors = registry.validate_entry(entry, taken_ids, known_hashes)
                if errors:
                    for error in errors:
                        st.error(error)
                else:
                    registry.register_document(stored_path, entry)
                    # Сбрасываем виджет загрузки, иначе он вернёт файл обратно
                    # в очередь при следующем перезапуске страницы.
                    st.session_state.uploader_version += 1
                    st.rerun()

            if st.button("Удалить файл", key=f"drop_{digest}"):
                registry.delete_pending(stored_path)
                st.rerun()

# ---------------------------------------------------------------- реестр

st.divider()
st.subheader("3. Реестр внутренних документов")

if not internal_documents:
    st.info("Внутренних документов пока нет.")
else:
    for document in internal_documents:
        status = registry.index_status(document)
        file_path = Path(document.get("local_path", ""))
        file_missing = not file_path.is_file()

        issuer_badge = badge("Внутренний документ", "🏢", INTERNAL_COLOR)
        type_icon = TYPE_ICONS.get(document.get("doc_type", ""), "📄")
        type_badge = badge(document.get("doc_type", "Документ"), type_icon, "#e5e7eb", "#374151")

        st.markdown(
            f"{issuer_badge}{type_badge} **{html.escape(document.get('short_name', ''))}** "
            f"&nbsp; <small>{status_markup(status)}</small>",
            unsafe_allow_html=True
        )

        if file_missing:
            st.warning(f"Файл не найден на диске: {document.get('local_path')}")

        with st.expander("Подробности и удаление"):
            st.markdown(f"**Полное название:** {document.get('source_name', '')}")
            st.markdown(f"**Идентификатор:** `{document.get('source_id', '')}`")
            st.markdown(f"**Номер:** {document.get('doc_number') or 'не указан'}")
            st.markdown(f"**Дата:** {document.get('doc_date') or 'не указана'}")
            st.markdown(
                f"**Категории:** {', '.join(document.get('categories', [])) or 'нет'}"
            )
            st.markdown(f"**Файл:** `{document.get('local_path', '')}`")
            st.markdown(f"**Добавлен:** {document.get('last_checked', 'неизвестно')}")

            st.divider()
            st.caption(
                "Удаление убирает документ из реестра и файл из папки. "
                "В базе знаний он останется до следующей индексации."
            )
            confirm = st.checkbox(
                "Подтверждаю удаление",
                key=f"confirm_del_{document.get('source_id')}"
            )
            if st.button("Удалить документ", key=f"del_{document.get('source_id')}"):
                if not confirm:
                    st.warning("Поставьте галочку подтверждения.")
                elif registry.delete_internal_document(document.get("source_id", "")):
                    st.success("Документ удалён.")
                    st.rerun()

# ---------------------------------------------------------------- индексация

st.divider()
st.subheader("4. Индексация")
st.markdown(
    "Индексация проводится через терминал и занимает время, по умолчанию "
    "использует ресурсы GPU. Запускайте её из корня проекта после добавления "
    "или изменения документов."
)

st.code("python ingest.py", language="bash")
st.caption(
    "База знаний пересобирается целиком. Пока индексация не выполнена, "
    "консультант новые документы не видит."
)

if registry.pending_index_count():
    st.warning(
        f"Документов, ожидающих индексации: {registry.pending_index_count()}. "
        "Запустите индексацию, чтобы консультант их увидел."
    )
