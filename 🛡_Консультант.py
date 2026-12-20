import os
import math
import time
import re
import uuid
import threading
import html
import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from rapidfuzz import fuzz, process
import json
import hashlib
from datetime import datetime
from pathlib import Path
import streamlit.components.v1 as components

# Пути в приложении и на страницах считаются от корня проекта, поэтому
# запускать Streamlit можно из любого каталога.
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)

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
    'digital': {'bg': '#2563eb', 'text': 'white', 'icon': '📡', 'name': 'Минцифры России'},
    'rkn': {'bg': '#dc2626', 'text': 'white', 'icon': '👁️', 'name': 'Роскомнадзор'},
    'cbr': {'bg': '#059669', 'text': 'white', 'icon': '🏦', 'name': 'Банк России'},
    'minpromtorg': {'bg': '#7c3aed', 'text': 'white', 'icon': '🏭', 'name': 'Минпромторг России'},
    'mintrans': {'bg': '#0891b2', 'text': 'white', 'icon': '🚚', 'name': 'Минтранс России'},
    'minenergo': {'bg': '#ca8a04', 'text': 'white', 'icon': '⚡', 'name': 'Минэнерго России'},
    'sk': {'bg': '#1d4ed8', 'text': 'white', 'icon': '⚔️', 'name': 'Следственный комитет'},
    'vs': {'bg': '#6d28d9', 'text': 'white', 'icon': '🏛️', 'name': 'Верховный Суд'},
    'internal': {'bg': '#0f766e', 'text': 'white', 'icon': '🏢', 'name': 'Документ организации'},
    'fapsi': {'bg': '#334155', 'text': 'white', 'icon': '🗝️', 'name': 'ФАПСИ'},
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
    doc_type = str(meta.get('doc_type', '') or '')
    is_outdated = meta.get('is_outdated', False)

    issuer_info = ISSUER_COLORS.get(issuer_code, ISSUER_COLORS['unknown'])
    doc_icon = DOC_TYPE_ICONS.get(doc_type, '📄')

    badge_html = f'<span style="background-color: {issuer_info["bg"]}; color: {issuer_info["text"]}; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{issuer_info["icon"]} {issuer_info["name"]}</span>'
    badge_html += f'<span style="background-color: #e5e7eb; color: #374151; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{doc_icon} {html.escape(doc_type)}</span>'
    if is_outdated:
        badge_html += '<span style="background-color: #fca5a5; color: #991b1b; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem;">⚠️ УСТАРЕЛ</span>'
    return badge_html

# Проверка подключения к LLM
def check_llm_server(base_url: str) -> bool:
    """Проверяет, отвечает ли сервер модели по адресу из LLM_BASE_URL."""
    try:
        import requests
        url = f"{base_url.rstrip('/')}/models"
        return requests.get(url, timeout=5).status_code == 200
    except Exception:
        return False

# Кэширование
@st.cache_resource
def load_models():
    status_placeholder = st.sidebar.empty()
    status_placeholder.info("🔄 Загрузка моделей...")

    llm_base_url = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")

    if not check_llm_server(llm_base_url):
        status_placeholder.error("❌ Нет связи с LLM-сервером")
        # Не возвращаем None: иначе Streamlit закэширует неудачную загрузку
        # и после запуска сервера модели понадобится перезапуск процесса.
        raise RuntimeError("сервер модели не отвечает")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    db = Chroma(persist_directory="./chroma_db_legal_advanced", embedding_function=embeddings)

    # Переранжировщик по умолчанию пытается занять видеокарту, а там уже
    # стоит сервер языковой модели: Qwen4 занимает около 13 ГБ из 16,
    # и загрузка падает с ошибкой нехватки памяти. Поэтому устройство
    # задаётся явно, а при неудаче выполняется откат на процессор.
    reranker_device = os.getenv("RERANKER_DEVICE", "").strip().lower()
    if not reranker_device:
        # Переранжировщику нужно около 3 ГБ. Если сервер модели занял
        # почти всю видеопамять, сразу идём на процессор: иначе модель
        # загрузится, но упадёт на первом же запросе.
        try:
            import torch as _torch
            free_gib = _torch.cuda.mem_get_info()[0] / 1024 ** 3 if _torch.cuda.is_available() else 0
        except Exception:
            free_gib = 0
        needed = float(os.getenv("RERANKER_MIN_FREE_GB", "4"))
        candidates = ["cuda", "cpu"] if free_gib >= needed else ["cpu"]
    else:
        candidates = [reranker_device]
    reranker_model = None
    for candidate in candidates:
        try:
            reranker_model = CrossEncoder('BAAI/bge-reranker-v2-m3', device=candidate)
            if candidate == "cpu":
                print("Переранжировщик работает на процессоре: на видеокарте нет места")
            break
        except (RuntimeError, MemoryError, ValueError, AssertionError) as error:
            if "memory" not in str(error).lower() and candidate != "cpu":
                # Ошибка не связана с памятью: переходим к следующему варианту
                continue
    if reranker_model is None:
        reranker_model = CrossEncoder('BAAI/bge-reranker-v2-m3', device="cpu")

    llm = ChatOpenAI(
        openai_api_key="EMPTY",
        openai_api_base=llm_base_url,
        model_name="qwen",
        temperature=0.1,
        max_tokens=3000,
        extra_body=({"chat_template_kwargs": {"enable_thinking": False}}
                    if os.getenv("LLM_NO_THINK", "1") == "1" else None)
    )

    status_placeholder.success("✅ Модели загружены")
    return embeddings, db, reranker_model, llm

try:
    embeddings, db, reranker_model, llm = load_models()
except RuntimeError as error:
    st.error(f"⚠️ Не удалось подключиться к LLM-серверу: {error}")
    st.stop()

# Настройка логирования
def _write_json_atomic(path: Path, payload: dict):
    """Пишет JSON через временный файл, чтобы не оставить обрезанный лог."""
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


_LOG_LOCK = threading.Lock()


def get_client_ip():
    """Возвращает адрес клиента, если прокси или Streamlit его передали."""
    try:
        if hasattr(st, "context") and hasattr(st.context, "headers"):
            headers = st.context.headers
            forwarded_for = headers.get("x-forwarded-for", "")
            if forwarded_for:
                return forwarded_for.split(",")[0].strip()
            return headers.get("remote-addr", "unknown")
    except Exception:
        pass
    return "unknown"


if "client_ip" not in st.session_state:
    st.session_state.client_ip = get_client_ip()


def ensure_session_id() -> str:
    """Возвращает идентификатор вкладки и сохраняет его в адресе страницы.

    Идентификатор не защищает доступ: страница логов открыта всем, кому
    доступен интерфейс. Он только разводит файлы разных вкладок и
    пользователей, чтобы записи не смешивались в один журнал.
    """
    session_id = st.session_state.get("_session_id")
    if session_id:
        return session_id

    param = st.query_params.get("sid", "")
    if isinstance(param, list):
        param = param[0] if param else ""
    if not re.fullmatch(r"[0-9a-f]{12}", str(param)):
        param = uuid.uuid4().hex[:12]

    session_id = str(param)
    st.session_state["_session_id"] = session_id
    try:
        st.query_params["sid"] = session_id
    except Exception:
        pass
    return session_id


ensure_session_id()

LOG_DIR = Path("./logs")
LOG_DIR.mkdir(exist_ok=True)


def get_session_log_file():
    """Возвращает путь к файлу лога текущей вкладки."""
    client_ip = st.session_state.get("client_ip", "unknown")
    session_id = st.session_state.get("_session_id") or ensure_session_id()
    unique_id = f"{client_ip}_{session_id}"
    hashed_id = hashlib.sha256(unique_id.encode()).hexdigest()[:16]
    return LOG_DIR / f"session_{hashed_id}.json"


def _new_log_payload(log_file: Path) -> dict:
    return {
        "session_hash": log_file.stem.replace("session_", ""),
        "client_ip": st.session_state.get("client_ip", "unknown"),
        "started_at": datetime.now().isoformat(),
        "interactions": [],
    }


def init_log_file():
    """Создаёт файл лога текущей сессии, если его ещё нет."""
    log_file = get_session_log_file()
    with _LOG_LOCK:
        if not log_file.exists():
            _write_json_atomic(log_file, _new_log_payload(log_file))
    return log_file


def log_interaction(data: dict):
    """Добавляет взаимодействие в файл сессии."""
    try:
        log_file = get_session_log_file()
        with _LOG_LOCK:
            if log_file.exists():
                with open(log_file, "r", encoding="utf-8") as f:
                    log_data = json.load(f)
            else:
                log_data = _new_log_payload(log_file)
            data["timestamp"] = datetime.now().isoformat()
            data["turn_number"] = len(log_data["interactions"]) + 1
            log_data["interactions"].append(data)
            _write_json_atomic(log_file, log_data)
    except Exception as e:
        print(f"Ошибка логирования: {e}")


LOG_FILE = init_log_file()

# История из логов
APP_TIMING = os.getenv("APP_TIMING", "0") == "1"


def _mark(label, started):
    """Печатает время этапа, если включён замер (APP_TIMING=1)."""
    if APP_TIMING:
        print(f"[timing] {label}: {time.time() - started:.2f} с", flush=True)


def count_logged_interactions():
    """Сколько обменов уже записано в лог текущей сессии."""
    log_file = get_session_log_file()
    if not log_file.exists():
        return 0
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            return len(json.load(f).get('interactions', []))
    except Exception:
        return 0


def load_history_from_logs(max_messages=5, skip=0):
    """Загружает историю из последнего лога сессии"""
    log_file = get_session_log_file()
    if not log_file.exists():
        return "История пуста"
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            log_data = json.load(f)
        # skip отсекает записи, сделанные до очистки контекста
        interactions = log_data.get('interactions', [])[skip:]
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

# Промпты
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
11. Отвечай ТОЛЬКО на русском языке. Недопустимы слова и вставки на любом другом языке - английском, испанском, немецком и прочих (например, "Additionally", "It specifies", "Scope", "directamente", "However"). Если в исходном фрагменте встретилось слово на другом языке, переведи его. Русскими должны быть и названия критериев: не "Scope применения", а "Область применения". Латинские буквы допустимы только в общепринятых сокращениях и обозначениях: ФСТЭК, ФСБ, ГОСТ, СЗИ, ИС, ПДн, W_i. Не вставляй латинские буквы внутрь русских слов и не склеивай слова разных языков.
12. Если вопрос просит сравнить документы или выявить различия ("в чём разница", "чем отличается", "сравни"), оформляй ответ таблицей: первая колонка - критерий сравнения по-русски, дальше по одной колонке на каждый документ. Перед таблицей одна вводная строка, после таблицы не более трёх предложений о том, что изменилось по существу. Пример оформления:

| Критерий | Приказ № 17 | Приказ № 117 |
|---|---|---|
| Область применения | Только государственные информационные системы | Государственные и иные информационные системы госорганов, учреждений и предприятий |
| Методы защиты | Криптографические и иные методы | Некриптографические методы прямо названы в пункте 1 |

Если по какому-то критерию в предоставленных фрагментах данных нет, пиши в ячейке "нет данных во фрагментах", а не додумывай. В таблице не более шести строк: оставляй самые существенные критерии, иначе ответ обрывается на середине. Ячейки короткие, до 120 знаков. Не добавляй в таблицу строки "По существу", "Итог", "Вывод", "Различия": вывод о том, что изменилось, пишется после таблицы отдельным абзацем, не более трёх предложений.

13. Вопросы о самом ассистенте ("кто ты", "что ты умеешь", "какой режим включён", "чем ты отличаешься") относятся к тебе и к текущим настройкам, а не к документам. Отвечай о себе, о режиме работы и о своих возможностях; не начинай со слов "мы говорили о документе" и не пересказывай предыдущую тему, если вопрос о тебе.
14. Понимание вопроса опирается в первую очередь на ПРЕДЫДУЩИЙ КОНТЕКСТ ДИАЛОГА и на сам вопрос. ЗАКРЕПЛЁННЫЙ ДОКУМЕНТ - это уточнение, о каком документе идёт речь, а не тема разговора: не заменяй им тему вопроса и не начинай ответ с напоминания о закреплённом документе, если вопрос не о нём.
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
5. Если в предоставленных фрагментах документов нет прямого ответа - напиши ровно одну короткую оговорку: "В предоставленных фрагментах нет прямого ответа, привожу сведения из общих знаний." и сразу переходи к существу. Запрещено: повторять оговорку, начинать со слов "Ответ по приказу...", "Согласно приказу...", добавлять заголовки и подзаголовки в начале ответа. Пиши обычными предложениями или списком, без выделения жирным целых строк в качестве заголовков.
6. ЗАПРЕЩЕНО говорить "в базе нет упоминаний" или "документа нет в базе". Говори только о предоставленных фрагментах.
7. Уточни, что общие знания могут отличаться от актуальных норм. Это уточнение оформляй КУРСИВОМ и отделяй от основного текста markdown линией "---".
8. Если приводишь список, каждый пункт должен быть отделён пустой строкой. После последнего пункта списка обязательно поставь разрыв перед продолжением текста.
9. Если в контексте встречаются математические формулы или обозначения, которые выглядят как опечатки распознавания текста (например, "@i" вместо "Wi" в весовых коэффициентах), интерпретируй их как весовые коэффициенты мер защиты (W_i), но обязательно сделай сноску: "(В исходном документе возможно искажение символа из-за распознавания текста)".
10. Отвечай ТОЛЬКО на русском языке. Недопустимы слова и вставки на любом другом языке - английском, испанском, немецком и прочих (например, "Additionally", "It specifies", "Scope", "directamente", "However"). Если в исходном фрагменте встретилось слово на другом языке, переведи его. Русскими должны быть и названия критериев: не "Scope применения", а "Область применения". Латинские буквы допустимы только в общепринятых сокращениях: ФСТЭК, ФСБ, ГОСТ, СЗИ, ИС, ПДн, W_i. Не вставляй латинские буквы внутрь русских слов и не склеивай слова разных языков: слово пишется целиком по-русски.
11. Если вопрос просит сравнить документы или выявить различия ("в чём разница", "чем отличается", "сравни"), оформляй ответ таблицей: первая колонка - критерий сравнения по-русски, дальше по одной колонке на каждый документ. Перед таблицей одна вводная строка, после таблицы не более трёх предложений о том, что изменилось по существу. Пример оформления:

| Критерий | Приказ № 17 | Приказ № 117 |
|---|---|---|
| Область применения | Только государственные информационные системы | Государственные и иные информационные системы госорганов, учреждений и предприятий |
| Методы защиты | Криптографические и иные методы | Некриптографические методы прямо названы в пункте 1 |

Если по какому-то критерию в предоставленных фрагментах данных нет, пиши в ячейке "нет данных во фрагментах", а не додумывай. В таблице не более шести строк, ячейки короткие, до 120 знаков. Не добавляй в таблицу строки "По существу", "Итог", "Вывод": вывод пишется после таблицы отдельным абзацем.

12. Вопросы о самом ассистенте ("кто ты", "что ты умеешь", "какой режим включён", "чем ты отличаешься") относятся к тебе и к текущим настройкам, а не к документам. Отвечай о себе, о режиме работы и о своих возможностях; не начинай со слов "мы говорили о документе" и не пересказывай предыдущую тему, если вопрос о тебе.
13. Понимание вопроса опирается в первую очередь на ПРЕДЫДУЩИЙ КОНТЕКСТ ДИАЛОГА и на сам вопрос. ЗАКРЕПЛЁННЫЙ ДОКУМЕНТ - это уточнение, о каком документе идёт речь, а не тема разговора: не заменяй им тему вопроса и не начинай ответ с напоминания о закреплённом документе, если вопрос не о нём.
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
        doc_digits = re.sub(r'\D', '', doc_number)
        for num in numbers:
            if doc_digits and num == doc_digits:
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
            # При явном указании типа документа он важнее номера:
            # «152-ФЗ» и «приказ № 152» - разные документы.
            if doc_type and (doc_type in str(doc['doc_type']).lower()
                             or doc_type in str(doc['source_name']).lower()
                             or doc_type in str(doc['short_name']).lower()):
                score += 400
            candidates.append((doc, score, matched_numbers))

    candidates.sort(key=lambda x: x[1], reverse=True)
    if candidates:
        best_doc, best_score, matched = candidates[0]
        show_debug_info(f"🔍 Кандидаты: {[(c[0]['source_id'], c[1]) for c in candidates[:3]]}")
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
        # Ответ агента: одна строка с названием, длинная генерация не нужна.
        result = chain.invoke({
            "available_docs": "\n".join(available_docs[:50]),
            "question": question
        }, config={"max_tokens": 120})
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

DOC_HINT_WORDS = ("приказ", "постановлен", "закон", "гост", "фз", "указ",
                  "кодекс", "конвенц", "доктрин", "стратеги")


def question_names_document(question, available_docs):
    """Похоже ли, что пользователь явно ссылается на документ.

    Автоподбор документа нужен, когда вопрос называет приказ, ГОСТ
    или номер. Если же вопрос общий или про сам ассистент, подбирать
    документ нельзя: в контекст попадёт случайный, и ответ будет
    ссылаться на него.
    """
    text = question.lower()
    if any(hint in text for hint in DOC_HINT_WORDS):
        return True
    # Отдельная цифра ещё не значит, что вопрос о документе: иначе
    # «требования к 3 уровню защищённости» подтягивают приказ № 3.
    if re.search(r'(?:№|N|No\.?)\s*\d', question, re.IGNORECASE):
        return True
    # точное упоминание короткого названия из базы
    for doc in available_docs:
        for key in ("short_name", "source_name"):
            name = (doc.get(key) or "").strip().lower()
            if len(name) > 6 and name in text:
                return True
    return False


def find_best_matching_doc(question, available_docs, llm):
    """Гибридный поиск: сначала числа, потом агент"""
    if not question_names_document(question, available_docs):
        return None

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
    # Пустая строка между пунктами списка нужна и промту, и читателю,
    # поэтому сжимаем только три и более переноса подряд.
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()
    if cleaned.startswith("Ответ:"):
        cleaned = cleaned[len("Ответ:"):].strip()
    return cleaned

def fix_comparison_tables(text):
    """Переносит строку-итог из таблицы в текст под ней.

    Модель любит завершать таблицу сравнения строкой с длинным текстом
    в одной ячейке (иногда с меткой "По существу"). Читается это плохо,
    а при ограничении длины ответ обрывается посреди строки. Поэтому
    такую строку снимаем из таблицы и печатаем обычным абзацем.
    """
    import re
    lines = text.split("\n")
    result, i = [], 0
    label_re = re.compile(r'^\**\s*(по существу|итог|вывод|различия)\b', re.IGNORECASE)

    def cells_of(line):
        return [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]

    while i < len(lines):
        line = lines[i]
        if not line.lstrip().startswith("|"):
            result.append(line)
            i += 1
            continue

        # собрать блок подряд идущих строк таблицы
        block = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            block.append(lines[i])
            i += 1

        # последняя строка блока: ячеек меньше, чем в заголовке
        if len(block) >= 3:
            header_cells = len([c for c in cells_of(block[0]) if c])
            last = block[-1]
            cells = [c for c in cells_of(last) if c]
            body = cells[0] if cells else ""
            is_summary = len(cells) == 1 and (header_cells >= 2 or label_re.match(body))
            if is_summary:
                block = block[:-1]
                result.extend(block)
                if result and result[-1].strip():
                    result.append("")
                result.append(body if label_re.match(body) else f"По существу: {body}")
                continue

        result.extend(block)
        # Строка сразу после таблицы прилипает к ней и попадает внутрь
        # таблицы при отрисовке. Пустая строка её отсекает.
        if i < len(lines) and lines[i].strip() and not lines[i].lstrip().startswith("|"):
            result.append("")

    return "\n".join(result)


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
        # Эмбеддинги фрагментов уже посчитаны при индексации: берём их
        # из базы, а не считаем заново на процессоре (это занимало до 15 с).
        results = collection.get(where={"source_id": source_name},
                                 include=["documents", "metadatas", "embeddings"])

        if not results['documents']:
            return None, []

        full_meta = results['metadatas'][0] if results['metadatas'] else {}

        doc_chunks = []
        for i, content in enumerate(results['documents']):
            chunk_meta = results['metadatas'][i] if i < len(results['metadatas']) else full_meta
            doc_chunks.append(Document(
                page_content=content,
                metadata=chunk_meta
            ))

        query_embedding = embeddings.embed_query(query)
        stored = results.get('embeddings')
        if stored is not None and len(stored) == len(doc_chunks):
            chunk_embeddings = np.array(stored, dtype=np.float32)
            similarities = cosine_similarity([np.array(query_embedding, dtype=np.float32)],
                                             chunk_embeddings)[0]
        else:
            chunk_embeddings = embeddings.embed_documents([doc.page_content for doc in doc_chunks])
            similarities = cosine_similarity([query_embedding], chunk_embeddings)[0]

        top_indices = np.argsort(similarities)[::-1][:top_k]
        selected_docs = [doc_chunks[i] for i in top_indices]
        return selected_docs, [similarities[i] for i in top_indices]
    except Exception as e:
        st.error(f"Ошибка загрузки документа: {e}")
        return None, []

@st.cache_resource(show_spinner=False)
def _available_documents_cached():
    """Список документов с метаданными: читается из базы один раз."""
    return get_available_documents_with_metadata()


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

# Гибридный поиск: векторный и лексический (BM25), слияние через RRF
# Векторный поиск плохо находит точные обозначения (УПД.6, номера пунктов),
# лексический плохо понимает перефразирование. Вместе они дают больше
# попаданий, чем каждый по отдельности.

_STOP_WORDS = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы
по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже
или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они
тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под
будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем
чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после
над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо
свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между это""".split())


def _tokens(text):
    words = re.findall(r"[а-яёa-z0-9]+", text.lower().replace("ё", "е"))
    return [w[:6] for w in words if len(w) > 3 and w not in _STOP_WORDS]


class BM25Index:
    """BM25 без внешних зависимостей"""

    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.doc_len = [len(d) for d in corpus]
        self.avg_len = sum(self.doc_len) / max(1, len(corpus))
        df = {}
        for doc in corpus:
            for word in set(doc):
                df[word] = df.get(word, 0) + 1
        total = len(corpus)
        self.idf = {w: math.log((total - n + 0.5) / (n + 0.5) + 1) for w, n in df.items()}
        self.tf = []
        for doc in corpus:
            counts = {}
            for word in doc:
                counts[word] = counts.get(word, 0) + 1
            self.tf.append(counts)

    def scores(self, query):
        result = [0.0] * len(self.tf)
        for word in query:
            idf = self.idf.get(word)
            if idf is None:
                continue
            for i, counts in enumerate(self.tf):
                freq = counts.get(word, 0)
                if not freq:
                    continue
                norm = freq * (self.k1 + 1) / (
                    freq + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len))
                result[i] += idf * norm
        return result


@st.cache_resource(show_spinner=False)
def get_lexical_index():
    """Тексты базы и BM25-индекс: строятся один раз на процесс."""
    collection = db._collection
    data = collection.get(include=["documents", "metadatas"])
    documents = data["documents"] or []
    metadatas = data["metadatas"] or []
    index = BM25Index([_tokens(d) for d in documents])
    return documents, metadatas, index


def hybrid_search(query, k=10, pool=60, extra_queries=()):
    """Возвращает k фрагментов: слияние векторной и лексической выдачи (RRF).

    extra_queries: дополнительные формулировки того же вопроса. Поиск
    по двум формулировкам даёт больше попаданий: одна уводит запрос
    в сторону, вторая добирает пропущенное.
    """
    documents, metadatas, index = get_lexical_index()
    queries = [query] + [q for q in extra_queries if q and q != query]

    fused, scores_map = {}, {}
    for text in queries:
        for position, document in enumerate(db.similarity_search(text, k=pool), 1):
            fused[document.page_content] = document
            scores_map[document.page_content] = scores_map.get(document.page_content, 0.0) + 1.0 / (60 + position)
        scores = index.scores(_tokens(text))
        lexical_order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:pool]
        for position, idx in enumerate(lexical_order, 1):
            content = documents[idx]
            if content not in fused:
                fused[content] = Document(page_content=content, metadata=metadatas[idx] or {})
            scores_map[content] = scores_map.get(content, 0.0) + 1.0 / (60 + position)

    ordered = sorted(scores_map, key=scores_map.get, reverse=True)[:k]
    return [fused[content] for content in ordered]


def rerank_docs(docs, query, reranker_model, top_k=2, max_chars=600):
    """Переранжирует фрагменты.

    Текст фрагмента обрезается: кросс-кодировщик всё равно оценивает
    релевантность по началу, а на процессоре длинные пары считаются
    в разы дольше. Без обрезки ранжирование занимало 11-13 секунд.
    """
    if not docs: return []
    pairs = [[query, doc.page_content[:max_chars]] for doc in docs]
    try:
        scores = reranker_model.predict(pairs, batch_size=8)
    except Exception as error:
        if "out of memory" not in str(error).lower():
            raise
        # Переранжировщик занял видеокарту, но при работе места не хватило:
        # переводим его на процессор и повторяем. Ответ будет медленнее,
        # но пользователь его получит.
        print("Переранжировщик переведён на процессор: на видеокарте нет места", flush=True)
        reranker_model.to("cpu")
        scores = reranker_model.predict(pairs, batch_size=8)
    scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in scored_docs[:top_k]]

# Цепочка улучшения запроса
query_rewrite_prompt = ChatPromptTemplate.from_template("""Ты - помощник для поиска по юридическим документам. Преобразуй вопрос пользователя в ПОИСКОВЫЙ ЗАПРОС, согласно истории диалога (если она нужна для контекста).

Вопрос пользователя: {question}
Закреплённый документ: {pinned_document_info}
История диалога: {history}

Поисковый запрос (только ключевые слова):""")
rewrite_chain = query_rewrite_prompt | llm | StrOutputParser()

# Работа с устаревшими документами

@st.cache_data(ttl=60)
def load_metadata_and_outdated():
    """Загружает metadata.json и outdated.json с кэшированием на минуту."""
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

    # Список устаревших важнее того, что осталось в реестре после парсеров:
    # иначе интерфейс и блок замены могут считать документ действующим.
    for source_id, item in outdated.items():
        doc = metadata.get(source_id)
        if doc is None:
            continue
        doc["is_outdated"] = True
        doc["status"] = "утратил силу"
        doc["superseded_by"] = item.get("superseded_by", "")
        doc["outdated_reason"] = item.get("reason", "")
        doc["outdated_date"] = item.get("outdated_date", "")

    return metadata, outdated


def find_outdated_docs_in_question(question, metadata):
    """Ищет в вопросе упоминания устаревших документов по номеру и типу."""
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

        # Сравниваем номер целиком. Поиск числа подстрокой в названии
        # давал ложные срабатывания: «3 уровень» находился в «2013».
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


# Конец блока про устаревшие документы

# Инициализация сессии
if "messages" not in st.session_state: st.session_state.messages = []
if "formality" not in st.session_state: st.session_state.formality = "🛡️ Строгий (только контекст)"
if "last_document" not in st.session_state: st.session_state.last_document = None
if "pinned_documents" not in st.session_state:
    # Раньше закреплялся один документ; переносим его в список, чтобы
    # сохранённые сессии не теряли выбор.
    legacy = st.session_state.pop("pinned_document", None)
    st.session_state.pinned_documents = [legacy] if legacy else []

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
    top_k_rerank = st.slider("Документов после реранкинга", 2, 8, 6, 1)

    st.subheader("Память диалога")
    history_depth = st.slider(
        "Глубина истории (сообщений)",
        min_value=3,
        max_value=15,
        value=5,
        step=1,
        help="Сколько последних сообщений учитывать в контексте"
    )

    # Очистка контекста: история берётся из журнала, поэтому запоминаем,
    # сколько записей уже было, и дальше читаем только новые.
    if st.button("🧹 Очистить контекст", use_container_width=True,
                 help="Начинает диалог с чистого листа: прошлые вопросы "
                      "и ответы перестают попадать в контекст"):
        st.session_state.history_skip = count_logged_interactions()
        st.session_state.messages = []
        st.session_state.pop("last_document", None)
        st.rerun()
    _skip = st.session_state.get("history_skip", 0)
    _since_clear = max(0, count_logged_interactions() - _skip)
    _used = min(_since_clear, history_depth)
    st.caption(f"Контекст диалога: {_used} из {history_depth} обменов"
               + (f" (в журнале {_since_clear}, учитываются последние)"
                  if _since_clear > history_depth else ""))

    # Диагностика
    st.subheader("🛠 Диагностика")
    st.checkbox(
        "Показать диагностику",
        key="show_diagnostics",
        help="Служебные сообщения о работе поиска: какой документ выбран, "
             "сколько фрагментов загружено, что найдено в вопросе. "
             "Обычному пользователю они не нужны."
    )

    # Закрепление документов. Их может быть несколько: при сравнении
    # двух редакций или перечислении номеров удобно держать оба в контексте.
    st.subheader("📌 Закреплённые документы")
    pinned_list = st.session_state.get("pinned_documents", [])

    if pinned_list:
        collection = db._collection
        for position, pinned_doc in enumerate(list(pinned_list)):
            results = collection.get(where={"source_id": pinned_doc}, limit=1)
            if not results['metadatas']:
                pinned_list.remove(pinned_doc)
                continue
            meta = results['metadatas'][0]
            badges = get_doc_badge(meta)
            st.markdown(f"{badges} **{html.escape(str(meta.get('short_name', '')))}**", unsafe_allow_html=True)
            if meta.get('is_outdated'):
                # Дата, причина и документ-замена хранятся в реестре, в векторной
                # базе их может не быть: показываем то, что удалось найти.
                registry_meta, outdated_registry = load_metadata_and_outdated()
                outdated_info = outdated_registry.get(pinned_doc, {})
                outdated_date = meta.get('outdated_date') or outdated_info.get('outdated_date') or ''
                outdated_reason = meta.get('outdated_reason') or outdated_info.get('reason') or ''
                superseded_by = outdated_info.get('superseded_by') or meta.get('superseded_by')
                st.error("⚠️ Устарел" + (f" с {outdated_date}" if outdated_date else ""))
                if outdated_reason:
                    st.caption(outdated_reason)
                if superseded_by:
                    superseded_name = (registry_meta.get(superseded_by) or {}).get('short_name', superseded_by)
                    st.info(f"Заменён на: {superseded_name}")
            else:
                st.success("✅ Действующий")
            if st.button("📌 Открепить", key=f"unpin_{position}_{pinned_doc}"):
                pinned_list.remove(pinned_doc)
                st.rerun()
        st.caption(f"Закреплено документов: {len(pinned_list)}")
    else:
        st.markdown("Документы не закреплены")

    search_doc = st.text_input(
        "🔍 Добавить документ к закреплённым",
        placeholder="Введите номер или название...",
        key="pin_search",
    )
    if search_doc:
        available_docs = get_available_documents_with_metadata()
        found_id = find_document_by_number(search_doc, available_docs)
        if not found_id:
            for doc_meta in available_docs:
                if search_doc.lower() in doc_meta.get('short_name', '').lower():
                    found_id = doc_meta.get('source_id')
                    break
        if found_id and found_id not in pinned_list:
            pinned_list.append(found_id)
            st.session_state.pinned_documents = pinned_list
            st.success("✅ Документ закреплён!")
            st.rerun()
        elif found_id:
            st.info("Этот документ уже закреплён")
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

                st.markdown(f"{i}. {badges} **{html.escape(str(short_name))}**{agent_marker}", unsafe_allow_html=True)

                with st.expander("📄 Показать содержимое", expanded=False):
                    st.markdown(f"**Полное название:** {meta.get('source_name', 'Неизвестно')}")
                    st.markdown(f"**Номер:** {meta.get('doc_number', 'Не указан')}")
                    st.markdown(f"**Дата:** {meta.get('doc_date', 'Не указана')}")
                    st.markdown(f"**Статус:** {meta.get('status', 'неизвестно')}")

                    if is_outdated:
                        st.markdown(f'<div class="outdated-warning">⚠️ Документ утратил силу. {html.escape(str(meta.get("outdated_reason", "")))}</div>', unsafe_allow_html=True)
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
            pinned_docs = st.session_state.get("pinned_documents", [])
            history_text = load_history_from_logs(
                max_messages=history_depth,
                skip=st.session_state.get("history_skip", 0)
            )

            # Информация о закреплённых документах: их может быть несколько,
            # тогда модель сравнивает редакции и явно называет статус каждого.
            pinned_doc_info = ""
            if pinned_docs:
                collection = db._collection
                blocks = []
                for pinned_doc in pinned_docs:
                    results = collection.get(where={"source_id": pinned_doc}, limit=1)
                    if not results['metadatas']:
                        continue
                    meta = results['metadatas'][0]
                    block = f"- Название: {meta.get('short_name', meta.get('source_name', ''))}\n"
                    block += f"- Статус: {meta.get('status', 'неизвестно')}\n"
                    if meta.get('is_outdated'):
                        registry_meta, outdated_registry = load_metadata_and_outdated()
                        outdated_info = outdated_registry.get(pinned_doc, {})
                        outdated_date = meta.get('outdated_date') or outdated_info.get('outdated_date') or ''
                        outdated_reason = meta.get('outdated_reason') or outdated_info.get('reason') or ''
                        superseded_by = outdated_info.get('superseded_by') or meta.get('superseded_by')
                        block += "⚠️ ВНИМАНИЕ: Документ УСТАРЕЛ"
                        if outdated_date:
                            block += f" с {outdated_date}"
                        if outdated_reason:
                            block += f". {outdated_reason}"
                        if superseded_by:
                            superseded_name = (registry_meta.get(superseded_by) or {}).get('short_name', superseded_by)
                            block += f". Заменён на: {superseded_name}"
                    blocks.append(block)
                if blocks:
                    pinned_doc_info = "\n".join(blocks) + "\n"
                    if len(blocks) > 1:
                        pinned_doc_info += ("Закреплено несколько документов: сравни их между собой "
                                            "и укажи статус каждого.\n")

            last_doc = st.session_state.last_document or "Не указан"

            # 1. Обычный RAG
            _t0 = time.time()
            with st.spinner("🔄 Переформулирую запрос..."):
                raw_rewritten = rewrite_chain.invoke({"question": prompt_text, "history": history_text, "pinned_document_info": pinned_doc_info})
                clean_rewritten = re.sub(r'<think>.*?</think>', '', raw_rewritten, flags=re.DOTALL).strip()
                if "Поисковый запрос:" in clean_rewritten:
                    clean_rewritten = clean_rewritten.split("Поисковый запрос:")[-1].strip()

            _mark("переформулировка", _t0); _t1 = time.time()
            with st.spinner("🔍 Поиск и реранкинг..."):
                search_k = max(top_k_retrieval, 10)
                _t_search = time.time()
                docs = hybrid_search(clean_rewritten, k=search_k, extra_queries=(prompt_text,))
                _mark("  поиск", _t_search)
                _t_rerank = time.time()
                reranked_docs = rerank_docs(docs, prompt_text, reranker_model, top_k_rerank)
                _mark("  переранжирование", _t_rerank)
                context = format_docs(reranked_docs)

            if len(docs) < 3:
                show_debug_info("🔍 Расширяю поиск...")
                expanded_docs = db.similarity_search(prompt_text, k=15)
                if expanded_docs:
                    docs = expanded_docs
                    show_debug_info(f"✅ Найдено {len(docs)} дополнительных фрагментов")

            _mark("поиск и переранжирование", _t1); _t2 = time.time()
            # 2. Агентная проверка
            with st.spinner("🤖 Анализирую запрос..."):
                available_docs = _available_documents_cached()

                # Собираем все документы для контекста
                all_matched_docs = []

                # Закреплённые документы всегда попадают в контекст
                for pinned_doc in pinned_docs:
                    if pinned_doc not in all_matched_docs:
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
                    # Фрагменты собираем по документам отдельно: при сравнении
                    # двух закреплённых документов в контекст должны попасть оба,
                    # иначе второй обрежется общим ограничением длины.
                    chunks_by_doc = {}
                    per_doc_k = 10 if len(all_matched_docs) == 1 else max(4, 20 // len(all_matched_docs))
                    for doc_id in all_matched_docs:
                        with st.spinner(f"📥 Загружаю документ: {doc_id}..."):
                            selected_chunks, scores = get_full_document_chunks(
                                doc_id, prompt_text, embeddings, top_k=per_doc_k
                            )
                            if selected_chunks:
                                avg_score = sum(scores) / len(scores) if scores else 0
                                if avg_score >= 0.25:
                                    chunks_by_doc[doc_id] = selected_chunks
                                    show_debug_info(f"✅ Загружен {doc_id} ({len(selected_chunks)} фрагментов)")

                    if chunks_by_doc:
                        if len(chunks_by_doc) == 1:
                            full_doc_context = format_docs(next(iter(chunks_by_doc.values())), max_chars=12000)
                        else:
                            share = max(6000, 20000 // len(chunks_by_doc))
                            parts = [format_docs(chunks, max_chars=share) for chunks in chunks_by_doc.values()]
                            full_doc_context = "\n\n".join(parts)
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

            _mark("агентный этап", _t2); _t3 = time.time()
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
                }, config={"temperature": current_temp,
                           # Ответ консультанта редко превышает 700 токенов;
                           # ограничение срезает «хвост» и время ожидания.
                           "max_tokens": int(os.getenv("ANSWER_MAX_TOKENS", "1600"))})

                _mark("генерация", _t3)
                clean_result = clean_think_tags(result)
                clean_result = clean_markdown_headers(clean_result)
                clean_result = fix_comparison_tables(clean_result)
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
                # Справочник-навигатор не документ: он идёт в контекст как
                # мета-информация, но в списке источников только мешает.
                visible_docs = [d for d in docs[:top_k_retrieval]
                                if d.metadata.get('source_id') != 'navigator']
                for i, doc in enumerate(visible_docs, 1):
                    source_text = " ".join(doc.page_content.split())
                    meta = doc.metadata

                    issuer_code = meta.get('issuer_code', 'unknown')
                    doc_type = meta.get('doc_type', '')
                    is_outdated = meta.get('is_outdated', False)
                    issuer_info = ISSUER_COLORS.get(issuer_code, ISSUER_COLORS['unknown'])
                    doc_icon = DOC_TYPE_ICONS.get(doc_type, '📄')

                    badges_html = f'<span style="background-color: {issuer_info["bg"]}; color: {issuer_info["text"]}; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{issuer_info["icon"]} {issuer_info["name"]}</span>'
                    badges_html += f'<span style="background-color: #e5e7eb; color: #374151; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem; margin-right: 0.5rem;">{doc_icon} {html.escape(str(doc_type))}</span>'
                    if is_outdated:
                        badges_html += '<span style="background-color: #fca5a5; color: #991b1b; padding: 0.25rem 0.5rem; border-radius: 0.375rem; font-size: 0.75rem;">⚠️ УСТАРЕЛ</span>'

                    short_name = meta.get('short_name', meta.get('source_id', 'Неизвестно'))
                    st.markdown(f'{i}. {badges_html} {html.escape(str(short_name))}', unsafe_allow_html=True)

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
                "pinned_documents": pinned_docs,
                "sources": [s['source'] for s in sources_data],
                "context_length_chars": len(context),
                "history_length": len(st.session_state.messages)
            }
            log_interaction(log_data)

            # Обновляем якорь контекста
            if st.session_state.get("pinned_documents"):
                pass
            elif agent_mode:
                st.session_state.last_document = agent_mode
                st.session_state.pinned_documents = [agent_mode]
                st.success(f"📌 Документ автоматически закреплён: {agent_mode}")
            elif docs:
                from collections import Counter
                sources = [doc.metadata.get('source_id', '') for doc in docs]
                most_common = Counter(sources).most_common(1)[0][0]
                if most_common:
                    st.session_state.last_document = most_common

        except Exception as e:
            st.error(f"❌ Ошибка: {str(e)}")
