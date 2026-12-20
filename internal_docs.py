"""Регистрация внутренних документов организации.

Документы, которых нет на сайтах регуляторов: политики, инструкции, регламенты,
приказы и прочее. Они складываются в ту же папку legal_docs и попадают в тот же
реестр docs_parser/metadata.json, но помечаются полем is_internal=True и
issuer_code="internal", чтобы их было видно в интерфейсе и можно было отличить
от нормативных актов.

Зачем отдельный модуль: логика вынесена из страницы Streamlit, поэтому её можно
тестировать и переиспользовать, например для скрипта массовой загрузки.

Порядок работы:
1. store_upload() кладёт файл во временную папку internal_incoming.
2. Страница показывает предзаполненные метаданные, пользователь их правит.
3. make_entry() собирает запись, validate_entry() проверяет.
4. register_document() переносит файл в legal_docs и дописывает реестр.

Индексация сознательно не выполняется здесь: она тяжёлая и запускается вручную
через ingest.py. До индексации документ лежит в реестре, но в базе его нет.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

# Пути считаются от расположения модуля, а не от текущего каталога,
# иначе страница из pages/ искала бы документы относительно pages/.
PROJECT_ROOT = Path(__file__).resolve().parent
LEGAL_DOCS_DIR = PROJECT_ROOT / "legal_docs"
INCOMING_DIR = PROJECT_ROOT / "internal_incoming"
METADATA_FILE = PROJECT_ROOT / "docs_parser" / "metadata.json"
MANIFEST_FILE = PROJECT_ROOT / "chroma_db_legal_advanced" / "indexed_manifest.json"

ALLOWED_EXTENSIONS = {".pdf", ".doc", ".docx", ".rtf", ".txt", ".md", ".html", ".htm"}
MAX_FILE_BYTES = 50 * 1024 * 1024

INTERNAL_ISSUER = "Внутренний документ"
INTERNAL_ISSUER_CODE = "internal"
DEFAULT_CATEGORY = "внутренний документ"

SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,80}$")

# Порядок важен: побеждает первое совпадение, поэтому «методические указания»
# не должны перехватываться общим «положение» и наоборот.
DOC_TYPE_RULES = [
    ("policy", "Политика", ("политик",)),
    ("regulation", "Регламент", ("регламент",)),
    ("instruction", "Инструкция", ("инструкц",)),
    ("provision", "Положение", ("положени",)),
    ("order", "Приказ", ("приказ",)),
    ("method", "Методика", ("методик", "методическ", "метод")),
    ("standard", "Стандарт организации", ("стандарт", "сто ", "сто-")),
    ("plan", "План", ("план",)),
    ("document", "Документ", ()),
]

DOC_TYPE_LABELS = {code: label for code, label, _ in DOC_TYPE_RULES}


# Утилиты

def document_file_path(document: dict) -> Path:
    """Возвращает путь к файлу документа в legal_docs.

    В реестре local_path абсолютный и помнит машину, где шёл сбор. После
    переноса проекта или запуска в контейнере он указывает в никуда,
    поэтому ищем файл по имени в текущем legal_docs.
    """
    name = Path(str(document.get("local_path") or "")).name
    return LEGAL_DOCS_DIR / name


def sha256_file(path: Path) -> str:
    """SHA-256 файла, чтение блоками, чтобы не держать в памяти большие PDF."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def safe_filename(name: str, limit: int = 80) -> str:
    """Оставляет от имени только безопасные символы.

    Нужно, чтобы пользователь не смог подсунуть путь вроде ../../etc/passwd
    или имя с переводами строк, которое потом попадёт в реестр и в разметку.
    """
    name = Path(name).name
    name = re.sub(r"[^\w.\-]+", "_", name, flags=re.UNICODE)
    name = name.strip("._") or "file"
    stem, dot, extension = name.rpartition(".")
    if dot and len(extension) <= 6:
        return f"{stem[:limit]}.{extension.lower()}"
    return name[:limit]


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Пишет JSON через временный файл.

    Реестр весит около 300 КБ и перезаписывается целиком; обрыв записи
    оставил бы битый JSON, из которого парсеры и ingest уже ничего не прочтут.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# Реестр

def repair_internal_flags(data: dict) -> bool:
    """Восстанавливает is_internal, если признак потерялся.

    Текущие Go-парсеры сохраняют is_internal, но старые версии и ручные
    правки могли его потерять. Признак восстанавливается по issuer_code.
    Возвращает True, если реестр пришлось править.
    """
    changed = False
    for doc in data.get("documents", []):
        if doc.get("issuer_code") == INTERNAL_ISSUER_CODE and not doc.get("is_internal"):
            doc["is_internal"] = True
            changed = True
    return changed


def load_registry() -> dict:
    """Читает metadata.json целиком. Отсутствующий файл считается пустым реестром.

    Потерянный признак внутреннего документа восстанавливается здесь же и
    сразу сохраняется, чтобы починка не повторялась при каждом чтении.
    """
    if not METADATA_FILE.exists():
        return {"documents": []}
    with open(METADATA_FILE, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    data.setdefault("documents", [])
    if repair_internal_flags(data):
        _atomic_write_json(METADATA_FILE, data)
    return data


def existing_source_ids() -> set[str]:
    return {doc.get("source_id", "") for doc in load_registry()["documents"]}


def existing_hashes() -> dict[str, str]:
    """Хеш содержимого -> source_id. Нужно для проверки дублей по содержимому."""
    result = {}
    for doc in load_registry()["documents"]:
        file_hash = doc.get("hash") or ""
        if file_hash:
            result[file_hash] = doc.get("source_id", "")
    return result


def existing_categories() -> list[str]:
    """Все категории реестра плюс внутренняя, отсортированные."""
    found = {DEFAULT_CATEGORY}
    for doc in load_registry()["documents"]:
        for category in doc.get("categories", []) or []:
            if isinstance(category, str) and category.strip():
                found.add(category.strip())
    return sorted(found)


def get_internal_documents() -> list[dict]:
    """Записи реестра, помеченные как внутренние документы."""
    return [doc for doc in load_registry()["documents"] if doc.get("is_internal")]


# Разбор имени файла

def guess_doc_type(name: str) -> tuple[str, str]:
    """Тип документа по имени файла. Возвращает (код, подпись)."""
    lowered = name.lower()
    for code, label, keywords in DOC_TYPE_RULES:
        if any(keyword in lowered for keyword in keywords):
            return code, label
    return "document", "Документ"


def extract_doc_number(name: str) -> str:
    """Номер документа из имени: «№ 12», «N 12», «no 12»."""
    match = re.search(r"(?:№|n|no\.?)\s*(\d+[\w\-/]*)", name, re.IGNORECASE)
    if not match:
        return ""
    return match.group(1).replace("/", "-")


def extract_doc_date(name: str) -> str:
    """Дата из имени файла в ISO. Поддерживает 2026-01-15, 15.01.2026, 2026_01_15."""
    patterns = [
        (r"(20\d{2})[-_.](\d{2})[-_.](\d{2})", "ymd"),
        (r"(\d{2})[-_.](\d{2})[-_.](20\d{2})", "dmy"),
    ]
    for pattern, order in patterns:
        match = re.search(pattern, name)
        if not match:
            continue
        if order == "ymd":
            year, month, day = match.groups()
        else:
            day, month, year = match.groups()
        try:
            return datetime(int(year), int(month), int(day)).date().isoformat()
        except ValueError:
            continue
    return ""


def build_source_id(doc_type_code: str, doc_number: str, doc_date: str,
                    title: str, taken: set[str]) -> str:
    """Собирает source_id в стиле парсеров: internal-<тип>-<номер|дата|хеш>.

    Коллизии разрешаются коротким хешем от названия, а не перезаписью:
    два разных документа с одинаковым номером и датой должны сосуществовать.
    """
    if doc_number:
        base = f"internal-{doc_type_code}-{doc_number}"
    elif doc_date:
        base = f"internal-{doc_type_code}-{doc_date.replace('-', '_')}"
    else:
        base = f"internal-{doc_type_code}-{hashlib.sha256(title.encode('utf-8')).hexdigest()[:8]}"

    base = re.sub(r"[^a-z0-9._-]+", "-", base.lower()).strip("-")
    if base not in taken:
        return base

    suffix = hashlib.sha256(title.encode("utf-8")).hexdigest()[:4]
    candidate = f"{base}-{suffix}"
    counter = 2
    while candidate in taken:
        candidate = f"{base}-{suffix}-{counter}"
        counter += 1
    return candidate


# Временные файлы

def store_upload(original_name: str, data: bytes) -> tuple[Path, bool]:
    """Кладёт загруженный файл во временную папку.

    Возвращает путь и признак «файл действительно новый». Признак нужен
    странице: Streamlit держит выбранный файл в виджете и вызывает скрипт
    повторно, поэтому без этой проверки сообщение об успехе появлялось бы
    на каждый перезапуск.

    Имя строится из хеша содержимого, поэтому повторная загрузка того же файла
    не плодит копии. Расширение проверяется здесь же, до записи на диск.
    """
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(f"формат {extension or 'без расширения'} не поддерживается")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"файл больше {MAX_FILE_BYTES // (1024 * 1024)} МБ")

    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    target = INCOMING_DIR / f"{digest[:12]}__{safe_filename(original_name)}"
    if target.exists():
        return target, False

    target.write_bytes(data)
    return target, True


def list_pending() -> list[dict]:
    """Файлы, ожидающие оформления метаданных."""
    if not INCOMING_DIR.exists():
        return []
    result = []
    for path in sorted(INCOMING_DIR.iterdir()):
        if not path.is_file():
            continue
        result.append({
            "path": path,
            "original_name": path.name.split("__", 1)[-1],
            "size": path.stat().st_size,
            "hash": sha256_file(path),
        })
    return result


def delete_pending(path: Path) -> None:
    if path.exists() and path.is_file():
        path.unlink()


def read_text_preview(path: Path, limit: int = 1500) -> str:
    """Начало документа, чтобы помочь заполнить название.

    Специально не тянем тяжёлые конвертеры: для PDF достаточно текстового слоя,
    для офисных форматов предпросмотр не нужен, там название берётся из имени.
    """
    extension = path.suffix.lower()
    try:
        if extension == ".pdf":
            import pymupdf

            with pymupdf.open(str(path)) as document:
                text = ""
                for page in document:
                    text += page.get_text()
                    if len(text) > limit:
                        break
            return " ".join(text.split())[:limit]
        if extension in {".txt", ".md", ".html", ".htm"}:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            return " ".join(raw.split())[:limit]
    except Exception:
        return ""
    return ""


# Запись

def make_entry(*, source_id: str, short_name: str, source_name: str,
               doc_type: str, doc_number: str, doc_date: str,
               categories: list[str], stored_path: Path) -> dict:
    """Собирает запись реестра для внутреннего документа."""
    file_hash = sha256_file(stored_path)
    extension = stored_path.suffix.lower()
    final_path = LEGAL_DOCS_DIR / f"{source_id}{extension}"
    now = datetime.now().astimezone().isoformat(timespec="seconds")

    return {
        "source_id": source_id,
        "source_name": source_name.strip() or short_name.strip(),
        "short_name": short_name.strip() or source_id,
        "issuer": INTERNAL_ISSUER,
        "issuer_code": INTERNAL_ISSUER_CODE,
        "doc_type": doc_type,
        "doc_number": doc_number.strip(),
        "doc_date": doc_date.strip(),
        "is_outdated": False,
        "superseded_by": None,
        "status": "действующий",
        "categories": [c.strip() for c in categories if c.strip()] or [DEFAULT_CATEGORY],
        "url": "",
        "local_path": str(final_path),
        "hash": file_hash,
        "downloaded": True,
        "last_checked": now,
        "site_updated": f"{doc_date.strip()}T00:00:00Z" if doc_date.strip() else "",
        "is_internal": True,
    }


def validate_entry(entry: dict, taken_ids: set[str] | None = None,
                   known_hashes: dict[str, str] | None = None) -> list[str]:
    """Проверяет запись. Пустой список означает «можно сохранять»."""
    errors = []
    taken_ids = taken_ids if taken_ids is not None else existing_source_ids()
    known_hashes = known_hashes if known_hashes is not None else existing_hashes()

    source_id = entry.get("source_id", "")
    if not SOURCE_ID_RE.match(source_id):
        errors.append(
            "Идентификатор: строчные латинские буквы, цифры, дефис, точка или "
            "подчёркивание, от 3 до 80 символов."
        )
    if source_id in taken_ids:
        errors.append(f"Идентификатор {source_id} уже занят другим документом.")

    if not str(entry.get("short_name", "")).strip():
        errors.append("Короткое название обязательно.")
    elif len(entry.get("short_name", "")) > 250:
        errors.append("Короткое название длиннее 250 символов.")

    doc_date = str(entry.get("doc_date", "")).strip()
    if doc_date:
        try:
            datetime.strptime(doc_date, "%Y-%m-%d")
        except ValueError:
            errors.append("Дата должна быть в формате ГГГГ-ММ-ДД.")

    if not entry.get("categories"):
        errors.append("Нужна хотя бы одна категория.")

    duplicate = known_hashes.get(entry.get("hash", ""))
    if duplicate:
        errors.append(f"Документ с таким содержимым уже зарегистрирован: {duplicate}.")

    suffix = Path(str(entry.get("local_path", ""))).suffix
    if (LEGAL_DOCS_DIR / f"{source_id}{suffix}").exists():
        errors.append(f"Файл {source_id}{suffix} уже существует в legal_docs.")

    return errors


def register_document(stored_path: Path, entry: dict) -> dict:
    """Переносит файл в legal_docs и дописывает запись в реестр.

    Сначала файл, потом реестр: если упадёт запись реестра, в папке останется
    лишний файл без метаданных (его видно и можно удалить), но не наоборот,
    когда реестр ссылается на несуществующий документ.
    """
    LEGAL_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    extension = stored_path.suffix.lower()
    final_path = LEGAL_DOCS_DIR / f"{entry['source_id']}{extension}"
    if final_path.exists():
        raise FileExistsError(f"Файл {final_path.name} уже существует")

    shutil.copy2(stored_path, final_path)
    entry["local_path"] = str(final_path)

    registry = load_registry()
    registry["documents"].append(entry)
    _atomic_write_json(METADATA_FILE, registry)

    delete_pending(stored_path)
    return entry


def delete_internal_document(source_id: str, remove_file: bool = True) -> bool:
    """Убирает внутренний документ из реестра и, по желанию, его файл.

    Индекс после удаления остаётся устаревшим: чанки живут в базе до полной
    переиндексации, режим --add их не вычищает. Об этом предупреждает интерфейс.
    """
    registry = load_registry()
    documents = registry["documents"]
    target = next((doc for doc in documents if doc.get("source_id") == source_id), None)
    if not target or not target.get("is_internal"):
        return False

    registry["documents"] = [doc for doc in documents if doc.get("source_id") != source_id]
    _atomic_write_json(METADATA_FILE, registry)

    if remove_file:
        local_path = document_file_path(target)
        if local_path.is_file():
            local_path.unlink()
    return True


# Статус индексации

def load_manifest() -> dict:
    """Манифест индексации, который пишет ingest.py после успешной сборки базы."""
    if not MANIFEST_FILE.exists():
        return {}
    try:
        with open(MANIFEST_FILE, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}


def index_status(entry: dict) -> str:
    """Статус документа в базе: indexed, changed или absent.

    Источник истины - манифест, а не ChromaDB: читать коллекцию пришлось бы
    вместе с моделью эмбеддингов, а это лишние гигабайты ради одной проверки.
    """
    indexed = load_manifest().get("documents", {})
    source_id = entry.get("source_id", "")
    if source_id not in indexed:
        return "absent"
    known_hash = indexed[source_id].get("hash") or ""
    if known_hash and known_hash != entry.get("hash"):
        return "changed"
    return "indexed"


def pending_index_count() -> int:
    """Сколько внутренних документов отсутствует в базе или изменилось после индексации."""
    return sum(1 for doc in get_internal_documents() if index_status(doc) != "indexed")
