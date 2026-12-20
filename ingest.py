import os
import re
import json
import anydoc
import torch
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pymupdf
import numpy as np
import cv2
import easyocr
import shutil
import sys
import subprocess
import tempfile
import hashlib

# Сборка идёт во временный каталог, а старая база заменяется только после
# успешного завершения. Если индексация упала, прежняя база остаётся.
# Переменная INGEST_YES=1 снимает запрос подтверждения (используется
# контейнерной командой index, где подтверждение ввести нельзя).
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
db_path = ROOT / "chroma_db_legal_advanced"
build_path = ROOT / "chroma_db_legal_advanced.building"
manifest_path = build_path / "indexed_manifest.json"

load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")
RE_APPLY_OUTDATED = True

# Проверяем входные данные до сборки: без реестра или документов
# пересобирать нечего.
docs_dir = ROOT / "legal_docs"
metadata_file = ROOT / "docs_parser" / "metadata.json"
if not metadata_file.is_file():
    print(f"Не найден реестр документов: {metadata_file}")
    print("Реестр создают парсеры или его переносят вместе с legal_docs.")
    raise SystemExit(1)
if not docs_dir.is_dir() or not any(path.is_file() for path in docs_dir.iterdir()):
    print(f"Папка {docs_dir} пуста. Положите туда документы или перенесите архив.")
    raise SystemExit(1)

if db_path.exists():
    answer = "y"
    if os.getenv("INGEST_YES") != "1" and sys.stdin.isatty():
        answer = input(f"Пересобрать базу {db_path.name}? Текущая останется до успеха [y/N]: ")
    elif os.getenv("INGEST_YES") != "1" and not sys.stdin.isatty():
        print("Запуск без подтверждения: индексация отменена.")
        print("Для пересборки задайте INGEST_YES=1 или запустите из терминала.")
        raise SystemExit(0)
    if answer.strip().lower() != "y":
        print("Индексация отменена.")
        raise SystemExit(0)

if build_path.exists():
    shutil.rmtree(build_path)
print("Сборка новой базы во временный каталог...")

# Папка для кэша markdown
CACHE_DIR = Path("./markdown_cache")
CACHE_DIR.mkdir(exist_ok=True)

def get_file_hash(file_path: Path) -> str:
    """Вычисляет SHA256 хэш файла"""
    hasher = hashlib.sha256()
    with open(file_path, 'rb') as f:
        # Читаем файл чанками по 64KB для больших файлов
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def get_cached_md(source_id: str, original_hash: str) -> str | None:
    """
    Возвращает кэшированный markdown, если он существует и хэш совпадает.
    Иначе возвращает None.
    """
    md_cache_path = CACHE_DIR / f"{source_id}.md"
    hash_cache_path = CACHE_DIR / f"{source_id}.hash"

    if md_cache_path.exists() and hash_cache_path.exists():
        # Проверяем хэш
        with open(hash_cache_path, 'r', encoding='utf-8') as f:
            cached_hash = f.read().strip()

        if cached_hash == original_hash:
            # Хэш совпадает - используем кэш
            with open(md_cache_path, 'r', encoding='utf-8') as f:
                return f.read()

    return None

def save_to_cache(source_id: str, md_text: str, original_hash: str):
    """Сохраняет markdown и хэш в кэш"""
    md_cache_path = CACHE_DIR / f"{source_id}.md"
    hash_cache_path = CACHE_DIR / f"{source_id}.hash"

    with open(md_cache_path, 'w', encoding='utf-8') as f:
        f.write(md_text)

    with open(hash_cache_path, 'w', encoding='utf-8') as f:
        f.write(original_hash)

def sanitize_metadata(meta: dict) -> dict:
    """
    Гарантирует, что метаданные соответствуют требованиям ChromaDB:
    - Все значения - str, int, float, bool или непустой список строк
    - 'categories' всегда непустой список
    """
    sanitized = {}
    for key, value in meta.items():
        # Пропускаем None
        if value is None:
            continue

        # Специальная обработка для categories
        if key == 'categories':
            if not value or not isinstance(value, list):
                sanitized[key] = ['общее']
            else:
                # ChromaDB требует непустой список строк
                cleaned = [str(c).strip() for c in value if str(c).strip()]
                sanitized[key] = cleaned if cleaned else ['общее']
            continue

        # Пропускаем вложенные словари/списки (кроме categories)
        if isinstance(value, (dict, list)):
            continue

        # Оставляем только примитивные типы
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value

    # Гарантируем обязательные поля
    sanitized.setdefault('source_id', 'unknown')
    sanitized.setdefault('categories', ['общее'])

    return sanitized

def load_document_metadata():
    """Загружает метаданные из metadata.json и outdated.json"""
    metadata_file = Path("./docs_parser/metadata.json")
    outdated_file = Path("./docs_parser/outdated.json")

    # Загружаем основные метаданные
    docs_metadata = {}
    if metadata_file.exists():
        with open(metadata_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for doc in data.get('documents', []):
                source_id = doc.get('source_id', '')
                if source_id:
                    docs_metadata[source_id] = doc

    # Загружаем устаревшие документы
    outdated_docs = {}
    if outdated_file.exists():
        with open(outdated_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for doc in data.get('outdated', []):
                source_id = doc.get('source_id', '')
                if source_id:
                    outdated_docs[source_id] = doc

    # Повторно применяем outdated поверх metadata, если нужно
    if RE_APPLY_OUTDATED:
        for source_id, outdated_info in outdated_docs.items():
            if source_id in docs_metadata:
                docs_metadata[source_id]['is_outdated'] = True
                docs_metadata[source_id]['status'] = 'утратил силу'
                docs_metadata[source_id]['superseded_by'] = outdated_info.get('superseded_by')
                docs_metadata[source_id]['outdated_reason'] = outdated_info.get('reason', '')
                docs_metadata[source_id]['outdated_date'] = outdated_info.get('outdated_date', '')
            else:
                # Если документа нет в metadata, создаём минимальную запись
                docs_metadata[source_id] = {
                    'source_id': source_id,
                    'is_outdated': True,
                    'status': 'утратил силу',
                    'superseded_by': outdated_info.get('superseded_by'),
                    'outdated_reason': outdated_info.get('reason', ''),
                    'outdated_date': outdated_info.get('outdated_date', '')
                }

    print(f"Загружено метаданных: {len(docs_metadata)}")
    print(f"Устаревших документов: {len(outdated_docs)}")

    return docs_metadata

def get_source_id_from_filename(filename):
    return Path(filename).stem

print("Загрузка метаданных документов...")
docs_metadata = load_document_metadata()
print(f"Загружено {len(docs_metadata)} документов с метаданными")
if not docs_metadata:
    print("ВНИМАНИЕ: метаданные не загружены.")
    print(f"Проверяем путь: {Path('./docs_parser/metadata.json').absolute()}")
    print(f"   Файл существует: {Path('./docs_parser/metadata.json').exists()}")

print("Запуск гибридной индексации...")

print("Инициализация локального OCR (EasyOCR на PyTorch)...")
# PyTorch сам найдёт CUDA, если она есть, и переключится на CPU, если нет
# gpu=True включает аппаратное ускорение
ocr_reader = easyocr.Reader(['ru'], gpu=True)
print("   OCR готов. PyTorch сам выберет GPU или CPU.")

DOCS_DIR = "./legal_docs"
os.makedirs(DOCS_DIR, exist_ok=True)

# Свежая сборка из репозитория не содержит navigator.md в legal_docs:
# копируем его из docs_parser, если готового файла ещё нет.
navigator_src = ROOT / "docs_parser" / "navigator.md"
navigator_dst = Path(DOCS_DIR) / "navigator.md"
if navigator_src.is_file() and not navigator_dst.exists():
    shutil.copy2(navigator_src, navigator_dst)
    print("Скопирован navigator.md в legal_docs")

# Только файлы: подкаталог в legal_docs ломал хэширование.
files = [path for path in sorted(Path(DOCS_DIR).glob("*")) if path.is_file()]
if not files:
    print(f"Папка {DOCS_DIR} пуста. Положите туда файлы (.pdf, .doc, .docx, .rtf и т.д.)")
    exit(1)


def is_chunk_meaningful(text: str, min_length: int = 100) -> bool:
    """
    Проверяет, содержит ли чанк осмысленное содержание.
    Отфильтровывает:
    - Слишком короткие чанки (< min_length символов)
    - Чанки, состоящие только из имён файлов (# filename.pdf)
    - Чанки без осмысленных слов (только цифры, пунктуация, спецсимволы, hex-дампы)
    """
    stripped = text.strip()
    if len(stripped) < min_length:
        return False

    # Проверяем, не является ли чанк просто именем файла
    lines = stripped.split('\n')
    non_empty_lines = [l.strip() for l in lines if l.strip()]

    # Если все строки - это заголовки с именами файлов (# *.pdf, # *.doc и т.д.)
    file_pattern = re.compile(r'^#+\s+[\w\-]+\.\w+$', re.IGNORECASE)
    if non_empty_lines and all(file_pattern.match(line) for line in non_empty_lines):
        return False

    # Проверяем наличие осмысленных слов
    # Русские слова длиной >= 3 символов
    russian_words = re.findall(r'[а-яё]{3,}', text.lower())
    # Латинские слова длиной >= 5 символов (чтобы отсечь аббревиатуры типа PDF, DOC)
    latin_words = re.findall(r'[a-z]{5,}', text.lower())

    # Если есть хотя бы одно русское слово - чанк осмысленный
    if russian_words:
        return True

    # Если нет русских слов, но есть длинные латинские слова - тоже осмысленный
    # (для англоязычных технических документов)
    if latin_words:
        return True

    # Если нет ни русских, ни латинских слов - только цифры и спецсимволы (hex-дампы)
    return False


def legal_recursive_chunker(text: str, max_chars: int = 4000, overlap: int = 200) -> list[str]:
    """
    Рекурсивный чанкер, заточенный под юридические тексты.
    Приоритет разрыва: Заголовки -> Абзацы -> Строки -> Предложения -> Списки -> Слова.
    """
    # Сначала режем по заголовкам (Статья, Глава, Раздел, #)
    header_pattern = r'(?m)(?=^#{1,6}\s|^Статья\s+|^Глава\s+|^Раздел\s+)'
    initial_chunks = re.split(header_pattern, text)

    final_chunks = []

    # Сепараторы для рекурсивного дробления (от самого крупного к мелкому)
    separators = [
        "\n\n", # Абзацы
        "\n",   # Переносы строк
        ". ",   # Конец предложения
        "; ",   # Точка с запятой (часто в законах разделяет пункты)
        ", ",   # Запятая
        " "     # Пробел
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap,
        length_function=len,
        separators=separators
    )

    for chunk in initial_chunks:
        chunk = chunk.strip()
        if len(chunk) < 100:
            continue

        if len(chunk) <= max_chars:
            final_chunks.append(chunk)
        else:
            # Если чанк огромный, рекурсивно режем его по сепараторам
            sub_chunks = splitter.split_text(chunk)
            final_chunks.extend(sub_chunks)

    return final_chunks

OCR_ENGINE = os.getenv("OCR_ENGINE", "tesseract").strip().lower()
OCR_DPI = int(os.getenv("OCR_DPI", "300"))


def ocr_pdf_tesseract(file_path, dpi: int = OCR_DPI) -> str:
    """Распознаёт скан через Tesseract отрендеренными страницами.

    Tesseract точнее сохраняет числа и регистр, чем EasyOCR: на Требованиях
    № 117 он вернул «не более 7 календарных дней», тогда как EasyOCR
    оставил «не более календарных».
    """
    pages = []
    with tempfile.TemporaryDirectory() as tmp:
        doc = pymupdf.open(str(file_path))
        total = len(doc)
        doc.close()
        for page_num in range(1, total + 1):
            prefix = os.path.join(tmp, f"p{page_num}")
            subprocess.run(["pdftoppm", "-f", str(page_num), "-l", str(page_num),
                            "-r", str(dpi), "-png", str(file_path), prefix],
                           check=True, capture_output=True, timeout=300)
            images = sorted(Path(tmp).glob(f"p{page_num}*.png"))
            if not images:
                continue
            result = subprocess.run(["tesseract", str(images[0]), "stdout",
                                     "-l", "rus", "--psm", "6"],
                                    capture_output=True, text=True, timeout=300)
            text = (result.stdout or "").strip()
            if text:
                pages.append(f"--- Страница {page_num} ---\n{text}")
            for image in images:
                image.unlink(missing_ok=True)
    return "\n\n".join(pages)


def ocr_pdf_easyocr(file_path) -> str:
    """Резервный способ распознавания, если Tesseract недоступен."""
    doc = pymupdf.open(str(file_path))
    full_text = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        elif pix.n == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        result = ocr_reader.readtext(img)
        if result:
            page_text = " ".join([res[1] for res in result])
            full_text.append(f"--- Страница {page_num + 1} ---\n{page_text}")
    doc.close()
    return "\n\n".join(full_text)


def has_readable_layer(text: str, min_cyrillic_share: float = 0.6) -> bool:
    """Проверяет, что текстовый слой PDF читаем, а не мусор от кодировки.

    Часть документов содержит слой с перепутанной кодировкой: буквы
    выглядят как «#\"ȼȿ ɀȾȿɇЫ». Длина у такого текста достаточная, поэтому
    старая проверка по длине его пропускала, и в базу попадал мусор.
    Доля кириллицы среди букв у читаемого русского текста близка к единице.
    """
    letters = re.findall(r'[A-Za-zА-Яа-яЁё]', text)
    if len(letters) < 100:
        return False
    cyrillic = re.findall(r'[А-Яа-яЁё]', text)
    return len(cyrillic) / len(letters) >= min_cyrillic_share


def is_text_valid(text: str, min_length: int = 200) -> bool:
    """
    Проверяет, является ли извлечённый текст адекватным.
    Возвращает True если текст валидный, False если похоже на мусор.
    """
    if len(text) < min_length:
        return False

    # Распространённые русские слова, которые должны быть в юридическом документе
    common_words = [
        'приказ', 'требования', 'информации', 'защиты', 'документ',
        'утвержден', 'федеральный', 'закон', 'постановление', 'россии',
        'обеспечения', 'безопасности', 'объектов', 'систем', 'данных',
        'настоящий', 'настоящие', 'положения', 'меры', 'средства',
        'организации', 'оператор', 'пользователь', 'доступ', 'обработки',
        'хранения', 'передачи', 'контроль', 'надзор', 'ответственность',
        'лицензирование', 'сертификация', 'аттестация', 'категории'
    ]

    text_lower = text.lower()

    # Считаем, сколько распространённых слов найдено
    found_words = sum(1 for word in common_words if word in text_lower)

    # Если нашли хотя бы 3 распространённых слова - текст валидный
    if found_words >= 3:
        return True

    # Дополнительная проверка: доля русских букв
    russian_chars = sum(1 for c in text if 'а' <= c.lower() <= 'я' or c == 'ё')
    total_chars = len(text.replace(' ', '').replace('\n', '').replace('\t', ''))

    if total_chars > 0:
        russian_ratio = russian_chars / total_chars
        if russian_ratio > 0.3:  # Хотя бы 30% русских букв
            return True

    return False

def extract_text_from_pdf(file_path):
    """Пытается извлечь текст напрямую из PDF без OCR"""
    try:
        doc = pymupdf.open(str(file_path))
        full_text = []

        for page in doc:
            # Извлекаем текст со страницы
            text = page.get_text()
            if text.strip():
                full_text.append(text)

        doc.close()

        if full_text:
            combined_text = "\n\n".join(full_text)
            # Проверяем, достаточно ли текста (минимум 100 символов)
            if len(combined_text) > 100:
                print("Успешно (текстовый слой PDF)")
                return combined_text

        return None
    except Exception as e:
        print(f"Ошибка извлечения текста: {e}")
        return None

# Конвертация файлов через anydoc
print("\nЭтап 1: Конвертация документов в Markdown...")
all_md_texts = []
cache_hits = 0
cache_misses = 0

for file_path in files:
    file_name = file_path.name
    file_ext = file_path.suffix.lower()
    source_id = get_source_id_from_filename(file_name)

    # Вычисляем хэш исходного файла
    original_hash = get_file_hash(file_path)

    # Проверяем кэш
    cached_md = get_cached_md(source_id, original_hash)

    if cached_md:
        # Кэш найден и актуален
        print(f"Кэш: {file_name} (используем кэшированный)")
        all_md_texts.append((file_name, cached_md))
        cache_hits += 1
        continue

    cache_misses += 1

    # Пропускаем уже готовые текстовые форматы
    if file_ext in [".txt", ".md"]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                md_text = f"# {file_name}\n\n" + f.read()
            md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()
            if len(md_text) > 100:
                print(f"Прочитан текстовый файл: {file_name}")
                all_md_texts.append((file_name, md_text))
                # Сохраняем в кэш
                save_to_cache(source_id, md_text, original_hash)
        except Exception as e:
            print(f"Ошибка чтения {file_name}: {e}")
        continue

    print(f"Конвертация: {file_name} ...", end=" ")

    if file_ext == ".pdf":
        # Попытка прямого считывание текстового слоя pdf
        raw_text = extract_text_from_pdf(file_path)
        if raw_text:
            if len(raw_text) > 100 and is_text_valid(raw_text) and has_readable_layer(raw_text):
                # Текст извлечен успешно
                md_text = raw_text
                md_text = f"# {file_name}\n\n" + md_text
                md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()
                all_md_texts.append((file_name, md_text))
                save_to_cache(source_id, md_text, original_hash)
                continue
            elif len(raw_text) > 100:
                print(" Текст извлечен, но похоже он битый, пробуем другие методы...", end=" ")
            else:
                print(" Пустой результат, пробуем другие методы...", end=" ")

    try:
        # Попытка конвертации через anydoc
        md_text = anydoc.to_markdown(str(file_path))
        md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()
        if len(md_text) > 100:
            print("Успешно")
            all_md_texts.append((file_name, md_text))
            # Сохраняем в кэш
            save_to_cache(source_id, md_text, original_hash)
        else:
            print("️ Пустой или слишком короткий результат")
    except anydoc.NeedsOcrError:
        md_text = ""
        if OCR_ENGINE in ("tesseract", "auto"):
            print(f"\n   Обнаружены сканы. Запускаю Tesseract ({OCR_DPI} dpi)...", end=" ")
            try:
                md_text = ocr_pdf_tesseract(file_path)
            except Exception as tesseract_err:
                print(f"\n   Tesseract не справился: {tesseract_err}", end=" ")
                md_text = ""
        if not md_text and OCR_ENGINE in ("easyocr", "auto", "tesseract"):
            print(f"\n   Запускаю EasyOCR...", end=" ")
            try:
                md_text = ocr_pdf_easyocr(file_path)
            except Exception as local_ocr_err:
                print(f"   Ошибка OCR: {local_ocr_err}")
                md_text = ""

        md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()
        if len(md_text) > 100:
            print("Успешно")
            all_md_texts.append((file_name, md_text))
            save_to_cache(source_id, md_text, original_hash)
        else:
            print("️ Пустой результат")
    except anydoc.MalformedError as e:
        if "wrong magic number" in str(e) or "OLE2" in str(e):
            print("\n    Обнаружен HTML в формате .doc, обрабатываю как HTML...", end=" ")
            try:
                from bs4 import BeautifulSoup
                with open(file_path, "r", encoding="utf-8") as f:
                    html_content = f.read()
                soup = BeautifulSoup(html_content, "html.parser")
                md_text = f"# {file_name}\n\n" + soup.get_text(separator="\n", strip=True)
                md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()
                if len(md_text) > 100:
                    print("Успешно (через BeautifulSoup)")
                    all_md_texts.append((file_name, md_text))
                    save_to_cache(source_id, md_text, original_hash)
                else:
                    print("Извлечён пустой текст")
            except Exception as html_err:
                print(f"Ошибка парсинга HTML: {html_err}")
        else:
            print(f"Пропущено (Malformed): {e}")
    except anydoc.ConvertError as e:
        print(f"Пропущено ({type(e).__name__}): {e}")
    except Exception as e:
        print(f"Критическая ошибка: {e}")

print(f"\n Статистика кэша: {cache_hits} из кэша, {cache_misses} обработано заново")

# 2 Чанкинг подготовленных markdown
print("\nЭтап 2: Гибридный чанкинг...")
all_documents = []

for file_name, md_text in all_md_texts:
    # Определяем source_id
    source_id = get_source_id_from_filename(file_name)

    # Получаем метаданные для этого файла
    doc_meta = docs_metadata.get(source_id, {})

    # Разбиваем на чанки
    chunks = legal_recursive_chunker(md_text, max_chars=4000, overlap=200)

    # Фильтруем пустые/бессмысленные чанки
    meaningful_chunks = []
    for chunk in chunks:
        if is_chunk_meaningful(chunk):
            meaningful_chunks.append(chunk)
        else:
            print(f"  [--] Пропущен пустой чанк из {file_name} ({len(chunk)} символов)")

    # Добавляем чанки в базу вместе с метаданными
    for i, chunk in enumerate(meaningful_chunks):
        raw_meta = {
            'source_id': source_id,
            'source_name': doc_meta.get('source_name', file_name),
            'short_name': doc_meta.get('short_name', source_id),
            'issuer': doc_meta.get('issuer', 'Неизвестно'),
            'issuer_code': doc_meta.get('issuer_code', 'unknown'),
            'doc_type': doc_meta.get('doc_type', 'Неизвестно'),
            'doc_number': doc_meta.get('doc_number', ''),
            'doc_date': doc_meta.get('doc_date', ''),
            'is_outdated': doc_meta.get('is_outdated', False),
            'superseded_by': doc_meta.get('superseded_by', ''),
            'status': doc_meta.get('status', 'неизвестно'),
            'outdated_reason': doc_meta.get('outdated_reason', ''),
            'outdated_date': doc_meta.get('outdated_date', ''),
            'categories': doc_meta.get('categories', []),
            'url': doc_meta.get('url', ''),
            # Флаг мог потеряться при перезаписи реестра парсерами:
            # документы организации определяем ещё и по коду издателя.
            'is_internal': bool(doc_meta.get('is_internal'))
                           or doc_meta.get('issuer_code') == 'internal',
            'chunk_type': 'text',
            'chunk_index': i
        }
        all_documents.append(Document(
            page_content=chunk,
            metadata=sanitize_metadata(raw_meta)
        ))

print(f" Всего создано {len(all_documents)} безопасных чанков.")

# 3 Векторизация и сохранение в БД
print("\nЭтап 3: Векторизация (BGE-M3)...")

# Очищаем кэш GPU перед началом
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print("    Кэш видеопамяти очищен.")

# Инициализируем эмбеддинги. Устройство выбирается явно: если на видеокарте
# уже стоит сервер языковой модели, индексация падает с нехваткой памяти,
# поэтому при неудаче переходим на процессор.
def free_vram_gib():
    """Сколько видеопамяти свободно, ГБ. Ноль, если видеокарты нет."""
    if not torch.cuda.is_available():
        return 0.0
    try:
        free, _total = torch.cuda.mem_get_info()
        return free / 1024 ** 3
    except Exception:
        return 0.0


def build_embeddings():
    requested = os.getenv("EMBEDDING_DEVICE", "").strip().lower()
    if not requested:
        # Индексации нужно около 5 ГБ под батчи: если видеокарта занята
        # сервером модели, сразу идём на процессор, а не ловим ошибку
        # на середине работы.
        needed = float(os.getenv("EMBEDDING_MIN_FREE_GB", "5"))
        candidates = ["cuda", "cpu"] if free_vram_gib() >= needed else ["cpu"]
        if candidates == ["cpu"]:
            print(f"    Свободно видеопамяти: {free_vram_gib():.1f} ГБ - "
                  f"меньше {needed} ГБ, считаем на процессоре.")
    else:
        candidates = [requested]
    for device in candidates:
        try:
            model = HuggingFaceEmbeddings(
                model_name="BAAI/bge-m3",
                model_kwargs={'device': device},
                encode_kwargs={
                    'normalize_embeddings': True,
                    'batch_size': 16 if device == "cuda" else 8
                }
            )
            model.embed_query("проверка")
            if device == "cpu":
                print("    Эмбеддинги считаются на процессоре: на видеокарте нет места.")
            return model
        except Exception as error:
            print(f"    Устройство {device} не подошло: {str(error)[:80]}")
    raise RuntimeError("Не удалось инициализировать эмбеддинги")


embeddings = build_embeddings()

# Если документов много, обрабатываем их партиями
BATCH_SIZE = 1000000 # можно уменьшить размер партии, так уменьшится количество необходимой vram, но не сильно
total_docs = len(all_documents)
print(f"    Всего батчей: {total_docs}")
print(f"    Размер партии: {BATCH_SIZE}")

# Создаём базу с первой партией
first_batch = all_documents[:BATCH_SIZE]
print(f"    Обработка партии 1/{(total_docs + BATCH_SIZE - 1) // BATCH_SIZE}...")

db = Chroma.from_documents(
    documents=first_batch,
    embedding=embeddings,
    persist_directory=str(build_path)
)

# Обрабатываем остальные партии
for i in range(BATCH_SIZE, total_docs, BATCH_SIZE):
    batch = all_documents[i:i + BATCH_SIZE]
    batch_num = (i // BATCH_SIZE) + 1
    total_batches = (total_docs + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"    Обработка партии {batch_num}/{total_batches} ({len(batch)} батчей)...")

    # Очищаем кэш GPU между партиями
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Добавляем документы в существующую базу
    db.add_documents(batch)

    print(f"    Партия {batch_num} завершена")

# Манифест индексации: какие документы и с какими хешами лежат в базе.
# Нужен странице внутренних документов, чтобы показывать статус без загрузки Chroma.
indexed_documents = {}
for file_name, _ in all_md_texts:
    source_id = get_source_id_from_filename(file_name)
    document_meta = docs_metadata.get(source_id, {})
    doc_file = Path(DOCS_DIR) / file_name
    # Хеш берём с файла на диске: иначе ручная правка не видна странице
    # внутренних документов, она сравнивает манифест с реестром.
    file_hash = get_file_hash(doc_file) if doc_file.is_file() else document_meta.get('hash', '')
    indexed_documents[source_id] = {
        'hash': file_hash,
        'is_internal': bool(document_meta.get('is_internal')) or document_meta.get('issuer_code') == 'internal'
    }

with open(manifest_path, "w", encoding="utf-8") as manifest_file:
    json.dump(
        {
            "indexed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "generator": "ingest.py",
            "documents": indexed_documents
        },
        manifest_file,
        ensure_ascii=False,
        indent=2
    )

# Меняем базу только после успешной сборки. Старый каталог храним до конца
# переименования, чтобы при сбое осталась рабочая версия.
old_path = db_path.with_name(db_path.name + ".old")
if old_path.exists():
    shutil.rmtree(old_path)
if db_path.exists():
    db_path.rename(old_path)
build_path.rename(db_path)
if old_path.exists():
    shutil.rmtree(old_path)
final_manifest = db_path / "indexed_manifest.json"

print(f"\nИНДЕКСАЦИЯ УСПЕШНО ЗАВЕРШЕНА!")
print(f"   Обработано файлов: {len(all_md_texts)}")
print(f"   Создано чанков: {len(all_documents)}")
print(f"   База сохранена в: {db_path}")
print(f"   Манифест индексации: {final_manifest}")
