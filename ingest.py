import os
import re
import anydoc
import torch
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

load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")

print("Запуск гибридной индексации...")

print("Инициализация локального OCR (EasyOCR на PyTorch)...")
# PyTorch сам найдёт CUDA, если она есть, и переключится на CPU, если нет
# gpu=True включает аппаратное ускорение
ocr_reader = easyocr.Reader(['ru'], gpu=True)
print("   OCR готов. PyTorch сам выберет GPU или CPU.")

DOCS_DIR = "./legal_docs"
os.makedirs(DOCS_DIR, exist_ok=True)

files = list(Path(DOCS_DIR).glob("*"))
if not files:
    print(f"Папка {DOCS_DIR} пуста. Положите туда файлы (.pdf, .doc, .docx, .rtf и т.д.)")
    exit(1)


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

# Конвертация файлов через anydoc
print("\nЭтап 1: Конвертация документов в Markdown...")
all_md_texts = []

for file_path in files:
    file_name = file_path.name
    file_ext = file_path.suffix.lower()
    
    # Пропускаем уже готовые текстовые форматы, обрабатываем их вручную
    if file_ext in [".txt", ".md"]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                md_text = f"# {file_name}\n\n" + f.read()
            md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()
            if len(md_text) > 100:
                print(f" Прочитан текстовый файл: {file_name}")
                all_md_texts.append((file_name, md_text))
        except Exception as e:
            print(f" Ошибка чтения {file_name}: {e}")
        continue

    print(f" Конвертация: {file_name} ...", end=" ")
    
    try:
        # Основная попытка конвертации
        md_text = anydoc.to_markdown(str(file_path))
        
        md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()
        if len(md_text) > 100:
            print(" Успешно")
            all_md_texts.append((file_name, md_text))
        else:
            print(" Пустой или слишком короткий результат")

    except anydoc.NeedsOcrError:
        print(f"\n   Обнаружены сканы. Запускаю EasyOCR...", end=" ")
        try:
            doc = pymupdf.open(str(file_path))
            full_text = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                # Рендерим страницу в изображение (масштаб 2x для качества)
                pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))

                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)

                # EasyOCR требует 3 канала (RGB). Конвертируем, если их 4 (RGBA) или 1 (Grayscale)
                if pix.n == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
                elif pix.n == 1:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

                # Распознаем текст
                result = ocr_reader.readtext(img)

                if result:
                    # Собираем только распознанный текст
                    page_text = " ".join([res[1] for res in result])
                    full_text.append(f"--- Страница {page_num + 1} ---\n{page_text}")

            doc.close()
            md_text = "\n\n".join(full_text)
            md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()

            if len(md_text) > 100:
                print(" Успешно (EasyOCR)")
                all_md_texts.append((file_name, md_text))
            else:
                print(" Пустой результат")

        except Exception as local_ocr_err:
            print(f" Ошибка OCR: {local_ocr_err}")

    except anydoc.MalformedError as e:
        if "wrong magic number" in str(e) or "OLE2" in str(e):
            print("\n    Обнаружен HTML в формате .doc, обрабатываю как HTML...", end=" ")
            try:
                from bs4 import BeautifulSoup
                with open(file_path, "r", encoding="utf-8") as f:
                    html_content = f.read()
                
                # Очищаем HTML от тегов, оставляя только текст с переносами строк
                soup = BeautifulSoup(html_content, "html.parser")
                
                # Извлекаем текст, добавляя заголовок с именем файла для контекста
                md_text = f"# {file_name}\n\n" + soup.get_text(separator="\n", strip=True)
                md_text = re.sub(r'\n{3,}', '\n\n', md_text).strip()
                
                if len(md_text) > 100:
                    print(" Успешно (через BeautifulSoup)")
                    all_md_texts.append((file_name, md_text))
                else:
                    print(" Извлечён пустой текст")
            except Exception as html_err:
                print(f" Ошибка парсинга HTML: {html_err}")
        else:
            print(f" Пропущено (Malformed): {e}")
            
    except anydoc.ConvertError as e:
        print(f" Пропущено ({type(e).__name__}): {e}")
    except Exception as e:
        print(f" Критическая ошибка: {e}")

if not all_md_texts:
    print("\n Не удалось сконвертировать ни одного файла. Завершение.")
    exit(1)

# 3 Чанкинг подготовленных markdown
print("\nЭтап 2: Гибридный чанкинг...")
all_documents = []

for file_name, md_text in all_md_texts:
    chunks = legal_recursive_chunker(md_text, max_chars=4000, overlap=200)
    
    for i, chunk in enumerate(chunks):
        all_documents.append(Document(
            page_content=chunk,
            metadata={
                "source": file_name,
                "chunk_id": i
            }
        ))

print(f" Всего создано {len(all_documents)} безопасных чанков.")

# 4 Векторизация и сохранение в БД
print("\nЭтап 3: Векторизация (BGE-M3)...")
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print("    Кэш видеопамяти очищен.")

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={'device': 'cuda'}, # Используем GPU для скорости
    encode_kwargs={
        'normalize_embeddings': True,
        'batch_size': 8 # Безопасный размер батча против OOM
    }
)

print(" Сохранение в ChromaDB...")
db = Chroma.from_documents(
    documents=all_documents,
    embedding=embeddings,
    persist_directory="./chroma_db_legal_advanced"
)

print(f"\n ИНДЕКСАЦИЯ УСПЕШНО ЗАВЕРШЕНА!")
print(f"   Обработано файлов: {len(all_md_texts)}")
print(f"   Создано чанков: {len(all_documents)}")
print(f"   База сохранена в: ./chroma_db_legal_advanced")
