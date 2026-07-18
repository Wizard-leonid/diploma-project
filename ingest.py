import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Загружаем токен
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")

print("🚀 Запуск процесса индексации базы знаний...")

# 1. Имитация загрузки документа (в будущем здесь будет PyPDFLoader для реальных PDF)
sample_text = """
Федеральный закон от 27.07.2006 № 152-ФЗ «О персональных данных».
Статья 5. Принципы обработки персональных данных.
1. Обработка персональных данных должна осуществляться на законной и справедливой основе.
2. Обработка персональных данных должна ограничиваться достижением конкретных, заранее определенных и законных целей. Не допускается объединение баз данных, содержащих персональные данные, обработка которых осуществляется в целях, несовместимых между собой.

Статья 19. Меры по обеспечению безопасности персональных данных.
1. Оператор при обработке персональных данных обязан принимать необходимые правовые, организационные и технические меры для защиты персональных данных от неправомерного или случайного доступа к ним, уничтожения, изменения, блокирования, копирования, предоставления, распространения персональных данных.
"""

with open("test_fz152.txt", "w", encoding="utf-8") as f:
    f.write(sample_text)

with open("test_fz152.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# 2. Разбиение на фрагменты
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""]
)
texts = text_splitter.split_text(raw_text)
# Добавляем метаданные, чтобы потом знать, откуда взят текст
documents = [Document(page_content=t, metadata={"source": "ФЗ-152"}) for t in texts]
print(f"✅ Текст разбит на {len(documents)} фрагментов.")

# 3. Векторизация и сохранение
print("🧠 Векторизация и сохранение в ChromaDB...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={'device': 'cpu'}
)

# persist_directory указывает, где физически хранить базу на диске
db = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db_production"
)
print("✅ База знаний успешно сохранена в папку ./chroma_db_production")
