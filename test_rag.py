# test_rag.py
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

print("1. Проверяем GPU:", torch.cuda.get_device_name(0))

# 2. Проверяем работу эмбеддингов (они работают на CPU/GPU)
print("2. Загружаем модель эмбеддингов...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# 3. Создаем тестовую базу ChromaDB
print("3. Создаем тестовую базу ChromaDB...")
db = Chroma(embedding_function=embeddings, persist_directory="./test_db")
db.add_texts(["ФЗ-152 регулирует обработку персональных данных в РФ."])

# 4. Делаем тестовый поиск
results = db.similarity_search("Что регулирует закон 152?")
print("4. Результат поиска:", results[0].page_content)
print("✅ Всё работает! Окружение готово.")
