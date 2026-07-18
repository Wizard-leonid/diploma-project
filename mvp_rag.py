import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings # Обновлённый импорт
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Загрузка переменных окружения из файла .env
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")

# ==========================================
# 1. Подготовка данных (более реалистичный текст)
# ==========================================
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

print("📄 1. Загрузка и разбиение документа...")
with open("test_fz152.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# УВЕЛИЧИЛИ chunk_size, чтобы не резать предложения посередине
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""]
)
texts = text_splitter.split_text(raw_text)
documents = [Document(page_content=t, metadata={"source": "ФЗ-152"}) for t in texts]
print(f"   ✅ Документ разбит на {len(documents)} фрагмента.")

# ==========================================
# 2. Векторизация и ChromaDB
# ==========================================
print("🧠 2. Векторизация и сохранение в ChromaDB...")
# Используем новый импорт, предупреждение исчезнет
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={'device': 'cpu'}
)

db = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db_mvp"
)
print("   ✅ База знаний ChromaDB создана.")

# ==========================================
# 3. Подключение к локальной LLM
# ==========================================
print("🔌 3. Подключение к локальной LLM...")
llm = ChatOpenAI(
    openai_api_key="EMPTY",
    openai_api_base="http://localhost:8000/v1",
    model_name="Qwen/Qwen2.5-3B-Instruct",
    temperature=0.1, # Низкая температура для строгих юридических ответов
    max_tokens=500
)

# ==========================================
# 4. Создание RAG-цепочки с улучшенным промптом
# ==========================================
retriever = db.as_retriever(search_kwargs={"k": 2})

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ПРОМПТ ДЛЯ СЛОЖНЫХ ЗАПРОСОВ: заставляем модель рассуждать
prompt = ChatPromptTemplate.from_template("""Ты — старший специалист по информационной безопасности и юрист в области защиты персональных данных.
Твоя задача: проанализировать вопрос пользователя и дать чёткий, аргументированный ответ, основываясь ИСКЛЮЧИТЕЛЬНО на предоставленном контексте.

Правила:
1. Если в контексте есть прямая цитата, подтверждающая ответ, используй её.
2. Если вопрос требует вывода (например, "можно ли объединить базы"), сделай логический вывод на основе правил из контекста и укажи, какое именно правило это запрещает или разрешает.
3. Если в контексте нет информации для ответа, честно напиши: "В предоставленных нормативных документах нет информации для ответа на этот вопрос. Рекомендуется обратиться к актуальной версии закона или внутреннему регламенту".

Контекст из нормативной базы:
{context}

Вопрос специалиста: {question}

Твой ответ:""")

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ==========================================
# 5. Тестирование (включая сложный запрос!)
# ==========================================
print("\n🚀 4. Тестируем систему...\n")
queries = [
    "Можно ли объединить базу данных клиентов (ФИО, телефон) с базой логов посещений сайта (IP-адреса) для проведения маркетинговой аналитики?",
    "Какие меры обязан предпринять оператор, если произошла утечка данных?"
]

for query in queries:
    print(f"❓ Вопрос: {query}")
    result = rag_chain.invoke(query)
    print(f"🤖 Ответ:\n{result}\n")
    
    # Красивый вывод источника
    docs = retriever.invoke(query)
    if docs:
        source_text = docs[0].page_content.strip()
        # Показываем начало и конец чанка, чтобы было понятно, откуда взято
        print(f"📚 Источник (фрагмент): \"{source_text[:100]}... ...{source_text[-100:]}\"")
    print("=" * 80)
