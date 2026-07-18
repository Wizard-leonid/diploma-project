import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

print("🔌 Загрузка базы знаний и подключение к LLM...")

# 1. Загружаем СУЩЕСТВУЮЩУЮ базу (без from_documents!)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={'device': 'cpu'}
)
db = Chroma(
    persist_directory="./chroma_db_production",
    embedding_function=embeddings
)
retriever = db.as_retriever(search_kwargs={"k": 2})

# 2. Подключаем LLM (увеличили max_tokens!)
llm = ChatOpenAI(
    openai_api_key="EMPTY",
    openai_api_base="http://localhost:8080/v1",
    model_name="ib-consultant",
    temperature=0.1,
    max_tokens=1024  # <-- ИСПРАВЛЕНИЕ ОБРЫВА ОТВЕТА
)

# 3. Жёсткий промпт для ИБ-консультанта
prompt = ChatPromptTemplate.from_template("""Ты — интеллектуальный консультант по информационной безопасности.
Твоя задача: отвечать на вопросы на основе предоставленного ниже блока "Контекст" и своих обших знаний.

ПРАВИЛА:
1. Если в контексте есть прямой ответ, сформулируй его чётко и сошлись на норму.
2. Если вопрос относится к твоим функциям - отвечай на основе своих знаний и этой инструкции.
3. Если в контексте НЕТ информации для ответа на вопрос, ты ОБЯЗАН в начале ответа указать: "В базе нет подходящей информации.", затем дополнить ответ своими общими знаниями.

Контекст:
{context}

Вопрос: {question}

Твой ответ:""")

def format_docs(docs):
    return "\n\n".join(f"[Источник: {doc.metadata.get('source', 'Неизвестно')}]\n{doc.page_content}" for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 4. Интерактивный цикл вопросов
print("\n🤖 Консультант готов к работе. Введите 'выход' для завершения.\n")
while True:
    query = input("❓ Ваш вопрос: ")
    if query.lower() in ['выход', 'exit', 'q']:
        break
    
    print("🤖 Думаю...\n")
    result = rag_chain.invoke(query)
    print(f"Ответ:\n{result}\n")
    
    # Умный вывод источника
    docs = retriever.invoke(query)
    if docs:
        source_text = docs[0].page_content.strip()
        if len(source_text) > 300:
            print(f"📚 Источник: \"{source_text[:150]} ... [пропуск] ... {source_text[-150:]}\"")
        else:
            print(f"📚 Источник: \"{source_text}\"")
    print("=" * 80)
