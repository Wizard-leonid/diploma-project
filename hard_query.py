import os
import re
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

print("Загрузка базы знаний и подключение к LLM...")

# Загружаем базу
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={'device': 'cpu'}
)
db = Chroma(
    persist_directory="./chroma_db_production",
    embedding_function=embeddings
)
retriever = db.as_retriever(search_kwargs={"k": 2})

# Подключаем LLM (через llama-server на порту 8080)
llm = ChatOpenAI(
    openai_api_key="EMPTY",
    openai_api_base="http://localhost:8080/v1",
    model_name="qwen", # llama-server игнорирует имя, но параметр обязателен
    temperature=0.1,
    max_tokens=1024
)

# Промт
prompt = ChatPromptTemplate.from_template("""Ты — строгий интеллектуальный консультант по информационной безопасности.
Твоя задача: отвечать на вопросы ИСКЛЮЧИТЕЛЬНО на основе предоставленного ниже блока "Контекст".

ПРАВИЛА:
1. ОТВЕЧАЙ СРАЗУ. Не используй теги <think>, <reasoning> или любые другие формы внутренних рассуждений в финальном ответе.
2. ВАЖНО: Если в названии документа указана дата (например, "Федеральный закон от 27.07.2006"), это и есть дата его издания/принятия. Считай это прямым ответом на вопрос о дате.
3. Если в контексте есть прямой ответ, сформулируй его чётко и сошлись на конкретную статью или пункт.
4. Если в контексте ДЕЙСТВИТЕЛЬНО нет информации для ответа, ответь строго одной фразой: "В предоставленной нормативной базе нет информации для ответа на этот вопрос."
5. СТРОГО ЗАПРЕЩЕНО додумывать факты или использовать свои общие знания.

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

# Интерактивный цикл с очисткой вывода
print("\nКонсультант готов к работе. Введите 'выход' для завершения.\n")
while True:
    query = input("Ваш вопрос: ")
    if query.lower() in ['выход', 'exit', 'q', 'quit']:
        break
    
    print("Думаю...\n")
    result = rag_chain.invoke(query)
    
    # Удаляем теги <think>...</think> с помощью регулярного выражения
    clean_result = re.sub(r'<think>.*?</think>', '', result, flags=re.DOTALL).strip()
    # Убираем лишние пустые строки, которые могли остаться после удаления тегов
    clean_result = re.sub(r'\n\s*\n', '\n', clean_result).strip()
    
    print(f"Ответ:\n{clean_result}\n")
    
    # Вывод источника
    docs = retriever.invoke(query)
    if docs:
        source_text = docs[0].page_content.strip()
        # Заменяем множественные пробелы и переносы на один пробел для аккуратности
        source_text = " ".join(source_text.split())
        
        if len(source_text) > 300:
            # Аккуратно обрезаем, стараясь не разрывать слова посередине
            start = source_text[:150].rsplit(' ', 1)[0]
            end = source_text[-150:].split(' ', 1)[-1]
            print(f"Источник: \"{start} ... [пропуск] ... {end}\"")
        else:
            print(f"Источник: \"{source_text}\"")
    print("=" * 80)
