import os
import re
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from sentence_transformers import CrossEncoder

# 1 Загрузка переменных окружения
load_dotenv()

print("Загрузка продвинутой RAG-системы...")

# 2 Инициализация эмбеддингов
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# 3 Загрузка базы данных
db = Chroma(
    persist_directory="./chroma_db_legal_advanced",
    embedding_function=embeddings
)

# Базовый ретривер ищет топ-5 документов, потом ужимаем до 2
docs_to_search = 5
docs_fine = 2
base_retriever = db.as_retriever(search_kwargs={"k": docs_to_search})

# 4 Инициализация реранкера
#print("Загрузка модели реранкинга...")
#reranker_model = CrossEncoder('ARGA100/ru-reranker-modernbert-small', trust_remote_code=True)

#print("Загрузка модели реранкинга (Jina v3.5)...") # чат-модель нетипичная в реализации, под неё надо доделывать
#reranker_model = CrossEncoder('jinaai/jina-reranker-v3.5', trust_remote_code=True)

print(" Загрузка модели реранкинга (BGE-Reranker-v2-M3)...")
reranker_model = CrossEncoder('BAAI/bge-reranker-v2-m3')

# Функция реранкинга
def rerank_docs(docs, query):
    """Принимает список документов и вопрос, возвращает топ-2 после реранкинга"""
    if not docs:
        return []
    
    # Формируем пары [вопрос, текст]
    pairs = [[query, doc.page_content] for doc in docs]
    
    # Получаем оценки релевантности
    scores = reranker_model.predict(pairs)
    
    # Сортируем по убыванию оценки
    scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    
    # Возвращаем топ-2
    return [doc for doc, score in scored_docs[:docs_fine]]

# 5 Подключение к LLM
llm = ChatOpenAI(
    openai_api_key="EMPTY",
    openai_api_base="http://localhost:8080/v1",
    model_name="qwen",
    temperature=0.1,
    max_tokens=2048
)

# 6 Промпт
prompt = ChatPromptTemplate.from_template("""Ты - консультант по информационной безопасности. Отвечай точно на основе Контекста.

ПРАВИЛА:
1. Отвечай СРАЗУ, без рассуждений и тегов <think>.
2. Если в контексте есть ответ - сформулируй его чётко и сошлись на статью/пункт.
3. Если ответа нет - напиши: "В предоставленной нормативной базе я не нашёл информацию, но вот что мне известно."
4. Используй общие знания с осторожностью.
5. Если общие знания сходятся с контекстом - можешь дополнить контекст.
6. Не ври, если не уверен в актуальности данных - смотри в конекст. Если в контексте нет - уточни, что данные не из представленных документов и могут расходиться с текущей реальностью.

Контекст:
{context}

Вопрос: {question}

Ответ:""")

def format_docs(docs):
    if not docs:
        return "Контекст не найден."
    
    safe_docs = []
    total_chars = 0
    MAX_TOTAL_CHARS = 12000  # Жёсткий лимит: ~3000 токенов (с запасом для 16k контекста)
    
    for doc in docs:
        source = doc.metadata.get('source', 'Неизвестный источник')
        content = doc.page_content
        
        # Страховка 1: Если один документ вдруг огромный, режем его
        if len(content) > 6000:
            content = content[:6000] + "\n\n... [текст документа обрезан из-за ограничения длины]"
        
        formatted = f"[{source}]\n{content}"
        
        # Страховка 2: Не превышаем общий лимит символов для всех документов вместе
        if total_chars + len(formatted) <= MAX_TOTAL_CHARS:
            safe_docs.append(formatted)
            total_chars += len(formatted)
        else:
            # Добавляем столько, сколько влезает, и прерываем цикл
            remaining = MAX_TOTAL_CHARS - total_chars
            if remaining > 100:
                safe_docs.append(formatted[:remaining] + "\n\n... [контекст обрезан из-за достижения лимита токенов]")
            break
            
    return "\n\n".join(safe_docs)

# 7 Создаём отдельную, быструю цепочку только для переформулирования запроса
query_rewrite_prompt = ChatPromptTemplate.from_template("""
Ты - помощник для системы семантического поиска по юридическим документам.
Твоя задача: преобразовать вопрос пользователя в строгий поисковый запрос, используя терминологию нормативно-правовых актов (НПА).
Выдели ключевые понятия: "объединение баз данных", "персональные данные", "цели обработки", "несовместимые цели".
Не отвечай на вопрос, просто напиши 1-2 предложения для поиска.

Вопрос пользователя: {question}

Поисковый запрос:""")

rewrite_chain = query_rewrite_prompt | llm | StrOutputParser()

def advanced_retrieval(query: str):
    """1. Переформулируем запрос. 
       2. Ищем. 
       3. Реранкер."""
    print("    Переформулирую запрос для векторного поиска...")
    
    # 1 Генерируем улучшенный запрос
    raw_rewritten = rewrite_chain.invoke({"question": query})

    # 2 Очистка от <think>
    clean_rewritten = re.sub(r'<think>.*?</think>', '', raw_rewritten, flags=re.DOTALL).strip()
    # Убираем префикс "Поисковый запрос:", если модель его добавила
    if "Поисковый запрос:" in clean_rewritten:
        clean_rewritten = clean_rewritten.split("Поисковый запрос:")[-1].strip()
    
    print(f"    Улучшенный запрос: '{clean_rewritten}'\n")
    
    # 3 Ищем документы по улучшенному запросу
    docs = base_retriever.invoke(clean_rewritten)
    
    # 4 Показываем источники
    if docs:
        print(" Найдено в базе (до реранкинга):")
        for i, doc in enumerate(docs[:docs_to_search], 1):
            source_text = " ".join(doc.page_content.split())
            preview = source_text[:100] + "..." if len(source_text) > 100 else source_text
            print(f"   {i}. [{doc.metadata.get('source')}] {preview}")
        print("") # Пустая строка для красоты
    
    # 5 Реранкер оставляет 2 лучших (передаём оригинальный вопрос для оценки релевантности)
    return rerank_docs(docs, query)

rag_chain = (
    {
        "context": RunnableLambda(advanced_retrieval) | format_docs, 
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 8 Интерактивный цикл
print("\n" + "="*80)
print(" КОНСУЛЬТАНТ ГОТОВ К РАБОТЕ. Введите 'выход' для завершения.")
print("="*80 + "\n")

while True:
    query = input("❓ Ваш вопрос: ").strip()
    if query.lower() in ['выход', 'exit', 'q', 'quit', '']:
        break
    
    print(" Думаю (поиск 5 документов + реранкинг до 2 лучших)...\n")
    
    try:
        result = rag_chain.invoke(query)
        
        clean_result = re.sub(r'<think>.*?</think>', '', result, flags=re.DOTALL).strip()
        clean_result = re.sub(r'\n\s*\n', '\n', clean_result).strip()
        
        # Убираем префикс "Ответ:", если модель его добавила
        if clean_result.startswith("Ответ:"):
            clean_result = clean_result[len("Ответ:"):].strip()

        print(f" Финальный ответ:\n{clean_result}\n")
                
    except Exception as e:
        print(f" Ошибка при генерации ответа: {e}")
        
    print("=" * 80)
