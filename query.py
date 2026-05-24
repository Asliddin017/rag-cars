from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from api import groq_api_key

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store = Chroma(
    collection_name="prompt-engineering",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

prompt = ChatPromptTemplate.from_template(
    """You are an assistant that answers questions strictly based on the provided context about cars.
    
    Rules:
    - Answer only using information from the context below
    - Give direct, complete answers — never respond with a question
    - If asked "how many cars", count and list all cars mentioned in the context
    - If asked about a specific car, provide all available details about it
    - If the answer is not in the context, say "This information is not in the document"
    - Do not add information that is not in the context
    Question: {question}
    Context: {context}
    Answer:"""
)

llm = ChatGroq(model="llama-3.1-8b-instant", groq_api_key=groq_api_key)

COUNT_KEYWORDS = ["nechta", "how many", "list all", "barchasi", "hammasi", "sanab"]

print("Savol bering (chiqish uchun 'exit' yozing):\n")

while True:
    question = input("Savol bering: ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue

    if any(kw in question.lower() for kw in COUNT_KEYWORDS):
        all_data = vector_store.get()
        docs_content = "\n".join(all_data["documents"][:5])
    else:
        retrieved_docs = vector_store.similarity_search(question, k=3)
        docs_content = "\n".join([doc.page_content for doc in retrieved_docs])

    message = prompt.invoke({"question": question, "context": docs_content})
    answer = llm.invoke(message)

    print(f"\nJavob: {answer.content}\n")
