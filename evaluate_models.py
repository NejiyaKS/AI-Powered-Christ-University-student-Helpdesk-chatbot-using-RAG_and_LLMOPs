import time
import mlflow
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Ingestion & Chunking (Zero langchain-community dependency)
reader = PdfReader("christ-handbook.pdf")
docs = [
    Document(page_content=page.extract_text() or "", metadata={"page": i + 1})
    for i, page in enumerate(reader.pages)
]
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_documents(docs)

# 2. Local Vector Store
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. Hardened RAG Prompt (Prevents Hallucination)
template = """You are the official Christ University Student Helpdesk Assistant.
Answer the student's question ONLY using the provided context. If the answer is not in the context, state: "I do not have that information in the university records."

Context:
{context}

Student Question: {question}
Answer:"""
prompt = ChatPromptTemplate.from_template(template)

# 4. LLMOps Experiment Tracking across the 3 Models
models_to_test = ["llama3.1:8b", "mistral", "qwen3:8b"]
test_queries = [
    "What is the minimum attendance percentage required to appear for End Semester Examinations?",
    "How are Continuous Internal Assessment (CIA) marks distributed?",
    "What is the procedure for applying for a library clearance certificate?"
]

mlflow.set_experiment("Christ_Helpdesk_RAG_Benchmark")

for model_name in models_to_test:
    llm = ChatOllama(model=model_name, temperature=0.1)
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    with mlflow.start_run(run_name=model_name):
        mlflow.log_param("model", model_name)
        mlflow.log_param("chunk_size", 800)
        
        for idx, query in enumerate(test_queries):
            start_time = time.time()
            response = rag_chain.invoke(query)
            latency = round(time.time() - start_time, 2)
            
            mlflow.log_metric(f"query_{idx+1}_latency_sec", latency)
            print(f"[{model_name}] ({latency}s) Q: {query}\nA: {response}\n{'-'*50}")

# Adding a 4th out-of-scope query to test hallucination resistance:
test_queries = [
    "What is the minimum attendance percentage required to appear for End Semester Examinations?",
    "How are Continuous Internal Assessment (CIA) marks distributed?",
    "What is the procedure for applying for a library clearance certificate?",
    "What is the hostel curfew timing for postgraduate students?"  # Out-of-scope trap
]

# Inside the query loop, log answer length and hallucination guard pass/fail:
mlflow.log_metric(f"query_{idx+1}_latency_sec", latency)
mlflow.log_metric(f"query_{idx+1}_char_len", len(response))
if idx == 3:
    refused = int("do not have that information" in response.lower())
    mlflow.log_metric("hallucination_guard_passed", refused)