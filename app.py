import os
import time
import mlflow
import streamlit as st
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

PDF_PATH = "christ-handbook.pdf"

st.set_page_config(page_title="Christ University Helpdesk AI", page_icon="🎓", layout="wide")
st.title("🎓 Christ University Student Helpdesk Chatbot")
st.caption("Local RAG + LLMOps | Powered by Ollama, ChromaDB & MLflow")

# Sidebar LLMOps Controls
with st.sidebar:
    st.header("LLMOps Controls")
    model_choice = st.selectbox(
        "Active Open-Weight Model",
        ["mistral:latest", "llama3.1:8b", "qwen3:8b"]
    )
    temperature = st.slider("Temperature", 0.0, 0.7, 0.1, 0.1)
    top_k = st.slider("Retrieved Chunks (k)", 2, 8, 6)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Reload PDF", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
    with col2:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# Cache Vector Store (auto-invalidates if PDF modification timestamp changes)
@st.cache_resource(show_spinner="Indexing university handbook into ChromaDB...")
def load_retriever(pdf_path: str, file_mtime: float, k: int):
    reader = PdfReader(pdf_path)
    docs = [
        Document(
            page_content=f"search_document: {page.extract_text() or ''}",
            metadata={"page": i + 1}
        )
        for i, page in enumerate(reader.pages)
    ]
    total_chars = sum(len(d.page_content) for d in docs)
    if total_chars <= len(docs) * len("search_document: "):
        st.error(f"'{pdf_path}' has no extractable text! Ensure it is a text-based PDF.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": k})

if not os.path.exists(PDF_PATH):
    st.error(f"Missing `{PDF_PATH}` in the current project folder.")
    st.stop()

retriever = load_retriever(PDF_PATH, os.path.getmtime(PDF_PATH), top_k)

prompt = ChatPromptTemplate.from_template(
    """You are the official Christ University Student Helpdesk Assistant.
Answer the student's question accurately and concisely ONLY using the provided handbook context below.
If the answer is not explicitly present in the context, reply: "I do not have that information in the university records." /no_think

Context:
{context}

Conversation History:
{history}

Student Question: {question}
Answer:"""
)

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! Ask me anything about Christ University attendance rules, CIA/ESE assessments, library clearance, or campus dress code."
        }
    ]

# Render Previous Messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "sources" in msg:
            with st.expander("View Retrieved Handbook Context"):
                for idx, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**Chunk {idx} (Page {src['page']}):** {src['text']}")
        if "meta" in msg:
            st.caption(msg["meta"])

# Handle New Student Query
if user_query := st.chat_input("Ask about attendance, CIA marks, library clearance, or dress code..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    # Retrieve relevant chunks using Nomic query prefix
    retrieved_docs = retriever.invoke(f"search_query: {user_query}")
    clean_sources = [
        {
            "page": d.metadata.get("page", 1),
            "text": d.page_content.replace("search_document: ", "", 1)
        }
        for d in retrieved_docs
    ]
    context_text = "\n\n".join(src["text"] for src in clean_sources)

    recent_history = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in st.session_state.messages[-5:-1]
    )

    llm = ChatOllama(model=model_choice, temperature=temperature, num_predict=350)
    rag_chain = prompt | llm | StrOutputParser()

    with st.chat_message("assistant"):
        start_time = time.time()
        answer = st.write_stream(
            rag_chain.stream(
                {
                    "context": context_text,
                    "history": recent_history or "None",
                    "question": user_query,
                }
            )
        )
        latency = round(time.time() - start_time, 2)
        meta_caption = f"Model: `{model_choice}` | Latency: `{latency}s` | Chunks Retrieved: `{len(clean_sources)}`"

        with st.expander("View Retrieved Handbook Context"):
            for idx, src in enumerate(clean_sources, 1):
                st.markdown(f"**Chunk {idx} (Page {src['page']}):** {src['text']}")

        st.caption(meta_caption)

        # Log Live Interaction to MLflow (LLMOps Telemetry)
        try:
            mlflow.set_experiment("Christ_Helpdesk_Live_Chat")
            with mlflow.start_run(run_name=f"chat_{model_choice}"):
                mlflow.log_param("model", model_choice)
                mlflow.log_param("temperature", temperature)
                mlflow.log_param("top_k", top_k)
                mlflow.log_metric("response_latency_sec", latency)
                mlflow.log_metric("response_char_len", len(answer))
        except Exception as e:
            st.warning(f"MLflow logging skipped: {e}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": clean_sources,
            "meta": meta_caption,
        }
    )