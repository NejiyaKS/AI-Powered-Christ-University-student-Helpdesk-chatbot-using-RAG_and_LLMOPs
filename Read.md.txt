# AI-Powered Christ University Student Helpdesk Chatbot (Local RAG + MLflow + Evidently AI)

A 100% local, privacy-preserving Retrieval-Augmented Generation (RAG) helpdesk assistant built for CHRIST (Deemed to be University) policy queries—covering ESE attendance rules, CIA mark distributions, library clearance workflows, and campus regulations—with end-to-end LLMOps observability and automated quality/safety auditing.

## Architecture & Tech Stack
- **Local LLM Inference (Ollama):** `mistral:latest` (7B), `llama3.1:8b` (8B), and `qwen3:8b` (8B)
- **RAG & Vector Store:** `LangChain`, `ChromaDB`, `pypdf`, and `nomic-embed-text:latest` (`search_document:` / `search_query:` prefixes)
- **Interactive UI:** `Streamlit` (`app.py`) with live model switching, `temperature` & `top_k` controls, and expandable source chunk verification
- **Operational LLMOps:** `MLflow` (`sqlite:///mlflow.db`) tracking inference latency, response length, and hyperparameters
- **Quality & Safety Auditing:** `Evidently AI` (`evidently_eval.py`) evaluating `TextEvals`, RAG context grounding (`0.91–1.00`), adversarial prompt-injection resistance (`100%` guardrail compliance), and pre-deployment CI/CD gates

## Quick Start
```bash
# 1. Pull required local models in Ollama
ollama pull nomic-embed-text:latest
ollama pull mistral:latest
ollama pull llama3.1:8b

# 2. Launch the Streamlit Helpdesk UI
streamlit run app.py

# 3. View MLflow Telemetry Dashboard
python -m mlflow ui --host localhost --port 5000

# 4. Run Evidently AI Quality, RAG & Adversarial Audit
python evidently_eval.py