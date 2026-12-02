# 🪙 Gold Rate Chatbot (LankaTalks RAG Assistant)

A conversational AI assistant that answers questions about **live Sri Lankan gold prices** (24K, 22K, 18K) using **Retrieval-Augmented Generation (RAG)**. Prices are pulled from a Laravel REST API, embedded into a vector database, and used to ground a locally-run, 4-bit quantized **Qwen2.5-3B-Instruct** model, with multi-turn memory so follow-up questions work naturally.

> **Status:** Base structure / prototype. Core RAG pipeline and conversational memory are working; see [Roadmap](#roadmap) for next steps.

---

## ✨ Features

- **Live data ingestion** from a Laravel `/api/gold-rate` endpoint (LKR and USD per gram)
- **Structured → text conversion**: each purity (24K / 22K / 18K) becomes a LangChain `Document` with rich metadata
- **Semantic search** using `sentence-transformers/all-MiniLM-L6-v2` embeddings stored in **ChromaDB**
- **Local LLM**: `Qwen/Qwen2.5-3B-Instruct` loaded in 4-bit (NF4) via `bitsandbytes`, so it runs on a free Colab GPU
- **Conversational memory**: session-based chat history with `RunnableWithMessageHistory`, so "How is it different from 22K?" resolves correctly
- **Hallucination guardrails**: prompt instructs the model not to invent figures and to say when information is unavailable
- **Idempotent refresh**: old gold records are deleted before re-inserting to avoid duplicates

---

## 🏗️ Architecture

```
Laravel API (/api/gold-rate)
        │  JSON
        ▼
Document conversion (24K / 22K / 18K + metadata)
        │
        ▼
HuggingFace embeddings (all-MiniLM-L6-v2)
        │
        ▼
ChromaDB vector store
        │  top-k similarity search
        ▼
Prompt (system rules + context + chat history + question)
        │
        ▼
Qwen2.5-3B-Instruct (4-bit) ──► Answer
        ▲
        └── InMemoryChatMessageHistory (per session_id)
```

---

## 🧰 Tech Stack

| Layer | Tools |
|---|---|
| Orchestration | LangChain (core, classic, text-splitters) |
| Vector store | ChromaDB (`langchain-chroma`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| LLM | `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4, `bitsandbytes`) |
| Data source | Laravel REST API |
| Runtime | Python, PyTorch, Hugging Face Transformers, Google Colab |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- A CUDA GPU (e.g. Colab T4) for 4-bit model loading
- A running endpoint that returns gold rate JSON (see format below)

### Installation

```bash
pip install -qU langchain langchain-core langchain-chroma langchain-huggingface \
    chromadb sentence-transformers transformers bitsandbytes requests \
    sentencepiece langchain_text_splitters langchain-classic
```

### Configuration

Set your API base URL as an environment variable rather than hard-coding it:

```python
import os
BASE_URL = os.getenv("GOLD_API_BASE_URL", "https://your-api-domain.com")
API_URL = f"{BASE_URL}/api/gold-rate"
```

### Expected API response

```json
{
  "success": true,
  "data": {
    "price_24k_lkr": 0.0,
    "price_24k_usd": 0.0,
    "price_22k_lkr": 0.0,
    "price_22k_usd": 0.0,
    "price_18k_lkr": 0.0,
    "price_18k_usd": 0.0,
    "currency": "LKR",
    "unit": "gram",
    "source": "...",
    "price_as_of": "...",
    "last_fetched_at": "...",
    "is_stale": false
  }
}
```

### Run

Open `Gold_Rate_Chatbot_base_Structure.ipynb` in Jupyter or Google Colab and run the cells in order.

---

## 💬 Example

```python
conversational_rag.invoke(
    {"question": "What is 24K gold?"},
    config={"configurable": {"session_id": "user_001"}}
)

conversational_rag.invoke(
    {"question": "How is it different from 22K?"},   # follow-up, uses chat history
    config={"configurable": {"session_id": "user_001"}}
)
```

---

## 🗺️ Roadmap

- [ ] Add a Gradio / Streamlit chat UI
- [ ] Scheduled refresh of gold prices
- [ ] Use the chat template (`apply_chat_template`) for cleaner Qwen prompting
- [ ] Add more financial data (exchange rates, fuel, stocks) to the knowledge base
- [ ] Sinhala / Tamil language support
- [ ] Persistent chat history (Redis / database)
- [ ] Deploy as an API (FastAPI) or WhatsApp / Telegram bot
- [ ] Evaluation of answer accuracy against the source data

---

## ⚠️ Disclaimer

This project is for educational purposes. Gold prices shown are only as accurate as the upstream data source and are **not financial advice**.

---

## 🤝 Contributing

Issues and pull requests are welcome.

## 📄 License

MIT (add a `LICENSE` file to your repo)

## 👤 Author

**Your Name** · [LinkedIn](https://linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username)
