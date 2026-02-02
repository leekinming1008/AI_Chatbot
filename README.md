# Event Q&A Chatbot

A small AI chatbot that answers questions about your event using documents you put in the `documents` folder. It uses **RAG** (retrieval-augmented generation) and runs entirely with **Ollama** — **no API key** required, **free**, and supports **multiple languages** (e.g. English, 中文, 日本語, 한국어, Español, Français).

## Setup

1. **Python 3.10+**  
   Make sure Python 3.10 or newer is installed.

2. **Install Ollama (free, local LLM)**  
   - Download from [ollama.com](https://ollama.com) and install.  
   - Open a terminal and **pull both models** (required for chat and document search):
     ```bash
     ollama pull llama3.2
     ollama pull nomic-embed-text
     ```
   - If you see "model not found", run the `ollama pull` command for that model.  
   - Keep Ollama running (it usually runs in the background after install).

3. **Install Python dependencies**
   ```bash
   cd "AI chat bot"
   pip install -r requirements.txt
   ```

4. **Add event documents**  
   Put your event-related files into the **documents** folder:
   - **PDF** (`.pdf`)
   - **Text** (`.txt`)
   - **Markdown** (`.md`)
   - **Word** (`.docx`)

## Run the app

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually http://localhost:8501).

## Usage

- Ask questions in **any language**; the bot will answer in the same language.
- Type questions in the chat box; the bot answers using only the content of your documents.
- After adding or changing files in `documents`, click **Rebuild document index** in the sidebar.

## Optional: change models or Ollama URL

Copy `.env.example` to `.env` and edit if needed:

- `OLLAMA_BASE_URL` – default `http://localhost:11434`
- `OLLAMA_CHAT_MODEL` – default `llama3.2` (other options: `mistral`, `gemma2`, etc.)
- `OLLAMA_EMBED_MODEL` – default `nomic-embed-text`

## Project layout

- `app.py` – Streamlit chat UI and RAG pipeline
- `rag.py` – Document loading, chunking, Chroma vector store, Ollama embeddings and chat
- `documents/` – Put your event documents here
- `chroma_db/` – Local vector index (created automatically; safe to delete to force a full rebuild)
