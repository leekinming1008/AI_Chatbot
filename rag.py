"""
RAG (Retrieval-Augmented Generation) pipeline for the event chatbot.
Uses Ollama (free, local) for embeddings and chat. Supports multiple languages.
"""

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Ollama settings (no API key needed — runs locally)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "llama3.2")

DOCUMENTS_DIR = Path(__file__).parent / "documents"
CHROMA_PERSIST_DIR = Path(__file__).parent / "chroma_db"  # local vector index (Ollama embeddings)


def get_document_loaders():
    """Return loaders for supported file types in the documents directory."""
    loaders = []
    if not DOCUMENTS_DIR.exists():
        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    for path in DOCUMENTS_DIR.iterdir():
        if path.is_file():
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                loaders.append(PyPDFLoader(str(path)))
            elif suffix in (".txt", ".md"):
                loaders.append(TextLoader(str(path), encoding="utf-8", autodetect_encoding=True))
            elif suffix in (".docx", ".doc"):
                try:
                    loaders.append(Docx2txtLoader(str(path)))
                except Exception:
                    pass
    return loaders


def load_and_split_documents():
    """Load all documents from the documents folder and split into chunks."""
    loaders = get_document_loaders()
    if not loaders:
        return []
    all_docs = []
    for loader in loaders:
        try:
            docs = loader.load()
            all_docs.extend(docs)
        except Exception as e:
            print(f"Warning: could not load {loader}: {e}")
    if not all_docs:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(all_docs)


def _check_ollama_model_error(exc: Exception) -> str | None:
    """If this is an Ollama 'model not found' error, return a friendly message; else None."""
    msg = str(exc).lower()
    if "not found" in msg and ("pull" in msg or "404" in msg):
        return (
            f"Ollama embedding model **{EMBED_MODEL}** is not installed. "
            f"In a terminal run: **`ollama pull {EMBED_MODEL}`**"
        )
    return None


def get_vector_store(force_rebuild=False):
    """
    Get or create the Chroma vector store. Rebuilds if force_rebuild or if no DB exists.
    Uses Ollama for embeddings (free, local, no API key).
    """
    try:
        embeddings = OllamaEmbeddings(
            model=EMBED_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
    except Exception as e:
        friendly = _check_ollama_model_error(e)
        if friendly:
            return None, friendly
        raise
    if force_rebuild or not CHROMA_PERSIST_DIR.exists():
        chunks = load_and_split_documents()
        if not chunks:
            return None, "No documents found in the 'documents' folder. Add PDF, TXT, DOCX, or MD files."
        CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        try:
            vector_store = Chroma.from_documents(
                chunks,
                embeddings,
                persist_directory=str(CHROMA_PERSIST_DIR),
            )
        except Exception as e:
            friendly = _check_ollama_model_error(e)
            if friendly:
                return None, friendly
            raise
        return vector_store, None
    vector_store = Chroma(
        persist_directory=str(CHROMA_PERSIST_DIR),
        embedding_function=embeddings,
    )
    return vector_store, None


def _format_docs(docs):
    """Turn retrieved documents into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_qa_chain(vector_store):
    """Build the retrieval + QA chain using Ollama (free, multilingual). No langchain.chains dependency."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    llm = ChatOllama(
        model=CHAT_MODEL,
        temperature=0,
        base_url=OLLAMA_BASE_URL,
    )
    system_prompt = """You are a helpful assistant that answers questions about an event based only on the provided context from event documents.
Answer in the same language the user used to ask the question. Support multiple languages (e.g. English, 中文, 日本語, 한국어, Español, Français).
If the context does not contain enough information to answer the question, say so clearly.
Do not make up information. Keep answers concise and relevant."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}\n\nContext:\n{context}"),
    ])

    def retrieve_and_ask(x):
        docs = retriever.invoke(x["input"])
        return {"input": x["input"], "context": _format_docs(docs)}

    chain = (
        retrieve_and_ask
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def answer_question(question: str, qa_chain) -> str:
    """Get an answer for the given question using the RAG chain."""
    try:
        return qa_chain.invoke({"input": question})
    except Exception:
        return "I couldn't generate an answer."
