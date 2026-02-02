"""
Modular chatbot UI for the Event Q&A Bot.
Renders sidebar (settings, rebuild index), chat history, and input.
"""

import streamlit as st


def _sidebar(get_qa_chain_cached):
    """Render sidebar: settings, rebuild button, Ollama info."""
    from rag import get_vector_store
    with st.sidebar:
        st.header("Settings")
        st.caption("Uses **Ollama** (free, local). No API key needed.")
        if st.button("Rebuild document index", help="Use after adding or changing files in documents/"):
            vs, err = get_vector_store(force_rebuild=True)
            if err:
                st.warning(err)
            else:
                st.success("Index rebuilt.")
                get_qa_chain_cached.clear()
            st.rerun()
        st.caption("Supported: PDF, TXT, MD, DOCX in the `documents/` folder.")
        st.divider()
        st.caption("**Ollama** must be running. Install from [ollama.com](https://ollama.com).")
        with st.expander("Required: pull these models once", expanded=False):
            st.code("ollama pull llama3.2\nollama pull nomic-embed-text", language="bash")
            st.caption("Chat uses **llama3.2**; document search uses **nomic-embed-text**.")


def _chat_area(qa_chain):
    """Render chat title, message history, and input."""
    from rag import answer_question
    st.title("Event Q&A Bot")
    st.markdown(
        "Ask anything about the event using the documents in the **documents** folder. "
        "You can ask in **any language** (e.g. English, 中文, 日本語)."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a question about the event..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = answer_question(prompt, qa_chain)
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})


def render_chatbot_ui():
    """Entry point: page config, sidebar, QA chain init, and chat area."""
    from rag import get_vector_store, build_qa_chain
    st.set_page_config(
        page_title="Event Q&A Bot",
        page_icon="📄",
        layout="centered",
    )

    @st.cache_resource
    def get_qa_chain():
        vector_store, err = get_vector_store()
        if err:
            return None, err
        chain = build_qa_chain(vector_store)
        return chain, None

    _sidebar(get_qa_chain)

    qa_chain, init_error = get_qa_chain()
    if init_error:
        st.warning(init_error)
        st.info(
            "Add your event documents (PDF, TXT, DOCX, or MD) into the **documents** folder, "
            "then click **Rebuild document index** in the sidebar."
        )
        return

    _chat_area(qa_chain)
