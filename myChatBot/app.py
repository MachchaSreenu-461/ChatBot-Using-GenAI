"""NoteBot web interface. Run with: streamlit run app.py"""
import logging
import os

import streamlit as st

import chatbot

AVATARS = {"user": "🧑‍🎓", "assistant": "🤖"}

st.set_page_config(page_title="NoteBot", page_icon="📒")
st.header("NoteBot")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY is not set. Set it in your terminal, then restart the app.")
    st.stop()

state = st.session_state
state.setdefault("messages", [])
state.setdefault("file_id", None)
state.setdefault("notes", None)  # (vector_store, pages, chunks)


def error_text(error):
    """Turn an exception into a safe message (never shows the key)."""
    detail = str(error)
    if "API_KEY_INVALID" in detail or "API key not valid" in detail:
        return "Google rejected the API key. Check GEMINI_API_KEY."
    if "RESOURCE_EXHAUSTED" in detail or "429" in detail:
        return "Free limit reached. Wait a minute (or until tomorrow), then retry."
    if "NOT_FOUND" in detail:
        return "Model not available. Set GEMINI_MODEL to another one."
    if any(w in type(error).__name__ for w in ("Connect", "Timeout")):
        return "Could not reach Google. Check your internet connection and retry."
    logging.error("Request failed", exc_info=error)
    return "The request failed. Details are in the terminal."


with st.sidebar:
    st.title("My Notes")
    file = st.file_uploader("Upload notes PDF and start asking questions", type="pdf")

    # Build the index once per uploaded file, not on every message.
    file_id = file.file_id if file else None
    if file_id != state.file_id:
        state.notes, state.messages = None, []
        if file:
            try:
                with st.spinner("Reading your notes..."):
                    state.notes = chatbot.build_vector_store(file, api_key)
                state.file_id = file_id
            except ValueError as error:
                st.error(str(error))
            except Exception as error:
                st.error(error_text(error))
        else:
            state.file_id = None

    if state.notes:
        col1, col2 = st.columns(2)
        col1.metric("Pages", state.notes[1])
        col2.metric("Chunks", state.notes[2])

    if st.button("Clear chat", use_container_width=True):
        state.messages = []

if file and not state.notes:
    st.warning("These notes could not be loaded. Upload the PDF again.")
    st.stop()

st.caption("Answering from your notes." if state.notes
           else "General chat. Upload a PDF to ask about your notes.")

for message in state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])

query = st.chat_input("Type your query here", max_chars=2000)
if query is not None:
    query = query.strip()
    if not query:
        st.warning("Type a question before sending.")
        st.stop()

    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(query)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            store = state.notes[0] if state.notes else None
            stream = chatbot.stream_reply(query, state.messages, api_key, store)
            with st.spinner("Thinking..."):
                first = next(stream, "")

            def pieces():
                yield first
                yield from stream

            answer = st.write_stream(pieces())
            if not answer:
                st.error("The model returned an empty reply. Please send it again.")
            else:
                state.messages += [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": answer},
                ]
        except Exception as error:
            st.error(error_text(error))
