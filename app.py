"""
Streamlit frontend for the Smart Document Assistant.

Run with:
    streamlit run app.py

Make sure the FastAPI backend is running first:
    uvicorn main:app --reload --port 8000
"""
import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Smart Document Assistant", page_icon="📄", layout="wide")

if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("📄 Smart Document Assistant")
st.caption("Multi-agent PDF Q&A — Reader, Search, Summary & Q&A agents running on a local Ollama model")

with st.sidebar:
    st.header("1. Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file and st.button("Process Document", use_container_width=True):
        with st.spinner("Reader Agent extracting & chunking, Search Agent indexing..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            try:
                resp = requests.post(f"{API_URL}/upload", files=files, timeout=120)
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.doc_id = data["doc_id"]
                    st.session_state.filename = data["filename"]
                    st.session_state.chat_history = []
                    st.success(f"Indexed {data['num_chunks']} chunks across {data['num_pages']} pages")
                else:
                    st.error(resp.json().get("detail", "Upload failed"))
            except requests.exceptions.ConnectionError:
                st.error("Backend not reachable. Is `uvicorn main:app --port 8000` running?")

    if st.session_state.doc_id:
        st.divider()
        st.markdown(f"**Active document:** {st.session_state.filename}")
        st.code(st.session_state.doc_id, language=None)

    st.divider()
    st.header("2. Document Summary")
    if st.session_state.doc_id and st.button("Generate Summary", use_container_width=True):
        with st.spinner("Summary Agent working (map-reduce over chunks)..."):
            try:
                resp = requests.post(
                    f"{API_URL}/summarize", json={"doc_id": st.session_state.doc_id}, timeout=180
                )
                if resp.status_code == 200:
                    st.session_state.summary = resp.json()["summary"]
                else:
                    st.error(resp.json().get("detail", "Summarization failed"))
            except requests.exceptions.ConnectionError:
                st.error("Backend not reachable.")

    if "summary" in st.session_state:
        st.markdown(st.session_state.summary)

tab_chat, tab_search = st.tabs(["💬 Ask Questions", "🔍 Raw Semantic Search"])

with tab_chat:
    if not st.session_state.doc_id:
        st.info("Upload and process a PDF from the sidebar to get started.")
    else:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    src_str = ", ".join(f"p.{s['page']} (score {s['score']})" for s in msg["sources"])
                    st.caption(f"Sources: {src_str}")

        question = st.chat_input("Ask a question about the document...")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Search Agent retrieving context, Q&A Agent generating grounded answer..."):
                    try:
                        resp = requests.post(
                            f"{API_URL}/ask",
                            json={"question": question, "doc_id": st.session_state.doc_id},
                            timeout=120,
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            st.markdown(data["answer"])
                            if data.get("sources"):
                                src_str = ", ".join(f"p.{s['page']} (score {s['score']})" for s in data["sources"])
                                st.caption(f"Sources: {src_str}")
                            st.session_state.chat_history.append(
                                {"role": "assistant", "content": data["answer"], "sources": data.get("sources")}
                            )
                        else:
                            st.error(resp.json().get("detail", "Failed to get answer"))
                    except requests.exceptions.ConnectionError:
                        st.error("Backend not reachable.")

with tab_search:
    st.markdown("Inspect raw retrieval results — useful for demoing how the Search Agent works.")
    query = st.text_input("Search query")
    if query and st.session_state.doc_id:
        try:
            resp = requests.post(
                f"{API_URL}/search",
                json={"query": query, "doc_id": st.session_state.doc_id, "top_k": 5},
                timeout=60,
            )
            if resp.status_code == 200:
                for i, hit in enumerate(resp.json()["results"], start=1):
                    with st.expander(f"Result {i} — page {hit['page']} — score {round(hit['score'], 3)}"):
                        st.write(hit["text"])
        except requests.exceptions.ConnectionError:
            st.error("Backend not reachable.")
    elif query:
        st.info("Upload a document first.")
        st.write(API_URL)
