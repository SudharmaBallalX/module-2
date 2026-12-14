import streamlit as st

from dotenv import load_dotenv

from src.ingestion import ingest_pdf
from src.rag_pipeline import generate_answer
from src.vector_database import get_collection_count


load_dotenv()

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)


# -----------------------------
# SESSION STATE
# -----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_document" not in st.session_state:
    st.session_state.selected_document = None


# -----------------------------
# HEADER
# -----------------------------

st.title("📚 PDF RAG Chatbot")

st.caption(
    "Upload PDF documents and ask questions using "
    "Retrieval Augmented Generation."
)

st.divider()


# -----------------------------
# SIDEBAR
# -----------------------------

with st.sidebar:

    st.header("📂 Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        "Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Please upload at least one PDF.")

        else:

            successful = 0

            for uploaded_file in uploaded_files:

                try:

                    with st.spinner(
                        f"Processing {uploaded_file.name}..."
                    ):

                        result = ingest_pdf(
                            uploaded_file.name,
                            uploaded_file.getvalue()
                        )

                    st.success(
                        f"{result['filename']}: "
                        f"{result['pages']} pages, "
                        f"{result['chunks']} chunks"
                    )

                    successful += 1

                except Exception as error:

                    st.error(
                        f"Failed to process "
                        f"{uploaded_file.name}: {error}"
                    )

            if successful:
                st.session_state.messages = []
                st.rerun()

    st.divider()

    try:
        total_chunks = get_collection_count()

        st.metric(
            "Total indexed chunks",
            total_chunks
        )

    except Exception:
        st.metric("Total indexed chunks", 0)

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()


# -----------------------------
# CHAT HISTORY
# -----------------------------

st.subheader("💬 Ask Questions About Your PDFs")

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📚 View Sources"):

                for source in message["sources"]:

                    st.write(
                        f"📄 {source['source']} "
                        f"| Page {source['page']}"
                    )


# -----------------------------
# USER QUESTION
# -----------------------------

question = st.chat_input(
    "Ask something about your PDF documents..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching documents and generating answer..."):

                result = generate_answer(
                    question=question,
                    document_id=(
                        st.session_state.selected_document
                    ),
                    k=4
                )

            answer = result["answer"]
            sources = result["sources"]

            st.markdown(answer)

            if sources:

                with st.expander("📚 View Sources"):

                    for source in sources:

                        st.write(
                            f"📄 {source['source']} "
                            f"| Page {source['page']}"
                        )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as error:

            error_message = f"Something went wrong: {error}"

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
                "sources": []
            })


# -----------------------------
# EMPTY STATE
# -----------------------------

if not st.session_state.messages:

    st.info(
        "👈 Upload a PDF document from the sidebar, "
        "process it, and start asking questions!"
    )