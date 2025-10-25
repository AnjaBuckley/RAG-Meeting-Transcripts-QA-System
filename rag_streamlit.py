"""Streamlit interface for the RAG Meeting Transcripts QA System."""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

from config import config
from rag_meeting_qa import (
    LLMConnectionError,
    RAGSystemError,
    TranscriptLoadError,
    VectorStoreError,
    chunk_documents,
    create_vector_store,
    initialize_system,
    load_transcripts,
    setup_rag_system,
)

# Configure logging for Streamlit
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(
            Path(config.LOG_DIR) / "rag_streamlit.log", encoding="utf-8"
        )
    ],
)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="RAG Meeting Transcripts QA System",
    page_icon="\U0001F4AC",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
    <style>
    .stAlert {
        margin-top: 1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
    .source-box {
        background-color: #fafafa;
        padding: 0.5rem;
        border-left: 3px solid #2196F3;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "qa_system" not in st.session_state:
        st.session_state.qa_system = None

    if "system_initialized" not in st.session_state:
        st.session_state.system_initialized = False

    if "system_stats" not in st.session_state:
        st.session_state.system_stats = {}

    if "error_message" not in st.session_state:
        st.session_state.error_message = None


def get_vector_store_stats():
    """Get statistics about the vector store."""
    try:
        if os.path.exists(config.CHROMA_DB_DIR):
            from langchain_community.vectorstores import Chroma
            from langchain_huggingface import HuggingFaceEmbeddings

            embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
            vector_store = Chroma(
                persist_directory=config.CHROMA_DB_DIR, embedding_function=embeddings
            )
            collection = vector_store._collection
            count = collection.count()
            return {"embeddings_count": count, "exists": True}
        return {"embeddings_count": 0, "exists": False}
    except Exception as e:
        logger.error(f"Error getting vector store stats: {e}")
        return {"embeddings_count": 0, "exists": False, "error": str(e)}


def get_transcript_stats():
    """Get statistics about loaded transcripts."""
    try:
        if os.path.exists(config.TRANSCRIPT_DIR):
            txt_files = [
                f
                for f in os.listdir(config.TRANSCRIPT_DIR)
                if f.endswith(".txt")
            ]
            return {"transcript_count": len(txt_files), "files": txt_files}
        return {"transcript_count": 0, "files": []}
    except Exception as e:
        logger.error(f"Error getting transcript stats: {e}")
        return {"transcript_count": 0, "files": [], "error": str(e)}


@st.cache_resource(show_spinner=False)
def get_qa_system(force_rebuild=False):
    """
    Load and prepare the RAG system.
    Uses Streamlit caching to avoid reloading on every run.
    """
    try:
        qa_system = initialize_system(force_rebuild=force_rebuild)
        return qa_system, None
    except TranscriptLoadError as e:
        error_msg = f"Transcript Loading Error: {e}\n\nPlease add .txt files to: {config.TRANSCRIPT_DIR}"
        logger.error(error_msg)
        return None, error_msg
    except LLMConnectionError as e:
        error_msg = f"LLM Connection Error: {e}\n\nPlease ensure:\n1. Ollama is running (try: ollama serve)\n2. Model is available (try: ollama pull {config.OLLAMA_MODEL})"
        logger.error(error_msg)
        return None, error_msg
    except VectorStoreError as e:
        error_msg = f"Vector Store Error: {e}"
        logger.error(error_msg)
        return None, error_msg
    except RAGSystemError as e:
        error_msg = f"System Error: {e}"
        logger.error(error_msg)
        return None, error_msg
    except Exception as e:
        error_msg = f"Unexpected Error: {e}\n\nCheck logs for details."
        logger.error(error_msg, exc_info=True)
        return None, error_msg


def display_sidebar():
    """Display the sidebar with configuration and statistics."""
    with st.sidebar:
        st.title("\U0001F4CA System Dashboard")

        # System Statistics
        st.subheader("Statistics")

        transcript_stats = get_transcript_stats()
        vector_stats = get_vector_store_stats()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Transcripts", transcript_stats["transcript_count"])
        with col2:
            st.metric("Embeddings", vector_stats["embeddings_count"])

        if transcript_stats["files"]:
            with st.expander("View Transcript Files"):
                for f in transcript_stats["files"]:
                    st.text(f"• {f}")

        st.divider()

        # Configuration
        st.subheader("Configuration")

        st.text(f"Model: {config.OLLAMA_MODEL}")
        st.text(f"Embedding: {config.EMBEDDING_MODEL.split('/')[-1]}")
        st.text(f"Chunk Size: {config.CHUNK_SIZE}")
        st.text(f"Retrieval K: {config.RETRIEVAL_K}")

        st.divider()

        # Actions
        st.subheader("Actions")

        if st.button("\U0001F504 Rebuild Vector Store", use_container_width=True):
            with st.spinner("Rebuilding vector store..."):
                st.cache_resource.clear()
                qa_system, error = get_qa_system(force_rebuild=True)
                if qa_system:
                    st.session_state.qa_system = qa_system
                    st.session_state.system_initialized = True
                    st.success("Vector store rebuilt successfully!")
                    st.rerun()
                else:
                    st.error(error)

        if st.button("\U0001F5D1 Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.success("Chat history cleared!")
            st.rerun()

        st.divider()

        # Information
        with st.expander("About"):
            st.markdown(
                """
            **RAG Meeting QA System**

            A local, privacy-focused system for querying meeting transcripts using:
            - LangChain
            - ChromaDB
            - HuggingFace Embeddings
            - Ollama LLM

            All data stays on your machine!
            """
            )


def display_chat_message(role, content, sources=None):
    """Display a chat message with optional sources."""
    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)
    else:
        with st.chat_message("assistant"):
            st.markdown(content)

            if sources:
                with st.expander(f"View {len(sources)} Sources"):
                    seen = set()
                    for i, doc in enumerate(sources, 1):
                        source = doc.metadata.get("source", "Unknown file")
                        snippet = doc.page_content[:200].replace("\n", " ")
                        key = (source, snippet)

                        if key in seen:
                            continue
                        seen.add(key)

                        st.markdown(
                            f"""
                            <div class="source-box">
                            <strong>{i}. [{source}]</strong><br>
                            {snippet}...
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )


def main():
    """Main Streamlit application."""
    initialize_session_state()

    # Ensure directories exist
    config.ensure_directories()

    # Title
    st.title("\U0001F4AC RAG Meeting Transcripts QA System")
    st.markdown("Ask questions about your meeting transcripts. All data stays local.")

    # Display sidebar
    display_sidebar()

    # Initialize the QA system if not already done
    if not st.session_state.system_initialized:
        with st.spinner("Initializing RAG system... This may take a moment."):
            qa_system, error = get_qa_system()

            if qa_system:
                st.session_state.qa_system = qa_system
                st.session_state.system_initialized = True
                st.success("System initialized successfully!")
            else:
                st.error(error)
                st.stop()

    # Display chat history
    for message in st.session_state.messages:
        display_chat_message(
            message["role"],
            message["content"],
            message.get("sources"),
        )

    # Chat input
    if question := st.chat_input("Ask a question about your meeting transcripts..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": question})
        display_chat_message("user", question)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    logger.info(f"Processing query: {question}")
                    result = st.session_state.qa_system.invoke({"query": question})

                    answer = result["result"]
                    sources = result["source_documents"]

                    # Display answer
                    st.markdown(answer)

                    # Display sources
                    if sources:
                        with st.expander(f"View {len(sources)} Sources"):
                            seen = set()
                            for i, doc in enumerate(sources, 1):
                                source = doc.metadata.get("source", "Unknown file")
                                snippet = doc.page_content[:200].replace("\n", " ")
                                key = (source, snippet)

                                if key in seen:
                                    continue
                                seen.add(key)

                                st.markdown(
                                    f"""
                                    <div class="source-box">
                                    <strong>{i}. [{source}]</strong><br>
                                    {snippet}...
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

                    # Add assistant message to chat
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )

                except Exception as e:
                    error_msg = f"Error processing question: {e}"
                    logger.error(error_msg, exc_info=True)
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": f"Sorry, I encountered an error: {e}",
                        }
                    )


if __name__ == "__main__":
    main()
