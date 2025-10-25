"""RAG Meeting Transcripts QA System - Core functionality."""

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

from langchain.chains import RetrievalQA
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from config import config

# Set up logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            Path(config.LOG_DIR) / "rag_meeting_qa.log", encoding="utf-8"
        ),
    ],
)
logger = logging.getLogger(__name__)


class RAGSystemError(Exception):
    """Base exception for RAG system errors."""

    pass


class TranscriptLoadError(RAGSystemError):
    """Raised when transcript loading fails."""

    pass


class VectorStoreError(RAGSystemError):
    """Raised when vector store operations fail."""

    pass


class LLMConnectionError(RAGSystemError):
    """Raised when LLM connection fails."""

    pass


def load_transcripts(directory: str) -> List[Document]:
    """
    Load all .txt files from the specified directory as LangChain documents.

    Args:
        directory: Path to the directory containing transcript files.

    Returns:
        List of Document objects with metadata.

    Raises:
        TranscriptLoadError: If directory doesn't exist or no transcripts found.
    """
    logger.info(f"Loading transcripts from {directory}")

    if not os.path.exists(directory):
        raise TranscriptLoadError(f"Directory not found: {directory}")

    if not os.path.isdir(directory):
        raise TranscriptLoadError(f"Path is not a directory: {directory}")

    documents = []
    txt_files = [f for f in os.listdir(directory) if f.endswith(".txt")]

    if not txt_files:
        raise TranscriptLoadError(
            f"No .txt files found in {directory}. "
            "Please add meeting transcripts to this folder."
        )

    for file in txt_files:
        file_path = os.path.join(directory, file)
        try:
            loader = TextLoader(file_path, encoding="utf-8")
            docs = loader.load()

            # Add filename as metadata to each document
            for doc in docs:
                doc.metadata["source"] = file
                doc.metadata["file_path"] = file_path

            documents.extend(docs)
            logger.info(f"Loaded {file}: {len(docs)} document(s)")

        except UnicodeDecodeError:
            logger.warning(
                f"Failed to decode {file} with UTF-8, trying with latin-1"
            )
            try:
                loader = TextLoader(file_path, encoding="latin-1")
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = file
                    doc.metadata["file_path"] = file_path
                documents.extend(docs)
                logger.info(f"Loaded {file} with latin-1: {len(docs)} document(s)")
            except Exception as e:
                logger.error(f"Failed to load {file}: {e}")
                continue

        except Exception as e:
            logger.error(f"Error loading {file}: {e}")
            continue

    if not documents:
        raise TranscriptLoadError(
            f"No documents could be loaded from {directory}. "
            "Check file encodings and permissions."
        )

    logger.info(f"Successfully loaded {len(documents)} document(s) from {len(txt_files)} file(s)")
    return documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into manageable chunks for embedding and retrieval.

    Args:
        documents: List of Document objects to chunk.

    Returns:
        List of chunked Document objects.
    """
    logger.info(
        f"Chunking {len(documents)} document(s) with size={config.CHUNK_SIZE}, "
        f"overlap={config.CHUNK_OVERLAP}"
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(documents)

    logger.info(f"Created {len(chunks)} chunks")
    return chunks


def create_vector_store(
    chunks: Optional[List[Document]] = None, force_rebuild: bool = False
) -> Chroma:
    """
    Create or load the Chroma vector database.

    Args:
        chunks: Document chunks to embed and store. Required if force_rebuild is True.
        force_rebuild: If True, rebuild the vector store even if it exists.

    Returns:
        Chroma vector store instance.

    Raises:
        VectorStoreError: If vector store creation fails.
    """
    persist_dir = config.CHROMA_DB_DIR

    try:
        embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

        # Check if vector store already exists
        if os.path.exists(persist_dir) and not force_rebuild:
            logger.info(f"Loading existing vector store from {persist_dir}")
            vector_store = Chroma(
                persist_directory=persist_dir, embedding_function=embeddings
            )

            # Verify it has data
            try:
                collection = vector_store._collection
                count = collection.count()
                if count > 0:
                    logger.info(f"Loaded vector store with {count} embeddings")
                    return vector_store
                else:
                    logger.warning("Vector store exists but is empty, rebuilding...")
            except Exception as e:
                logger.warning(f"Error checking vector store: {e}, rebuilding...")

        # Create new vector store
        if chunks is None:
            raise VectorStoreError(
                "Chunks required to create vector store. "
                "Load and chunk transcripts first."
            )

        if not chunks:
            raise VectorStoreError("No chunks provided to create vector store")

        logger.info(f"Creating new vector store with {len(chunks)} chunks")
        vector_store = Chroma.from_documents(
            documents=chunks, embedding=embeddings, persist_directory=persist_dir
        )

        logger.info(f"Vector store created successfully at {persist_dir}")
        return vector_store

    except Exception as e:
        raise VectorStoreError(f"Failed to create/load vector store: {e}")


def setup_rag_system(vector_store: Chroma) -> RetrievalQA:
    """
    Set up a Retrieval-Augmented Generation (RAG) system.

    Args:
        vector_store: The Chroma vector store to use for retrieval.

    Returns:
        RetrievalQA chain ready for queries.

    Raises:
        LLMConnectionError: If connection to Ollama fails.
    """
    logger.info(f"Setting up RAG system with model: {config.OLLAMA_MODEL}")

    try:
        llm = OllamaLLM(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL)

        # Test the connection
        try:
            test_response = llm.invoke("test")
            logger.info("Successfully connected to Ollama")
        except Exception as e:
            raise LLMConnectionError(
                f"Failed to connect to Ollama at {config.OLLAMA_BASE_URL}. "
                f"Make sure Ollama is running and the model '{config.OLLAMA_MODEL}' is available. "
                f"Error: {e}"
            )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type=config.CHAIN_TYPE,
            retriever=vector_store.as_retriever(
                search_kwargs={"k": config.RETRIEVAL_K}
            ),
            return_source_documents=True,
        )

        logger.info("RAG system setup complete")
        return qa_chain

    except LLMConnectionError:
        raise
    except Exception as e:
        raise RAGSystemError(f"Failed to setup RAG system: {e}")


def initialize_system(force_rebuild: bool = False) -> RetrievalQA:
    """
    Initialize the complete RAG system.

    Args:
        force_rebuild: If True, rebuild the vector store even if it exists.

    Returns:
        Configured RetrievalQA chain.

    Raises:
        RAGSystemError: If initialization fails.
    """
    logger.info("Initializing RAG system...")

    # Ensure directories exist
    config.ensure_directories()

    # Validate configuration
    config_issues = config.validate()
    if config_issues:
        raise RAGSystemError(
            f"Configuration validation failed:\n" + "\n".join(f"  - {i}" for i in config_issues)
        )

    # Try to load existing vector store first
    if not force_rebuild and os.path.exists(config.CHROMA_DB_DIR):
        try:
            vector_store = create_vector_store(force_rebuild=False)
            qa_system = setup_rag_system(vector_store)
            logger.info("System initialized using existing vector store")
            return qa_system
        except Exception as e:
            logger.warning(f"Could not use existing vector store: {e}")
            logger.info("Will rebuild vector store from transcripts")

    # Load and process transcripts
    documents = load_transcripts(config.TRANSCRIPT_DIR)
    chunks = chunk_documents(documents)
    vector_store = create_vector_store(chunks, force_rebuild=True)
    qa_system = setup_rag_system(vector_store)

    logger.info("System initialized successfully")
    return qa_system


def main():
    """
    Main entry point: loads transcripts, creates vector store, and starts an interactive QA loop.
    """
    try:
        # Initialize the system
        qa_system = initialize_system()

        print("\n" + "=" * 60)
        print("RAG Meeting QA System Ready!")
        print("=" * 60)
        print("Type your questions or 'exit' to quit.")
        print("Type 'rebuild' to rebuild the vector store from transcripts.")
        print("=" * 60 + "\n")

        while True:
            try:
                query = input("\nEnter your question (or 'exit'/'rebuild'): ").strip()

                if query.lower() == "exit":
                    print("\nGoodbye!")
                    break

                if query.lower() == "rebuild":
                    print("\nRebuilding vector store...")
                    qa_system = initialize_system(force_rebuild=True)
                    print("Vector store rebuilt successfully!\n")
                    continue

                if not query:
                    print("Please enter a question.")
                    continue

                logger.info(f"Processing query: {query}")
                result = qa_system.invoke({"query": query})

                print("\n" + "-" * 60)
                print("Answer:", result["result"])
                print("\nSources:")
                for i, doc in enumerate(result["source_documents"], 1):
                    source = doc.metadata.get("source", "Unknown file")
                    snippet = doc.page_content[:150].replace("\n", " ")
                    print(f"{i}. [{source}] {snippet}...")
                print("-" * 60)

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error processing query: {e}")
                print(f"\nError: {e}")
                print("Please try again or type 'exit' to quit.")

    except TranscriptLoadError as e:
        logger.error(f"Transcript loading failed: {e}")
        print(f"\nError: {e}")
        print(f"\nPlease add .txt transcript files to: {config.TRANSCRIPT_DIR}")
        sys.exit(1)

    except LLMConnectionError as e:
        logger.error(f"LLM connection failed: {e}")
        print(f"\nError: {e}")
        print("\nPlease ensure:")
        print(f"  1. Ollama is running (try: ollama serve)")
        print(f"  2. Model is available (try: ollama pull {config.OLLAMA_MODEL})")
        sys.exit(1)

    except RAGSystemError as e:
        logger.error(f"System error: {e}")
        print(f"\nError: {e}")
        sys.exit(1)

    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        print(f"\nUnexpected error: {e}")
        print("Check logs for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
