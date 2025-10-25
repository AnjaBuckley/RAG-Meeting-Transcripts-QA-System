"""Configuration settings for the RAG Meeting Transcripts QA System."""

import os
from pathlib import Path
from typing import Optional


class Config:
    """Configuration class for RAG system settings."""

    # Directories
    TRANSCRIPT_DIR: str = os.getenv("TRANSCRIPT_DIR", "./meeting_transcripts")
    CHROMA_DB_DIR: str = os.getenv("CHROMA_DB_DIR", "./chroma_db")
    LOG_DIR: str = os.getenv("LOG_DIR", "./logs")

    # Model settings
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Text processing
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Retrieval settings
    RETRIEVAL_K: int = int(os.getenv("RETRIEVAL_K", "5"))
    CHAIN_TYPE: str = os.getenv("CHAIN_TYPE", "stuff")

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    @classmethod
    def ensure_directories(cls) -> None:
        """Create necessary directories if they don't exist."""
        Path(cls.TRANSCRIPT_DIR).mkdir(parents=True, exist_ok=True)
        Path(cls.CHROMA_DB_DIR).mkdir(parents=True, exist_ok=True)
        Path(cls.LOG_DIR).mkdir(parents=True, exist_ok=True)

    @classmethod
    def validate(cls) -> list[str]:
        """Validate configuration and return list of issues."""
        issues = []

        if cls.CHUNK_SIZE <= 0:
            issues.append(f"CHUNK_SIZE must be positive, got {cls.CHUNK_SIZE}")

        if cls.CHUNK_OVERLAP < 0:
            issues.append(f"CHUNK_OVERLAP must be non-negative, got {cls.CHUNK_OVERLAP}")

        if cls.CHUNK_OVERLAP >= cls.CHUNK_SIZE:
            issues.append(
                f"CHUNK_OVERLAP ({cls.CHUNK_OVERLAP}) must be less than CHUNK_SIZE ({cls.CHUNK_SIZE})"
            )

        if cls.RETRIEVAL_K <= 0:
            issues.append(f"RETRIEVAL_K must be positive, got {cls.RETRIEVAL_K}")

        return issues


# Create a default config instance
config = Config()
