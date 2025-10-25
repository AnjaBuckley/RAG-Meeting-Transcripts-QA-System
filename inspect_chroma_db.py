"""Utility script to inspect and analyze the Chroma vector database."""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from config import config


def get_db_stats(persist_directory: str) -> Dict:
    """
    Get statistics about the vector database.

    Args:
        persist_directory: Path to the Chroma database directory.

    Returns:
        Dictionary with database statistics.
    """
    try:
        embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
        vector_store = Chroma(
            persist_directory=persist_directory, embedding_function=embeddings
        )

        collection = vector_store._collection
        results = collection.get(include=["documents", "metadatas"])

        docs = results["documents"]
        metas = results["metadatas"]

        # Collect statistics
        sources = set()
        total_chars = 0

        for meta in metas:
            if "source" in meta:
                sources.add(meta["source"])

        for doc in docs:
            total_chars += len(doc)

        return {
            "total_documents": len(docs),
            "unique_sources": len(sources),
            "source_files": sorted(list(sources)),
            "total_characters": total_chars,
            "avg_doc_length": total_chars // len(docs) if docs else 0,
        }

    except Exception as e:
        print(f"Error accessing database: {e}")
        sys.exit(1)


def display_records(
    persist_directory: str, limit: int = None, verbose: bool = False
) -> None:
    """
    Display records from the vector database.

    Args:
        persist_directory: Path to the Chroma database directory.
        limit: Maximum number of records to display (None for all).
        verbose: If True, display full documents instead of snippets.
    """
    try:
        embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
        vector_store = Chroma(
            persist_directory=persist_directory, embedding_function=embeddings
        )

        collection = vector_store._collection
        results = collection.get(include=["documents", "metadatas"])

        docs = results["documents"]
        metas = results["metadatas"]

        total = len(docs)
        display_count = min(limit, total) if limit else total

        print(f"\n{'=' * 80}")
        print(f"Displaying {display_count} of {total} records")
        print(f"{'=' * 80}\n")

        for i, (doc, meta) in enumerate(zip(docs[:display_count], metas[:display_count]), 1):
            source = meta.get("source", "Unknown")
            file_path = meta.get("file_path", "N/A")

            print(f"Record {i}/{total}:")
            print(f"  Source: {source}")
            print(f"  File Path: {file_path}")
            print(f"  Document Length: {len(doc)} characters")

            if verbose:
                print(f"  Full Document:\n{doc}")
            else:
                snippet = doc[:300].replace("\n", " ")
                print(f"  Document Preview: {snippet}...")

            print(f"{'-' * 80}\n")

    except Exception as e:
        print(f"Error displaying records: {e}")
        sys.exit(1)


def search_database(persist_directory: str, query: str, k: int = 5) -> None:
    """
    Search the vector database with a query.

    Args:
        persist_directory: Path to the Chroma database directory.
        query: Search query string.
        k: Number of results to return.
    """
    try:
        embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
        vector_store = Chroma(
            persist_directory=persist_directory, embedding_function=embeddings
        )

        results = vector_store.similarity_search(query, k=k)

        print(f"\n{'=' * 80}")
        print(f"Search Results for: '{query}'")
        print(f"Found {len(results)} results")
        print(f"{'=' * 80}\n")

        for i, doc in enumerate(results, 1):
            source = doc.metadata.get("source", "Unknown")
            snippet = doc.page_content[:300].replace("\n", " ")

            print(f"Result {i}:")
            print(f"  Source: {source}")
            print(f"  Content: {snippet}...")
            print(f"{'-' * 80}\n")

    except Exception as e:
        print(f"Error searching database: {e}")
        sys.exit(1)


def main():
    """Main entry point for the inspection utility."""
    parser = argparse.ArgumentParser(
        description="Inspect and analyze the Chroma vector database"
    )

    parser.add_argument(
        "--db-path",
        type=str,
        default=config.CHROMA_DB_DIR,
        help=f"Path to Chroma database (default: {config.CHROMA_DB_DIR})",
    )

    parser.add_argument(
        "--stats",
        action="store_true",
        help="Display database statistics",
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List all records in the database",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Limit number of records to display (default: 10)",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Display full documents instead of snippets",
    )

    parser.add_argument(
        "--search",
        type=str,
        help="Search the database with a query",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of search results to return (default: 5)",
    )

    args = parser.parse_args()

    # Check if database exists
    if not Path(args.db_path).exists():
        print(f"Error: Database not found at {args.db_path}")
        print(f"Please run the main application first to create the database.")
        sys.exit(1)

    # If no action specified, show stats by default
    if not any([args.stats, args.list, args.search]):
        args.stats = True

    # Display statistics
    if args.stats:
        print(f"\n{'=' * 80}")
        print(f"Database Statistics")
        print(f"{'=' * 80}")
        print(f"Database Path: {args.db_path}\n")

        stats = get_db_stats(args.db_path)

        print(f"Total Documents: {stats['total_documents']}")
        print(f"Unique Source Files: {stats['unique_sources']}")
        print(f"Total Characters: {stats['total_characters']:,}")
        print(f"Average Document Length: {stats['avg_doc_length']} characters")

        if stats['source_files']:
            print(f"\nSource Files:")
            for source in stats['source_files']:
                print(f"  - {source}")

        print(f"{'=' * 80}\n")

    # List records
    if args.list:
        display_records(args.db_path, limit=args.limit, verbose=args.verbose)

    # Search database
    if args.search:
        search_database(args.db_path, args.search, k=args.top_k)


if __name__ == "__main__":
    main()
