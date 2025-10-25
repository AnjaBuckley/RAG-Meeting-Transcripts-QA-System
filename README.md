# Local RAG Meeting Transcripts QA System

"Welcome to your local Retrieval-Augmented Generation (RAG) Meeting Transcripts QA system! This project lets you ask questions about your meeting transcripts by leveraging Ollama language models and embeddings—all running locally on your machine."

## What does it do?

- **Loads** your meeting transcripts (as `.txt` files)
- **Splits** them into smart, searchable chunks
- **Embeds** them using HuggingFace models
- **Stores** them in a local Chroma vector database with persistence
- **Answers** your questions with sources using a local Ollama LLM (like qwen3)
- **Provides** both CLI and Streamlit interfaces for easy interaction

## New Features

### Enhanced Capabilities
- **Smart Vector Store Persistence**: Automatically reuses existing embeddings to save time
- **Comprehensive Error Handling**: Clear error messages and graceful degradation
- **Robust Logging**: Detailed logs for debugging and monitoring
- **Configuration Management**: Easy customization via environment variables
- **Type Safety**: Full type hints for better IDE support and fewer bugs
- **Enhanced Streamlit UI**: Chat history, statistics dashboard, and rebuild options
- **Database Inspector**: Command-line tool to analyze your vector database

### Improved User Experience
- **Chat History**: Keep track of your conversations in the Streamlit UI
- **Statistics Dashboard**: See how many transcripts and embeddings are loaded
- **Rebuild on Demand**: Refresh the vector store when you add new transcripts
- **Better Error Messages**: Helpful suggestions when things go wrong
- **Multiple File Encoding Support**: Handles both UTF-8 and Latin-1 encoded files

## System Requirements

- **Disk Space**:
  - At least 16GB free space for the Docker image and Ollama model
  - qwen3:8b model size: ~8GB
  - Additional space for your meeting transcripts and the vector database
- **RAM**: 16GB recommended
- **Docker**: If using Docker setup
- **Python**: 3.9+ if using local setup

## Setup Instructions

You can run this application either directly on your machine or using Docker. Choose the method that works best for you:

### Option A: Docker Setup (Recommended for easy setup)

1. **Clone this repository**
   ```bash
   git clone https://github.com/AnjaBuckley/RAG-Meeting-Transcripts-QA-System.git
   cd RAG-Meeting-Transcripts-QA-System
   ```

2. **Prepare your meeting transcripts**
   - Create a folder called `meeting_transcripts` in the project root
   - Add your `.txt` transcript files to this folder

3. **Build and run the Docker container**
   ```bash
   # Build the Docker image
   docker build -t rag-meeting-qa .

   # Run the container
   docker run -d \
     -p 8501:8501 \
     -v $(pwd)/meeting_transcripts:/app/meeting_transcripts \
     -v $(pwd)/chroma_db:/app/chroma_db \
     --name rag-meeting-qa \
     rag-meeting-qa
   ```

4. **Access the application**
   - Open your browser and go to http://localhost:8501
   - The first startup might take a few minutes as it downloads the Ollama model

### Option B: Local Setup

1. **Clone this repository**
   ```bash
   git clone https://github.com/AnjaBuckley/RAG-Meeting-Transcripts-QA-System.git
   cd RAG-Meeting-Transcripts-QA-System
   ```

2. **Install dependencies**

   It's best to use a virtual environment. With [uv](https://github.com/astral-sh/uv):
   ```bash
   uv venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   uv pip install -r requirements.txt
   ```

   Or with standard pip:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Prepare your meeting transcripts**
   - Create a folder called `meeting_transcripts` in the project root
   - Add your `.txt` transcript files to this folder

4. **Start your Ollama model**
   - Make sure you have [Ollama](https://ollama.com/) installed and running locally
   - Pull a model (e.g., qwen3:8b):
     ```bash
     ollama pull qwen3:8b
     ollama serve
     ```

5. **Run the QA system**

   #### A. Streamlit Interface (Recommended!)
   ```bash
   streamlit run rag_streamlit.py
   ```

   This will open a browser window at http://localhost:8501 with:
   - Interactive chat interface with history
   - Statistics dashboard showing loaded transcripts and embeddings
   - Source citations for every answer
   - Option to rebuild the vector store
   - Clear chat history button

   #### B. Command Line Interface
   ```bash
   python rag_meeting_qa.py
   ```

   CLI features:
   - Interactive question-answer loop
   - Type `rebuild` to rebuild the vector store from transcripts
   - Type `exit` to quit

## Configuration

You can customize the system behavior using environment variables:

```bash
# Model Configuration
export OLLAMA_MODEL="qwen3:8b"                    # Change the LLM model
export EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"

# Directories
export TRANSCRIPT_DIR="./meeting_transcripts"
export CHROMA_DB_DIR="./chroma_db"
export LOG_DIR="./logs"

# Text Processing
export CHUNK_SIZE="1000"                          # Size of text chunks
export CHUNK_OVERLAP="100"                        # Overlap between chunks

# Retrieval
export RETRIEVAL_K="5"                            # Number of documents to retrieve

# Logging
export LOG_LEVEL="INFO"                           # DEBUG, INFO, WARNING, ERROR
```

## Database Inspection Utility

Inspect and analyze your vector database:

```bash
# Show database statistics (default)
python inspect_chroma_db.py --stats

# List records
python inspect_chroma_db.py --list --limit 5

# List records with full content
python inspect_chroma_db.py --list --limit 5 --verbose

# Search the database
python inspect_chroma_db.py --search "meeting agenda" --top-k 3

# Combine options
python inspect_chroma_db.py --stats --list --limit 3
```

## Example Usage

### Streamlit Interface

1. Open http://localhost:8501
2. Type your question in the chat input
3. View the answer with expandable source citations
4. Browse chat history
5. Check statistics in the sidebar
6. Rebuild vector store when you add new transcripts

### CLI Interface

```
Enter your question (or 'exit'/'rebuild'): What did we decide about the Q3 roadmap?

------------------------------------------------------------
Answer: Based on the meeting transcript, the team decided to focus
on three key initiatives for Q3: improving the user authentication
system, implementing the new dashboard, and migrating to the cloud
infrastructure.

Sources:
1. [meeting_2024_01_15.txt] The Q3 roadmap discussion revealed that
we need to prioritize three major initiatives. First, we'll upgrade...
2. [meeting_2024_01_22.txt] Following up on last week's roadmap
discussion, the team agreed on the implementation timeline...
------------------------------------------------------------
```

## Troubleshooting

### Common Issues

**Ollama not found?**
- Make sure it's installed and running (`ollama serve`)
- Verify the model is available: `ollama list`
- Try pulling the model: `ollama pull qwen3:8b`

**No transcripts found?**
- Ensure your `.txt` files are in the `meeting_transcripts` folder
- Check file permissions
- Verify files have content and proper encoding (UTF-8 or Latin-1)

**Vector store issues?**
- Delete the `chroma_db` folder and let it rebuild
- Use the `--rebuild` command in CLI or rebuild button in Streamlit
- Check logs in the `logs` directory for detailed error messages

**Dependency errors?**
- Ensure Python 3.9+ is installed: `python --version`
- Activate your virtual environment
- Reinstall dependencies: `pip install -r requirements.txt --upgrade`

**Streamlit not opening?**
- Make sure Streamlit is installed: `pip install streamlit`
- Check if port 8501 is available
- Try specifying a different port: `streamlit run rag_streamlit.py --server.port 8502`

**Docker issues?**
- Make sure Docker is installed and running
- Check logs: `docker logs rag-meeting-qa`
- Restart container: `docker restart rag-meeting-qa`
- Stop container: `docker stop rag-meeting-qa`
- Remove container: `docker rm rag-meeting-qa`

### Checking Logs

Logs are stored in the `logs` directory:
- `rag_meeting_qa.log` - CLI application logs
- `rag_streamlit.log` - Streamlit application logs

View recent logs:
```bash
tail -f logs/rag_meeting_qa.log
```

## How It Works

This project uses several powerful technologies:

- **[LangChain](https://python.langchain.com/)**: Orchestrates the RAG pipeline
- **[ChromaDB](https://www.trychroma.com/)**: Local vector database for embeddings
- **[HuggingFace Sentence Transformers](https://www.sbert.net/)**: Creates semantic embeddings
- **[Ollama](https://ollama.com/)**: Runs local LLM models
- **[Streamlit](https://streamlit.io/)**: Provides the interactive web interface

### The RAG Pipeline

1. **Document Loading**: Reads `.txt` files from the transcripts directory
2. **Text Splitting**: Breaks documents into chunks with overlap for context
3. **Embedding**: Converts text chunks to vector embeddings
4. **Storage**: Persists embeddings in ChromaDB for fast retrieval
5. **Query Processing**: Embeds your question and finds relevant chunks
6. **Answer Generation**: Sends relevant chunks to Ollama LLM for answer generation
7. **Source Citation**: Returns answer with source documents

## Project Structure

```
RAG-Meeting-Transcripts-QA-System/
├── config.py                 # Configuration management
├── rag_meeting_qa.py        # Core RAG functionality + CLI
├── rag_streamlit.py         # Streamlit web interface
├── inspect_chroma_db.py     # Database inspection utility
├── requirements.txt         # Python dependencies
├── Dockerfile              # Docker configuration
├── .gitignore              # Git ignore patterns
├── README.md               # This file
├── meeting_transcripts/    # Your transcript files (create this)
├── chroma_db/              # Vector database (auto-created)
└── logs/                   # Application logs (auto-created)
```

## Contributing

Contributions are welcome! Please feel free to:

- Report bugs or issues
- Suggest new features
- Submit pull requests
- Improve documentation

## License

See LICENSE file for details.

---

Enjoy asking questions about your meetings! If you have ideas or run into issues, feel free to open an issue or contribute.
