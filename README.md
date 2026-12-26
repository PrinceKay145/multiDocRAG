# Multi-Document RAG System

A Python-based Retrieval-Augmented Generation (RAG) system for querying multiple PDF documents using AI. Built with LangChain, Chroma vector database, and Ollama for local LLM inference.

## Inspiration

This project was inspired by the article [Building a Multi-Document RAG System](https://amanxai.com/2026/01/06/building-a-multi-document-rag-system/) by Aman. I've extended the original concept with additional features like source attribution, query logging, and CLI configuration to make it more production-ready and user-friendly.

## Features

- **Multi-PDF Processing**: Load and index multiple PDF documents from a folder
- **Source Attribution**: Every answer shows which PDF and page number it came from
- **Query History Logging**: Automatically logs all questions and answers with timestamps
- **Flexible CLI**: Configure chunk size, model selection, retrieval parameters, and more via command-line arguments
- **Vector Database**: Uses Chroma for efficient similarity search with persistent storage
- **Local LLM**: Powered by Ollama for private, offline AI inference
- **Semantic Chunking**: Smart text splitting that preserves context between chunks

## Fast checks

In a Python 3.10+ virtual environment, run these commands from the repository root.

```bash
python -m pip install langchain-core==1.2.9
python -m unittest tests.test_single_retrieval tests.test_indexing -v
```

The lightweight suite uses mocked providers and checks that one search supplies the prompt, displayed sources, and log call. It uses synthetic documents and mocked providers, so it runs offline after setup without downloading models or installing provider packages. It does not exercise the real PDF, embedding, Chroma, or Ollama integrations.

## Installation

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) installed and running
- At least one Ollama model pulled (e.g., `ollama pull llama3`)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/princekay145/mutlDocRAG.git
cd mutlDocRAG
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Add your PDF documents:
```bash
mkdir knowledge
# Copy your PDF files into the knowledge/ folder
```

## Usage

### Basic Usage

Run with default settings:
```bash
python multiDocRAG.py
```

This will:
- Look for PDFs in `./knowledge/`
- Use the `llama3` model
- Retrieve top 3 documents per query
- Log queries to `query_history.jsonl`

### Advanced Usage

```bash
# Use a different model
python multiDocRAG.py --model llama2

# Get more context (retrieve top 5 documents)
python multiDocRAG.py --top-k 5

# Use larger chunks for better context preservation
python multiDocRAG.py --chunk-size 1500 --chunk-overlap 300

# Point to a different documents folder
python multiDocRAG.py --docs ./my_documents

# Index the complete folder, reusing an identical snapshot
python multiDocRAG.py --rebuild

# Enable verbose output
python multiDocRAG.py -v

# Combine multiple options
python multiDocRAG.py --model mistral --top-k 4 --chunk-size 2000 --verbose
```

### CLI Options

| Option | Description | Default |
|--------|-------------|---------|
| `--docs` | Path to PDF documents folder | `./knowledge` |
| `--db-path` | Path to vector database | `./chroma_db` |
| `--chunk-size` | Text chunk size in characters | `1000` |
| `--chunk-overlap` | Chunk overlap in characters | `200` |
| `-k, --top-k` | Number of documents to retrieve | `3` |
| `--model` | Ollama model name | `llama3` |
| `--embedding-model` | HuggingFace embedding model | `all-MiniLM-L6-v2` |
| `--log-file` | Query history log file | `query_history.jsonl` |
| `--rebuild` | Build or reuse a snapshot for the complete folder | `False` |
| `-v, --verbose` | Enable verbose output | `False` |

### Rebuilds and recovery

Use `--rebuild` with the complete PDF folder and a single writer. A changed
set of chunks, source metadata or embedding model name selects a separate
collection under `--db-path/.multidoc-rag-v1/`. Identical inputs reuse the
same collection. If you change model weights under the same name, use a
new database path. Keep the log file outside the snapshot directory.

The active marker changes only after the new collection is complete.
Unreadable or textless PDFs stop the build. With no published snapshot,
a pre-existing `rag_docs` index remains usable. Keep using its original
embedding model. Older snapshots, incomplete builds and legacy data stay
on disk, including text from withdrawn documents. Rebuilding does not erase
that data. No index migration or cleanup is performed.

### Offline tests

After installing dependencies, run from the repository root.

```bash
python -m unittest discover -s tests -v
```

Default discovery also works. The integration suite generates temporary PDFs
and Chroma indexes, uses deterministic embeddings and stubs model generation.
For the core-only suite, use the Fast checks commands above.

### Example Session

```bash
$ python multiDocRAG.py

Loading existing vector database...

RAG system ready! Using model: llama3
Retrieving top-3 documents per query
Logging queries to: query_history.jsonl

Ask a question (or type 'exit' to quit): What is this document about?
Thinking...

Answer:
This document is a Master's thesis outline about using Large Language Models
for domain-specific applications, focusing on parameter-efficient fine-tuning
techniques.

Sources:
  1. thesis_outline.pdf (Page 0)
  2. thesis_outline.pdf (Page 1)
  3. thesis_outline.pdf (Page 3)

Ask a question (or type 'exit' to quit): exit
```

## How It Works

1. **Document Loading**: PDFs are loaded using LangChain's `PyPDFLoader`
2. **Text Splitting**: Documents are split into chunks using `RecursiveCharacterTextSplitter` (preserves paragraph structure)
3. **Embedding**: Chunks are embedded using HuggingFace's sentence-transformers model
4. **Vector Storage**: Embeddings are stored in a Chroma vector database for fast retrieval
5. **Query Processing**:
   - User query is embedded
   - Top-k most similar chunks are retrieved
   - Context + query are sent to the LLM
   - Answer is generated with source attribution
6. **Logging**: Query, answer, and sources are logged to JSONL file

## Project Structure

```
mutlDocRAG/
├── multiDocRAG.py          # Main application
├── README.md               # This file
├── TODO.md                 # Planned features
├── requirements.txt        # Python dependencies
├── .gitignore             # Git ignore rules
├── knowledge/             # Your PDF documents (not tracked)
├── chroma_db/             # Vector database (not tracked)
└── query_history.jsonl    # Query logs (not tracked)
```

## Query History

All queries are automatically logged to `query_history.jsonl` in JSONL format (one JSON object per line). Each entry includes:
- `timestamp`: ISO format timestamp
- `query`: The question asked
- `answer`: The LLM's response
- `sources`: List of source documents with file, page, and snippet
- `num_sources`: Count of sources used

Example entry:
```json
{
  "timestamp": "2026-02-06T15:30:45.123456",
  "query": "What is RAG?",
  "answer": "RAG stands for Retrieval-Augmented Generation...",
  "sources": [
    {"filename": "intro.pdf", "page": 5, "snippet": "..."},
    {"filename": "intro.pdf", "page": 6, "snippet": "..."}
  ],
  "num_sources": 2
}
```

## Troubleshooting

**"Error: Could not connect to Ollama"**
- Make sure Ollama is running: `ollama serve`
- Check that your model is installed: `ollama list`

**"No vector DB found"**
- First run will create the database (may take a few minutes)
- Ensure PDF files exist in your `--docs` folder

**"Rate limit" or performance issues**
- Reduce `--chunk-size` for faster processing
- Reduce `--top-k` for fewer retrieved documents
- Use a smaller/faster Ollama model

## Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## License

MIT License - Feel free to use this project for learning and development.

## Acknowledgments

- Original inspiration: [Building a Multi-Document RAG System](https://amanxai.com/2026/01/06/building-a-multi-document-rag-system/) by Aman
- Built with [LangChain](https://github.com/langchain-ai/langchain)
- Vector database: [Chroma](https://www.trychroma.com/)
- LLM inference: [Ollama](https://ollama.ai/)
- Embeddings: [HuggingFace Sentence Transformers](https://huggingface.co/sentence-transformers)

## Future Enhancements

See [TODO.md](TODO.md) for planned features and improvements.
