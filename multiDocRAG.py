import argparse
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

def load_documents(folder_path: str):
    from langchain_community.document_loaders import PyPDFLoader

    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"folder {folder_path} does not exist")
    documents = []
    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith('.pdf'):
            file_path = os.path.join(folder_path,filename)
            print(f"Loading: {filename}")
            try:
                loader = PyPDFLoader(file_path)
                pages = loader.load()
            except Exception as exc:
                raise RuntimeError(f"Cannot index {filename}") from exc
            if not any(page.page_content.strip() for page in pages):
                raise ValueError(f"No extractable text in {filename}")
            documents.extend(pages)
    return documents

def split_text(documents, chunk_size=1000, chunk_overlap=200):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap, #this creates a sliding window, making sure context is preserved between chunks
    )
    chunks = splitter.split_documents(documents=documents)
    print(f"Created {len(chunks)} chunks")
    return chunks

def create_embeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name)

SNAPSHOTS = ".multidoc-rag-v1"


def _active(root, *, create=False):
    marker = root / "active.json"
    if root.is_symlink() or marker.is_symlink():
        raise ValueError("Refusing a symlinked snapshot path")
    if not root.exists():
        if create:
            root.mkdir(parents=True)
            # Explicitly mark an unfinished first build. A missing marker on
            # an existing namespace must never reactivate a stale legacy index.
            with marker.open("x") as pending:
                json.dump({"format": SNAPSHOTS, "snapshot": None}, pending)
        return None
    if not marker.is_file():
        raise ValueError("Missing snapshot marker")
    manifest = json.loads(marker.read_text())
    if not (isinstance(manifest, dict) and manifest.get("format") == SNAPSHOTS
            and set(manifest) == {"format", "snapshot"}):
        raise ValueError("Unrecognized snapshot directory")
    record = manifest["snapshot"]
    if record is not None and not (
        isinstance(record, dict)
        and set(record) == {"collection", "model", "count"}
        and isinstance(record["model"], str)
        and type(record["count"]) is int and record["count"] > 0
        and isinstance(record["collection"], str)
        and re.fullmatch(r"rag_[0-9a-f]{64}", record["collection"])
    ):
        raise ValueError("Unrecognized snapshot marker")
    return record


def _snapshot(chunks, model):
    # Include provenance so identical text on distinct pages remains distinct.
    digest = hashlib.sha256()
    digest.update(json.dumps(model).encode())
    for doc in chunks:
        digest.update(json.dumps([doc.metadata, doc.page_content], sort_keys=True).encode())
    return {"collection": "rag_" + digest.hexdigest(), "model": model, "count": len(chunks)}


def create_vector_store(chunks, embedding_function, persist_directory="./chroma_db", *, model=None):
    from langchain_community.vectorstores import Chroma

    # A content-addressed build needs a repeatable sequence for hashing and writing.
    if not isinstance(chunks, (list, tuple)):
        chunks = list(chunks)
    model = model or getattr(embedding_function, "model_name", None)
    if not isinstance(model, str) or not model:
        raise ValueError("Specify the embedding model identity")
    if not chunks:
        raise ValueError("No text chunks to index")
    snapshot = _snapshot(chunks, model)
    root = Path(persist_directory) / SNAPSHOTS
    active = _active(root, create=True)
    store = Chroma(
        persist_directory=str(root),
        collection_name=snapshot["collection"],
        embedding_function=embedding_function,
    )
    if active == snapshot:
        if len(store) != len(chunks):
            raise RuntimeError("Incomplete active snapshot")
        return store
    if len(store) != len(chunks):
        # Retry incomplete builds with the same IDs. Other snapshots are untouched.
        for start in range(0, len(chunks), 512):
            batch = chunks[start:start + 512]
            ids = [str(i) for i in range(start, start + len(batch))]
            store.add_documents(batch, ids=ids)
        if len(store) != len(chunks):
            raise RuntimeError("Incomplete index, active snapshot unchanged")

    # Publish only after all writes succeed. Keep older collections for recovery.
    pending = NamedTemporaryFile("w", dir=root, delete=False)
    try:
        with pending:
            json.dump({"format": SNAPSHOTS, "snapshot": snapshot}, pending)
        os.replace(pending.name, root / "active.json")
    finally:
        Path(pending.name).unlink(missing_ok=True)
    return store


def open_vector_store(persist_directory, embedding_function, model):
    from langchain_community.vectorstores import Chroma

    root = Path(persist_directory) / SNAPSHOTS
    snapshot = _active(root)
    if snapshot is None:
        if not (root.parent / "chroma.sqlite3").is_file():
            raise RuntimeError("No completed snapshot. Retry with --rebuild.")
        # Read existing pre-snapshot indexes without converting them.
        store = Chroma(
            persist_directory=str(persist_directory),
            collection_name="rag_docs",
            embedding_function=embedding_function,
        )
        if not len(store):
            raise RuntimeError("Empty legacy collection. Retry with --rebuild.")
        return store
    if snapshot["model"] != model:
        raise ValueError("Use the indexed embedding model or rebuild with --rebuild")
    store = Chroma(
        persist_directory=str(root),
        collection_name=snapshot["collection"],
        embedding_function=embedding_function,
    )
    if len(store) != snapshot["count"]:
        raise RuntimeError("Incomplete active snapshot")
    return store


def format_docs(docs):
    """Format documents with source attribution for LLM context"""
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        content = doc.page_content
        formatted.append(f"[Source: {source}, Page: {page}]\n{content}")
    return "\n\n".join(formatted)

def log_query(query, answer, sources, log_file="query_history.jsonl"):
    """Log query and answer to JSONL file"""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "answer": answer,
        "sources": sources,
        "num_sources": len(sources)
    }

    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")

def _build_query(vector_store, k, model):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_ollama import ChatOllama

    llm = ChatOllama(model=model)
    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant.
        Answer ONLY using the context below.
        If the answer is not present, say "I don't know."

        Context:
        {context}

        Question:
        {questions}"""
    )

    chain = prompt | llm | StrOutputParser()

    def ask(query_text):
        source_docs = retriever.invoke(query_text)
        answer = chain.invoke({"context": format_docs(source_docs), "questions": query_text})
        sources = [
            {
                "filename": os.path.basename(doc.metadata.get("source", "Unknown")),
                "page": doc.metadata.get("page", "N/A"),
                "snippet": doc.page_content[:150] + "..."
            }
            for doc in source_docs
        ]
        return {"answer": answer, "sources": sources}

    return ask

def query_rag_system(query_text, vector_store, k=3, model="llama3"):
    ask = _build_query(vector_store, k, model)
    return ask(query_text)

def setup_cli_args():
    """Configure command-line arguments"""
    parser = argparse.ArgumentParser(
        description="Multi-Document RAG System - Query PDF documents using AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python multiDocRAG.py
  python multiDocRAG.py --docs ./my_docs --top-k 5
  python multiDocRAG.py --model llama2 --chunk-size 2000 --rebuild
        """
    )

    # Document/Database paths
    parser.add_argument(
        "--docs",
        type=str,
        default="./knowledge",
        help="Path to folder with PDF documents (default: ./knowledge)"
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="./chroma_db",
        help="Path to vector database (default: ./chroma_db)"
    )

    # Text splitting parameters
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Text chunk size in characters (default: 1000)"
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Chunk overlap in characters (default: 200)"
    )

    # Retrieval parameters
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=3,
        help="Number of documents to retrieve (default: 3)"
    )

    # Model selection
    parser.add_argument(
        "--model",
        type=str,
        default="llama3",
        help="Ollama model name (default: llama3)"
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="HuggingFace embedding model (default: all-MiniLM-L6-v2)"
    )

    # Logging and operations
    parser.add_argument(
        "--log-file",
        type=str,
        default="query_history.jsonl",
        help="Query history log file (default: query_history.jsonl)"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Index the full PDF folder, reusing an identical snapshot"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    return parser.parse_args()

def main():
    # Parse command-line arguments
    args = setup_cli_args()

    if args.verbose:
        print("Configuration:")
        print(f"  Docs folder: {args.docs}")
        print(f"  Database: {args.db_path}")
        print(f"  Model: {args.model}")
        print(f"  Chunk size: {args.chunk_size}")
        print(f"  Top-k: {args.top_k}")
        print(f"  Log file: {args.log_file}\n")

    log = Path(args.log_file).resolve()
    database = Path(args.db_path).resolve()
    if log.is_relative_to(database / SNAPSHOTS) or (
        log.parent == database and log.name.casefold().startswith("chroma.sqlite3")
    ):
        raise ValueError("Keep the log file separate from index storage")

    # Create embedding function
    embedding_function = create_embeddings(args.embedding_model)

    # Create or load vector store
    if args.rebuild or not os.path.exists(args.db_path):
        print("Creating vector database...")
        chunks = split_text(load_documents(args.docs), args.chunk_size, args.chunk_overlap)
        vector_store = create_vector_store(
            chunks, embedding_function, args.db_path, model=args.embedding_model
        )
        del chunks
        print("Vector database created successfully")
    else:
        print("Loading existing vector database...")
        vector_store = open_vector_store(args.db_path, embedding_function, args.embedding_model)

    print(f"\nRAG system ready! Using model: {args.model}")
    print(f"Retrieving top-{args.top_k} documents per query")
    print(f"Logging queries to: {args.log_file}\n")

    ask = None
    while True:
        query = input("\nAsk a question (or type 'exit' to quit): ")
        if query.lower() == 'exit':
            break

        print("Thinking...")
        if ask is None:
            ask = _build_query(vector_store, args.top_k, args.model)
        result = ask(query)

        print(f"\nAnswer:\n{result['answer']}")
        print("\nSources:")
        for i, source in enumerate(result['sources'], 1):
            print(f"  {i}. {source['filename']} (Page {source['page']})")

        # Log the query
        log_query(query, result['answer'], result['sources'], args.log_file)

if __name__ =="__main__":
    main()
