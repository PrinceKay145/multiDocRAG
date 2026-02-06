import os
import json
import argparse
from datetime import datetime
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores.pgembedding import EmbeddingStore
from langchain_core import embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def load_documents(folder_path: str):
    ## get pdfs from a folder_path, then load them into documents
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"folder {folder_path} does not exist")
    documents = []
    for filename in os.listdir(folder_path):
        if filename.endswith('.pdf'):
            file_path = os.path.join(folder_path,filename)
            print(f"Loading: {filename}")
            try:
                loader = PyPDFLoader(file_path)
                documents.extend(loader.load())
            except Exception as e:
                print(f"Error loading {filename}: {e}")
    return documents

def split_text(documents, chunk_size=1000, chunk_overlap=200):
    ## split documents into chunks, using RecursiveCharacterTextSplitter that split text by paragraphs then sentences... so related texts can stay together
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap, #this creates a sliding window, making sure context is preserved between chunks
    )
    chunks = splitter.split_documents(documents=documents)
    print(f"Created {len(chunks)} chunks")
    return chunks

def create_embeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    ## create embeddings for chunks
    embedding_function = HuggingFaceEmbeddings(model_name=model_name)
    return embedding_function

def create_vector_store(chunks, embedding_function, persist_directory="./chroma_db"):
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function,
        persist_directory=persist_directory,
        collection_name="rag_docs"
    )
    return vector_store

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

def query_rag_system(query_text, vector_store, k=3, model="llama3"):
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

    chain = (
        {
            "context": retriever | format_docs,
            "questions": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke(query_text)

    # Retrieve source documents separately to preserve metadata
    source_docs = retriever.invoke(query_text)
    sources = [
        {
            "filename": os.path.basename(doc.metadata.get("source", "Unknown")),
            "page": doc.metadata.get("page", "N/A"),
            "snippet": doc.page_content[:150] + "..."
        }
        for doc in source_docs
    ]

    return {
        "answer": answer,
        "sources": sources
    }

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
        help="Force rebuild of vector database"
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
        print(f"Configuration:")
        print(f"  Docs folder: {args.docs}")
        print(f"  Database: {args.db_path}")
        print(f"  Model: {args.model}")
        print(f"  Chunk size: {args.chunk_size}")
        print(f"  Top-k: {args.top_k}")
        print(f"  Log file: {args.log_file}\n")

    # Create embedding function
    embedding_function = create_embeddings(args.embedding_model)

    # Create or load vector store
    if args.rebuild or not os.path.exists(args.db_path):
        print("Creating vector database...")
        docs = load_documents(args.docs)
        chunks = split_text(docs, args.chunk_size, args.chunk_overlap)
        vector_store = create_vector_store(chunks, embedding_function, args.db_path)
        print("Vector database created successfully")
    else:
        print("Loading existing vector database...")
        vector_store = Chroma(
            persist_directory=args.db_path,
            collection_name="rag_docs"
        )

    print(f"\nRAG system ready! Using model: {args.model}")
    print(f"Retrieving top-{args.top_k} documents per query")
    print(f"Logging queries to: {args.log_file}\n")

    # Query loop
    while True:
        query = input("\nAsk a question (or type 'exit' to quit): ")
        if query.lower() == 'exit':
            break

        print("Thinking...")
        result = query_rag_system(query, vector_store, k=args.top_k, model=args.model)

        print(f"\nAnswer:\n{result['answer']}")
        print(f"\nSources:")
        for i, source in enumerate(result['sources'], 1):
            print(f"  {i}. {source['filename']} (Page {source['page']})")

        # Log the query
        log_query(query, result['answer'], result['sources'], args.log_file)

if __name__ =="__main__":
    main()