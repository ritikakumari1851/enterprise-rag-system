import os
import sys

# Ensure the root of the project is in the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.config import settings
from app.ingest import ingest_documents_directory
from app.retriever import get_vectorstore, build_bm25_retriever, generate_sourced_answer


def run_pipeline_test():
    print("=" * 80)
    print("Starting Enterprise RAG Local Pipeline Verification Test")
    print("=" * 80)

    # Double check settings
    print(f"Configurations Loaded:")
    print(f"  - Embedding Provider: {settings.EMBEDDING_PROVIDER}")
    print(f"  - LLM Provider: {settings.LLM_PROVIDER}")
    print(f"  - Reranker: {settings.RERANK_PROVIDER}")
    print(f"  - Documents Directory: {settings.DOCUMENTS_DIR}")
    print(f"  - Vector Store: {settings.CHROMA_PERSIST_DIR}")
    print("-" * 80)

    # Make sure we have a .env file configured if needed, or print warning
    if settings.LLM_PROVIDER == "openai" and not settings.OPENAI_API_KEY:
        print("WARNING: OPENAI_API_KEY is not set. The LLM calls will fail unless you configure an API key.")
        print("For testing, you can rename '.env.example' to '.env' and insert your OpenAI Key.")
        print("Alternatively, you can configure GROQ or local OLLAMA.")
        print("=" * 80)
        return

    # 1. Ingestion Phase
    print("\n1. INGESTION PHASE:")
    print(f"Scanning '{settings.DOCUMENTS_DIR}' for files...")
    
    # Ingest documents directory
    processed_files, doc_chunks = ingest_documents_directory(settings.DOCUMENTS_DIR)
    
    print(f"  - Processed Files: {processed_files}")
    print(f"  - Generated Chunks: {len(doc_chunks)}")
    
    if not doc_chunks:
        print("  - ERROR: No document chunks created! Make sure sample compliance documents are in the directory.")
        return

    # Insert into ChromaDB
    print("\nInserting chunks into ChromaDB Vector Store...")
    vectorstore = get_vectorstore()
    vectorstore.add_documents(doc_chunks)
    print("  - ChromaDB insertion complete.")

    # Build BM25 Index
    print("Building BM25 Sparse Index...")
    build_bm25_retriever(doc_chunks)
    print("  - BM25 Index successfully built.")
    print("-" * 80)

    # 2. Querying Phase
    test_queries = [
        # Precise keyword matching & synonym semantic matching
        "What is the password complexity requirement?",
        # Numeric retrieval check
        "How long must client case files be stored for intellectual property matters?",
        # Boolean constraints / rule checking
        "Can remote workers use personal laptops for client-facing work?",
        # Hallucination / out-of-bounds check (not present in document)
        "What is the policy for expense reports and corporate travel reimbursement?"
    ]

    print("\n2. RETRIEVAL & ANSWER GENERATION PHASE:")
    for idx, query in enumerate(test_queries, 1):
        print(f"\nQUERY #{idx}: '{query}'")
        try:
            answer, sources = generate_sourced_answer(query)
            print(f"ANSWER:\n{answer}")
            print("\nSOURCES:")
            if sources:
                for s_idx, doc in enumerate(sources, 1):
                    src_file = doc.metadata.get("source_file", "Unknown")
                    page_num = doc.metadata.get("page_number", "N/A")
                    score_info = f" | Rerank Score: {doc.metadata['rerank_score']:.4f}" if "rerank_score" in doc.metadata else ""
                    print(f"  [{s_idx}] File: {src_file} | Page: {page_num}{score_info}")
            else:
                print("  No sources retrieved.")
        except Exception as e:
            print(f"  ERROR executing query: {str(e)}")
        print("-" * 80)

    print("\nTest Run Completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    run_pipeline_test()
