import os
import shutil
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.models import QueryRequest, QueryResponse, SourceDocument, IngestResponse
from app.ingest import ingest_documents_directory
from langchain_core.documents import Document
from app.retriever import (
    get_vectorstore, 
    build_bm25_retriever, 
    generate_sourced_answer, 
    get_bm25_retriever
)

# Initialize FastAPI App
app = FastAPI(
    title="Enterprise Document RAG Service",
    description="Production-grade, zero-hallucination Retrieval-Augmented Generation API for legal & compliance documents.",
    version="1.0.0"
)

# Enable CORS for standard integration layers (frontend, slackbots, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.on_event("startup")
async def startup_event():
    """
    On startup, load the Vector Store and attempt to rebuild the BM25 index
    from any previously ingested documents to ensure warm caching.
    """
    print("Bootstrapping Enterprise RAG services...")
    try:
        get_vectorstore()
        get_bm25_retriever()
        print("Warm-up complete: Vector DB and BM25 index initialized successfully.")
    except Exception as e:
        print(f"Warning on startup warm-up: {str(e)}")


@app.get("/health", status_code=status.HTTP_200_OK, tags=["System"])
async def health_check():
    """
    Verify application health, Vector DB readiness, and configuration loading.
    """
    try:
        # Simple test connection to Chroma
        vs = get_vectorstore()
        db_ok = vs is not None
    except Exception as e:
        db_ok = False
        
    return {
        "status": "healthy" if db_ok else "degraded",
        "llm_provider": settings.LLM_PROVIDER,
        "embedding_provider": settings.EMBEDDING_PROVIDER,
        "rerank_provider": settings.RERANK_PROVIDER,
        "chromadb_connection": "connected" if db_ok else "disconnected"
    }


@app.post("/query", response_model=QueryResponse, tags=["Retrieval & Generation"])
async def query_documents(request: QueryRequest):
    """
    Accepts a question, performs hybrid retrieval with BM25 and Vector Search,
    applies reranking, and passes top-K sources to the LLM to generate a zero-hallucination answer.
    """
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="Question query cannot be empty"
        )
        
    try:
        answer, sourced_docs = generate_sourced_answer(request.question)
        
        # Format retrieval metadata for sources list
        sources_list = []
        for doc in sourced_docs:
            sources_list.append(
                SourceDocument(
                    source_file=doc.metadata.get("source_file", "Unknown"),
                    page_number=doc.metadata.get("page_number"),
                    snippet=doc.page_content
                )
            )
            
        return QueryResponse(answer=answer, sources=sources_list)
        
    except Exception as e:
        print(f"Error serving query: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while compiling your request: {str(e)}"
        )


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def run_ingestion():
    """
    Scans the local documents/ directory, parses PDF, DOCX, and MD files,
    applies clean-up preprocessing, splits text chunks, and inserts them into the vector database.
    """
    try:
        # 1. Process files in documents/ directory
        processed_files, doc_chunks = ingest_documents_directory(settings.DOCUMENTS_DIR)
        
        if not doc_chunks:
            return IngestResponse(
                status="No new or valid files found to ingest",
                files_processed=[],
                chunks_created=0
            )
            
        # 2. Bulk upsert document chunks into ChromaDB
        vectorstore = get_vectorstore()
        vectorstore.add_documents(doc_chunks)
        
        # 3. Synchronously rebuild the BM25 index from all documents in vector store
        # This keeps keywords search completely up to date with new uploads
        results = vectorstore.get()
        all_docs = []
        if results and "documents" in results:
            for text, meta in zip(results["documents"], results["metadatas"]):
                all_docs.append(Document(page_content=text, metadata=meta))
        build_bm25_retriever(all_docs)
        
        return IngestResponse(
            status="success",
            files_processed=processed_files,
            chunks_created=len(doc_chunks)
        )
        
    except Exception as e:
        import traceback
        print("ERROR: Ingestion execution failed! Traceback:")
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}"
        )


@app.post("/upload", tags=["Ingestion"])
async def upload_documents(files: List[UploadFile] = File(...)):
    """
    Helper endpoint to upload raw legal/policy files directly to the server's documents directory.
    You must call /ingest after uploading to index them.
    """
    uploaded_files = []
    skipped_files = []
    
    for file in files:
        filename = os.path.basename(file.filename)
        ext = os.path.splitext(filename)[1].lower()
        
        if ext not in [".pdf", ".docx", ".md", ".markdown", ".txt"]:
            skipped_files.append(filename)
            continue
            
        destination = os.path.join(settings.DOCUMENTS_DIR, filename)
        
        # Save file to server disk
        with open(destination, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        uploaded_files.append(filename)
        
    return {
        "status": "success",
        "uploaded": uploaded_files,
        "skipped_due_to_unsupported_type": skipped_files,
        "message": "Files successfully uploaded to documents directory. Call the /ingest endpoint to rebuild the search index."
    }


# Serve the interactive dark-mode dashboard frontend automatically at http://localhost:8000/
# Create static directory path relative to app folder
static_dir_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/", StaticFiles(directory=static_dir_path, html=True), name="static")

