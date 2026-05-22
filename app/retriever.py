import os
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama

from app.config import settings

# Global variables for caching retrievers and embeddings to optimize speed
_embeddings = None
_vectorstore = None
_bm25_retriever = None


def get_embeddings():
    """
    Initializes and caches the configured Embedding model.
    """
    global _embeddings
    if _embeddings is not None:
        return _embeddings

    if settings.EMBEDDING_PROVIDER == "openai":
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER is 'openai'")
        _embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small", 
            openai_api_key=settings.OPENAI_API_KEY
        )
    else:
        # Defaulting to local HuggingFace embeddings for full offline capability
        print("Initializing local HuggingFace Embeddings (all-MiniLM-L6-v2)...")
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            encode_kwargs={"normalize_embeddings": True}
        )
    return _embeddings


def get_vectorstore() -> Chroma:
    """
    Initializes and caches the persistent ChromaDB Vector Store.
    """
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    embeddings = get_embeddings()
    _vectorstore = Chroma(
        persist_directory=settings.CHROMA_PERSIST_DIR,
        embedding_function=embeddings
    )
    return _vectorstore


def get_llm():
    """
    Initializes the configured LLM client.
    """
    if settings.LLM_PROVIDER == "openai":
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER is 'openai'")
        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=settings.TEMPERATURE,
            openai_api_key=settings.OPENAI_API_KEY
        )
    elif settings.LLM_PROVIDER == "groq":
        if not settings.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER is 'groq'")
        
        # Defensive importing to handle various LangChain release structures
        try:
            from langchain_groq import ChatGroq
        except ImportError:
            try:
                from langchain_community.chat_models.groq import ChatGroq
            except ImportError:
                try:
                    from langchain_community.chat_models import ChatGroq
                except ImportError:
                    raise ImportError(
                        "Could not import ChatGroq. Please install the langchain-groq partner package: "
                        "pip install langchain-groq"
                    )
        
        return ChatGroq(
            model=settings.GROQ_MODEL,
            temperature=settings.TEMPERATURE,
            groq_api_key=settings.GROQ_API_KEY
        )
    elif settings.LLM_PROVIDER == "ollama":
        print(f"Connecting to Ollama model '{settings.OLLAMA_MODEL}' at {settings.OLLAMA_BASE_URL}...")
        return ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=settings.TEMPERATURE
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {settings.LLM_PROVIDER}")


def build_bm25_retriever(documents: List[Document]):
    """
    Initializes and caches the BM25 sparse keyword retriever using the provided document chunks.
    """
    global _bm25_retriever
    if not documents:
        _bm25_retriever = None
        return None
    
    # Configure BM25 to return top-10 candidates
    _bm25_retriever = BM25Retriever.from_documents(documents)
    _bm25_retriever.k = 10
    return _bm25_retriever


def get_bm25_retriever() -> BM25Retriever:
    """
    Retrieves the cached BM25 retriever. If not cached, it rebuilds it from the vector store documents.
    """
    global _bm25_retriever
    if _bm25_retriever is not None:
        return _bm25_retriever

    # Fetch all chunks from Chroma to bootstrap the BM25 index
    vectorstore = get_vectorstore()
    try:
        results = vectorstore.get()
        if results and "documents" in results and results["documents"]:
            docs = []
            for doc_text, metadata in zip(results["documents"], results["metadatas"]):
                docs.append(Document(page_content=doc_text, metadata=metadata))
            build_bm25_retriever(docs)
    except Exception as e:
        print(f"Warning: Could not bootstrap BM25 from Chroma: {str(e)}")
    
    return _bm25_retriever


def rerank_documents(query: str, documents: List[Document]) -> List[Document]:
    """
    Reranks the retrieved document list based on semantic relevance to the query.
    Supports:
    - 'cohere': Calls Cohere's Rerank API (requires COHERE_API_KEY).
    - 'local': Uses sentence-transformers Cross-Encoder (runs fully local).
    - 'none': Returns the documents unchanged (filtered to RERANK_TOP_K).
    """
    if not documents:
        return []

    provider = settings.RERANK_PROVIDER
    top_k = settings.RERANK_TOP_K

    if provider == "cohere":
        if not settings.COHERE_API_KEY:
            raise ValueError("COHERE_API_KEY is required when RERANK_PROVIDER is 'cohere'")
        
        print("Using Cohere Rerank...")
        import cohere
        co = cohere.Client(api_key=settings.COHERE_API_KEY)
        
        # Prepare inputs for Cohere client
        docs_text = [doc.page_content for doc in documents]
        response = co.rerank(
            model=settings.COHERE_MODEL,
            query=query,
            documents=docs_text,
            top_n=min(top_k, len(documents))
        )
        
        reranked_docs = []
        for result in response.results:
            orig_doc = documents[result.index]
            # Attach rerank score to metadata
            orig_doc.metadata["rerank_score"] = float(result.relevance_score)
            reranked_docs.append(orig_doc)
        return reranked_docs

    elif provider == "local":
        print("Using local sentence-transformers Cross-Encoder for Rerank...")
        from sentence_transformers import CrossEncoder
        
        # Load a standard high-quality, lightweight cross-encoder
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        
        pairs = [[query, doc.page_content] for doc in documents]
        scores = model.predict(pairs)
        
        # Combine documents with their scores
        doc_scores = list(zip(documents, scores))
        # Sort descending by score
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        reranked_docs = []
        for doc, score in doc_scores[:top_k]:
            doc.metadata["rerank_score"] = float(score)
            reranked_docs.append(doc)
        return reranked_docs

    else:
        # No reranking: return the original candidates up to RERANK_TOP_K
        return documents[:top_k]


def retrieve_ensemble(query: str) -> List[Document]:
    """
    Executes a hybrid ensemble retrieval combining BM25 keyword search and Vector DB semantic search,
    followed by a reranking step if configured.
    """
    vectorstore = get_vectorstore()
    bm25 = get_bm25_retriever()
    
    # 1. Fetch from Vector Database (Dense Retrieval)
    # Get top 10 candidates from vector DB
    dense_docs = vectorstore.similarity_search(query, k=10)
    
    # 2. Fetch from BM25 (Sparse Retrieval)
    sparse_docs = []
    if bm25 is not None:
        try:
            if hasattr(bm25, "invoke"):
                sparse_docs = bm25.invoke(query)
            else:
                sparse_docs = bm25.get_relevant_documents(query)
        except Exception as e:
            print(f"Error fetching from BM25 retriever: {str(e)}")
            
    # 3. Hybrid Reciprocal Rank Fusion (RRF) / Union deduplication
    # To keep it robust, deterministic, and metadata-preserving, we union the documents
    # and deduplicate based on chunk content. Reranking will perform the final sorting.
    seen_contents = set()
    combined_docs = []
    
    for doc in dense_docs + sparse_docs:
        # Clean/normalize chunk text slightly for exact match deduplication
        norm_content = doc.page_content.strip()
        if norm_content not in seen_contents:
            seen_contents.add(norm_content)
            combined_docs.append(doc)
            
    # 4. Rerank phase
    reranked_docs = rerank_documents(query, combined_docs)
    return reranked_docs


def generate_sourced_answer(query: str) -> Tuple[str, List[Document]]:
    """
    Retrieves highly relevant documents using the ensemble + rerank pipeline,
    constructs a strict zero-hallucination prompt, and generates an answer from the LLM.
    """
    # 1. Retrieve documents
    retrieved_docs = retrieve_ensemble(query)
    
    # 2. Construct context string
    context_str = ""
    for idx, doc in enumerate(retrieved_docs):
        src = doc.metadata.get("source_file", "Unknown")
        pg = doc.metadata.get("page_number", "N/A")
        context_str += f"\n--- CONTEXT CHUNK {idx + 1} | SOURCE: {src} | PAGE: {pg} ---\n{doc.page_content}\n"

    # 3. Build Prompt Template
    # We enforce STRICT boundaries to prevent hallucinations
    system_prompt = (
        "You are an elite, highly precise legal analyst and document search assistant.\n"
        "Your task is to answer the user's question using ONLY the provided context blocks. "
        "Strictly adhere to the following rules:\n"
        "1. Direct citation: Base your answer exclusively on the provided context chunks. Do not use external knowledge.\n"
        "2. Zero-Hallucination: If the context does not contain the answer, or if you cannot logically deduce it "
        "directly from the chunks, state exactly: 'I am sorry, but I cannot find the answer to your question in the provided documentation.'\n"
        "3. Objectivity: Do not speculate, extrapolate, or expand on policies beyond what is written.\n"
        "4. Tone: Keep your response professional, precise, and objective.\n\n"
        "CONTEXTS:\n{contexts}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Question: {question}")
    ])
    
    # 4. Invoke LLM
    llm = get_llm()
    chain = prompt | llm
    
    print(f"Generating answer using {settings.LLM_PROVIDER} LLM...")
    response = chain.invoke({
        "contexts": context_str if context_str else "NO CONTEXT PROVIDED.",
        "question": query
    })
    
    return response.content, retrieved_docs
