import os
import re
from datetime import datetime
from typing import List, Tuple
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings


def clean_text(text: str) -> str:
    """
    Cleans raw document text by removing excessive whitespace, formatting artifacts,
    boilerplate characters, and normalized newlines to ensure clean tokenization.
    """
    if not text:
        return ""

    # Replace multiple spaces with a single space
    text = re.sub(r"[ \t]+", " ", text)
    
    # Standardize newline characters
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    
    # Replace three or more consecutive newlines with exactly two newlines (retaining paragraph structure)
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # Remove control characters and non-printable characters, preserving common punctuation
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]", "", text)
    
    # Strip leading/trailing whitespaces
    return text.strip()


def load_single_document(file_path: str) -> List[Document]:
    """
    Loads a single document from disk based on its file extension.
    Supports PDF, DOCX, and Markdown files.
    """
    filename = os.path.basename(file_path)
    ext = os.path.splitext(filename)[1].lower()
    
    documents = []
    
    try:
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
            documents = loader.load()
        elif ext == ".docx":
            loader = Docx2txtLoader(file_path)
            documents = loader.load()
        elif ext in [".md", ".markdown", ".txt"]:
            loader = TextLoader(file_path, encoding="utf-8")
            documents = loader.load()
        else:
            print(f"Skipping unsupported file format: {filename}")
            return []
    except Exception as e:
        print(f"Error loading document {filename}: {str(e)}")
        return []
    
    cleaned_documents = []
    for doc in documents:
        cleaned_content = clean_text(doc.page_content)
        if not cleaned_content:
            continue
            
        # Get source metadata or default to filename
        source_name = doc.metadata.get("source", file_path)
        # Standardize source path to just the filename to avoid leaking directory structures
        source_file = os.path.basename(source_name)
        
        # PyPDFLoader returns page as 0-indexed, we convert to 1-indexed for standard human display
        # Other loaders don't have page_number, so we default to 1
        raw_page = doc.metadata.get("page")
        page_number = int(raw_page) + 1 if raw_page is not None else 1
        
        metadata = {
            "source_file": source_file,
            "page_number": page_number,
            "date": datetime.utcnow().strftime("%Y-%m-%d")
        }
        
        cleaned_documents.append(
            Document(page_content=cleaned_content, metadata=metadata)
        )
        
    return cleaned_documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Splits documents into smaller, semantically coherent chunks.
    
    Why RecursiveCharacterTextSplitter:
    1. It splits on characters like double newlines, single newlines, spaces, and empty strings.
       This preserves the structural layout (paragraphs, sentences) as much as possible.
    2. Size (750 tokens ~ 3000 chars) is large enough to preserve legal provisions and context.
    3. Overlap (150 tokens ~ 600 chars) ensures text segments crossing boundaries are not cut in half
       and context is maintained.
    """
    # Converting token approximation to character counts: 1 token is roughly 4 characters in English
    char_chunk_size = settings.CHUNK_SIZE * 4
    char_chunk_overlap = settings.CHUNK_OVERLAP * 4

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=char_chunk_size,
        chunk_overlap=char_chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    return splitter.split_documents(documents)


def ingest_documents_directory(directory_path: str) -> Tuple[List[str], List[Document]]:
    """
    Scans a directory for PDF, DOCX, and MD files, processes them,
    and returns processed file names and a list of split Document chunks.
    """
    if not os.path.exists(directory_path):
        os.makedirs(directory_path, exist_ok=True)
        return [], []
        
    all_chunks = []
    processed_files = []
    
    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if os.path.isdir(file_path):
            continue
            
        docs = load_single_document(file_path)
        if docs:
            chunks = split_documents(docs)
            all_chunks.extend(chunks)
            processed_files.append(filename)
            
    return processed_files, all_chunks
