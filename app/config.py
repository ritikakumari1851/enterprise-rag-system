import os
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App Settings
    APP_ENV: str = Field(default="development")
    LOG_LEVEL: str = Field(default="INFO")

    # Document & Db Folders
    DOCUMENTS_DIR: str = Field(default="./documents")
    CHROMA_PERSIST_DIR: str = Field(default="./chroma_db")

    # Chunking Configuration
    CHUNK_SIZE: int = Field(default=750)
    CHUNK_OVERLAP: int = Field(default=150)

    # Providers
    LLM_PROVIDER: Literal["openai", "groq", "ollama"] = Field(default="openai")
    EMBEDDING_PROVIDER: Literal["openai", "huggingface"] = Field(default="huggingface")
    RERANK_PROVIDER: Literal["cohere", "local", "none"] = Field(default="none")
    
    # LLM Settings
    TEMPERATURE: float = Field(default=0.0)
    
    # API Keys
    OPENAI_API_KEY: str = Field(default="")
    GROQ_API_KEY: str = Field(default="")
    COHERE_API_KEY: str = Field(default="")

    # Groq Settings
    GROQ_MODEL: str = Field(default="llama-3.3-70b-versatile")

    # Local Ollama Settings

    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434")
    OLLAMA_MODEL: str = Field(default="llama3")

    # Reranking Parameters
    COHERE_MODEL: str = Field(default="rerank-english-v3.0")
    RERANK_TOP_K: int = Field(default=5)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


# Instantiate settings
settings = Settings()

# Create required directories if they don't exist
os.makedirs(settings.DOCUMENTS_DIR, exist_ok=True)
os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
