"""
core/llm_factory.py
Configurable LLM backend — swap providers via .env
"""
import os
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()


def get_llm(temperature: float = 0.2) -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key.startswith("your_"):
            raise ValueError("GEMINI_API_KEY is missing or invalid. Update .env with a valid Gemini API key.")
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
            google_api_key=api_key,
            temperature=temperature,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key.startswith("your_"):
            raise ValueError("OPENAI_API_KEY is missing or invalid. Update .env with a valid OpenAI API key.")
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            openai_api_key=api_key,
            temperature=temperature,
        )
    elif provider == "groq":
        from langchain_groq import ChatGroq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key.startswith("your_"):
            raise ValueError("GROQ_API_KEY is missing or invalid. Update .env with a valid Groq API key.")
        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama3-70b-8192"),
            groq_api_key=api_key,
            temperature=temperature,
        )
    elif provider == "ollama":
        from langchain_community.chat_models import ChatOllama
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        if not base_url:
            raise ValueError("OLLAMA_BASE_URL is missing. Update .env with a valid Ollama base URL.")
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3"),
            base_url=base_url,
            temperature=temperature,
        )
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: '{provider}'")
