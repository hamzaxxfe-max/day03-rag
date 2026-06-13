from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    gemini_api_key: str = "test-key"
    gemini_model: str = "gemini-2.5-flash"
    chroma_persist_dir: str = "./chroma_data"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 3

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
