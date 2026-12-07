from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class AppSettings(BaseSettings):
    """Централизованная конфигурация сервиса оркестрации инференса, базы знаний и бенчмарка."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Параметры веб-сервера FastAPI
    app_host: str = Field(default="127.0.0.1", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")

    # Пути к ресурсам
    models_dir: Path = Field(default=BASE_DIR / "models", alias="MODELS_DIR")
    knowledge_dir: Path = Field(
        default=BASE_DIR / "data" / "knowledge", alias="KNOWLEDGE_DIR"
    )
    benchmark_tasks_file: Path = Field(
        default=BASE_DIR / "data" / "benchmark_tasks.json",
        alias="BENCHMARK_TASKS_FILE",
    )
    results_dir: str = Field(default="results", alias="RESULTS_DIR")
    llama_server_bin: str = Field(
        default="llama-server.exe",
        alias="LLAMA_SERVER_BIN",
        description="Путь к бинарному файлу llama-server.exe или имя в PATH",
    )

    # Оптимизированные параметры локального сервера llama.cpp (ускоритель NVIDIA 12 ГБ VRAM)
    llama_host: str = Field(default="127.0.0.1", alias="LLAMA_HOST")
    llama_port: int = Field(default=8080, alias="LLAMA_PORT")
    default_ctx_size: int = Field(default=16384, alias="DEFAULT_CTX_SIZE")
    gpu_layers: int = Field(default=999, alias="GPU_LAYERS")
    batch_size: int = Field(default=512, alias="BATCH_SIZE")
    ubatch_size: int = Field(default=128, alias="UBATCH_SIZE")
    parallel_slots: int = Field(default=1, alias="PARALLEL_SLOTS")
    cache_ram: int = Field(default=0, alias="CACHE_RAM")
    health_check_timeout_s: float = Field(default=90.0, alias="HEALTH_CHECK_TIMEOUT_S")

    # Параметры облачного бэкенда Google AI Studio (OpenAI-compatible endpoint)
    google_openai_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
        alias="GOOGLE_OPENAI_BASE_URL",
    )
    google_api_key: Optional[str] = Field(default=None, alias="GOOGLE_API_KEY")
    google_models: List[str] = Field(
        default=["gemini-3.5-flash-lite", "gemma-4-31b-it"],
        alias="GOOGLE_MODELS",
        description="Поддерживаемые модели Google AI Studio",
    )
    default_google_model: str = Field(
        default="gemma-4-31b-it", alias="DEFAULT_GOOGLE_MODEL"
    )

    # Параметры rate-limit и бенчмарка по умолчанию
    default_delay_sec: float = Field(default=1.0, ge=0.0, alias="DEFAULT_DELAY_SEC")
    default_max_retries: int = Field(default=3, ge=0, alias="DEFAULT_MAX_RETRIES")
    default_backoff_sec: float = Field(default=2.0, gt=0.0, alias="DEFAULT_BACKOFF_SEC")

    @property
    def llama_base_url(self) -> str:
        return f"http://{self.llama_host}:{self.llama_port}"

    @property
    def llama_openai_url(self) -> str:
        return f"http://{self.llama_host}:{self.llama_port}/v1"

    @property
    def results_path(self) -> Path:
        candidate = Path(self.results_dir)
        if candidate.is_absolute():
            return candidate
        return (BASE_DIR / candidate).resolve()


settings = AppSettings()