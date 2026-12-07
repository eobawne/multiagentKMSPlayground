from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from configs.settings import settings
from core.evaluator import EvalMode, EvaluationResult

MemoryMode = Literal["curated", "raw"]
TaskCategory = Literal["multi_hop", "hallucination_trap", "high_detail", "simple_factual"]


class DocumentChunk(BaseModel):
    """Фрагмент документа из локальной базы знаний с метаданными и оценкой BM25."""

    chunk_id: str = Field(..., description="Уникальный идентификатор чанка")
    source_file: str = Field(..., description="Имя исходного Markdown-файла")
    section_title: str = Field(..., description="Заголовок секции документа")
    content: str = Field(..., description="Текстовое содержимое чанка")
    score: float = Field(default=0.0, description="Релевантность по метрике BM25")


class CriticVerdict(BaseModel):
    """Структурированный вердикт агента-Критика."""

    approved: bool = Field(
        ..., description="Флаг утверждения ответа (True — готов, False — на доработку)"
    )
    score: int = Field(
        ..., ge=1, le=10, description="Оценка качества и фактической точности от 1 до 10"
    )
    issues: List[str] = Field(
        default_factory=list,
        description="Список обнаруженных фактических ошибок, галлюцинаций или пропусков",
    )
    suggestions: List[str] = Field(
        default_factory=list,
        description="Конкретные инструкции Редактору по исправлению текста",
    )


class AgentState(BaseModel):
    """Общая детерминированная память мультиагентного пайплайна (Shared State)."""

    task: str = Field(..., description="Исходная задача или вопрос пользователя")
    memory_mode: MemoryMode = Field(
        default="curated",
        description="Режим памяти: curated (сжатие Куратором) или raw (сырые чанки BM25)",
    )
    search_queries: List[str] = Field(
        default_factory=list, description="Сгенерированные Исследователем поисковые запросы"
    )
    raw_evidence: List[DocumentChunk] = Field(
        default_factory=list, description="Сырые чанки, извлеченные из базы знаний BM25"
    )
    curated_knowledge: str = Field(
        default="", description="Сжатый нумерованный список проверенных фактов от Куратора или сырые чанки"
    )
    draft: str = Field(default="", description="Текущий черновик ответа от Редактора")
    draft_history: List[str] = Field(
        default_factory=list, description="История промежуточных черновиков Редактора по итерациям"
    )
    critic_feedback: List[CriticVerdict] = Field(
        default_factory=list, description="История вердиктов и замечаний Критика по итерациям"
    )
    iteration: int = Field(default=1, ge=0, description="Текущий номер итерации цикла")
    max_iterations: int = Field(
        default=2, ge=0, le=5, description="Максимально допустимое число итераций правок (0 — только оценка)"
    )
    final_answer: str = Field(default="", description="Итоговый утвержденный ответ")


class PipelineMetrics(BaseModel):
    """Метрики производительности и телеметрии выполнения пайплайна."""

    mode: Literal["multi_agent", "single_agent"] = Field(
        ..., description="Режим выполнения: мультиагентный граф или одиночный агент"
    )
    backend_used: str = Field(default="local", description="Фактически использованный бэкенд")
    fallback_triggered: bool = Field(
        default=False, description="Сработал ли автоматический переход на резервный Google API"
    )
    step_durations_s: Dict[str, float] = Field(
        default_factory=dict, description="Длительность каждого шага пайплайна в секундах"
    )
    wall_clock_time_s: float = Field(
        default=0.0, description="Суммарное время выполнения пайплайна (сек)"
    )
    llm_calls_count: int = Field(
        default=0, description="Общее количество вызовов LLM за цикл"
    )
    total_prompt_tokens: int = Field(default=0, description="Суммарное число входных токенов")
    total_completion_tokens: int = Field(
        default=0, description="Суммарное число сгенерированных токенов"
    )
    total_tokens: int = Field(default=0, description="Общее число токенов (In + Out)")
    revision_count: int = Field(
        default=0, description="Количество возвратов черновика Критиком на доработку"
    )
    final_score: Optional[int] = Field(
        default=None, description="Финальная оценка ответа Критиком (совместимость с UI Этапа 2)"
    )
    critic_score: Optional[int] = Field(
        default=None, ge=1, le=10, description="Итоговая оценка Критика (1..10)"
    )
    critic_issues: List[str] = Field(
        default_factory=list, description="Список замечаний Критика к финальному ответу"
    )


class BenchmarkTaskSpec(BaseModel):
    """Описание одной тестовой задачи из data/benchmark_tasks.json."""

    id: str = Field(..., min_length=1)
    category: TaskCategory
    title: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    ground_truth_facts: List[str] = Field(default_factory=list)
    expected_unanswerable: bool = False


class BenchmarkProfileConfig(BaseModel):
    """Конфигурация одного профиля эксперимента в матрице бенчмарка."""

    name: str = Field(..., min_length=1, description="Читаемое имя профиля")
    mode: Literal["single", "multi"] = Field(
        ..., description="Тип конвейера: single (Baseline) или multi (Multi-Agent)"
    )
    max_iterations: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Максимум итераций правок (0 = без цикла, только финальная оценка Критика)",
    )
    memory_mode: MemoryMode = Field(
        default="curated",
        description="Режим памяти агентов: curated или raw",
    )
    backend: Literal["local", "google"] = Field(default="local")
    model: str = Field(default="local-model")
    use_fallback: bool = Field(default=False)
    api_key: Optional[str] = Field(default=None)
    fallback_model: Optional[str] = Field(default=None)
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    max_tokens: int = Field(default=2048, ge=128, le=8192)


class BenchmarkRunRequest(BaseModel):
    """Запрос на запуск серии экспериментов бенчмарка."""

    task_ids: List[str] = Field(
        default_factory=list,
        description="Список ID задач из benchmark_tasks.json (пустой список — все задачи)",
    )
    profiles: List[BenchmarkProfileConfig] = Field(
        ..., min_length=1, description="Список профилей для сравнительного прогона"
    )
    eval_mode: EvalMode = Field(default="hybrid")
    judge_backend: Literal["local", "google"] = Field(default="local")
    judge_model: str = Field(default="local-model")
    judge_api_key: Optional[str] = Field(default=None)
    api_key: Optional[str] = Field(
        default=None, description="Общий Google API-ключ для профилей и судьи, если не задан индивидуально"
    )
    delay_sec: float = Field(
        default=settings.default_delay_sec,
        ge=0.0,
        le=120.0,
        description="Пауза между последовательными запусками (сек)",
    )
    max_retries: int = Field(
        default=settings.default_max_retries,
        ge=0,
        le=10,
        description="Максимум повторов при HTTP 429 / транзиентных ошибках",
    )
    backoff_sec: float = Field(
        default=settings.default_backoff_sec,
        gt=0.0,
        le=60.0,
        description="Базовая задержка экспоненциального backoff (сек)",
    )
    save_full_traces: bool = Field(
        default=True,
        description="Сохранять ли полные ответы, промежуточные черновики и историю замечаний Критика",
    )


class BenchmarkTaskResult(BaseModel):
    """Полный результат прогона одной пары (задача × профиль) в бенчмарке."""

    task_id: str
    task_category: TaskCategory
    task_title: str
    profile_name: str
    mode: Literal["single", "multi"]
    max_iterations: int
    memory_mode: MemoryMode
    backend: str
    model: str
    status: Literal["completed", "error", "cancelled"] = "completed"
    error: Optional[str] = None
    metrics: Optional[PipelineMetrics] = None
    evaluation: Optional[EvaluationResult] = None

    # Поля полной трассировки (заполняются при save_full_traces=True)
    final_answer: Optional[str] = None
    draft_history: List[str] = Field(default_factory=list)
    critic_feedback_history: List[CriticVerdict] = Field(default_factory=list)
    curated_knowledge: Optional[str] = None
    search_queries: List[str] = Field(default_factory=list)
    retrieved_sources: List[str] = Field(default_factory=list)