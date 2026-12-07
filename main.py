import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Dict, List, Literal, Optional, Set

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from configs.settings import BASE_DIR, settings
from core.agents.base import AgentRunConfig
from core.benchmark_runner import BenchmarkRunner
from core.evaluator import ResponseEvaluator
from core.knowledge_base import BM25KnowledgeBase
from core.llm_client import UnifiedLLMClient
from core.model_scanner import ModelScanner, ScanSummary
from core.orchestrator import MultiAgentOrchestrator, SingleAgentBaseline
from core.server_manager import LlamaServerManager
from core.state import BenchmarkRunRequest, BenchmarkTaskSpec, MemoryMode


class StatusEndpointFilter(logging.Filter):
    """Подавляет шум периодического поллинга /api/server/status в логах Uvicorn."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "/api/server/status" not in record.getMessage()


class BenchmarkSessionManager:
    """
    Управляет жизненным циклом фонового BenchmarkRunner, предотвращает параллельные запуски
    и буферизует SSE-события для надежного подключения клиентов к GET /api/benchmark/stream.
    """

    def __init__(
        self,
        knowledge_base: BM25KnowledgeBase,
        llm_client: UnifiedLLMClient,
        evaluator: ResponseEvaluator,
    ) -> None:
        self._kb = knowledge_base
        self._llm_client = llm_client
        self._evaluator = evaluator
        self._lock = asyncio.Lock()

        self._active_runner: Optional[BenchmarkRunner] = None
        self._active_task: Optional[asyncio.Task[None]] = None
        self._last_run_id: Optional[str] = None
        self._events_history: List[str] = []
        self._subscribers: Set[asyncio.Queue[Optional[str]]] = set()
        self._finished: bool = True

    def is_running(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    async def start(self, request: BenchmarkRunRequest) -> Dict[str, object]:
        async with self._lock:
            if self.is_running():
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Бенчмарк '{self._last_run_id}' уже выполняется. "
                        "Дождитесь завершения или нажмите «Остановить»."
                    ),
                )

            runner = BenchmarkRunner(
                request=request,
                knowledge_base=self._kb,
                llm_client=self._llm_client,
                evaluator=self._evaluator,
            )

            # Предварительная валидация наличия задач до старта фонового воркера
            try:
                tasks = runner.load_tasks()
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            self._active_runner = runner
            self._last_run_id = runner.run_id
            self._events_history = []
            self._finished = False
            self._active_task = asyncio.create_task(self._consume_runner(runner))

            return {
                "run_id": runner.run_id,
                "status": "running",
                "tasks_count": len(tasks),
                "profiles_count": len(request.profiles),
                "total_runs": len(tasks) * len(request.profiles),
            }

    async def _consume_runner(self, runner: BenchmarkRunner) -> None:
        try:
            async for sse_packet in runner.run_stream():
                self._events_history.append(sse_packet)
                for q in list(self._subscribers):
                    await q.put(sse_packet)
        finally:
            self._finished = True
            for q in list(self._subscribers):
                await q.put(None)

    async def stop(self) -> Dict[str, object]:
        async with self._lock:
            if not self.is_running() or self._active_runner is None:
                return {
                    "run_id": self._last_run_id,
                    "status": "idle",
                    "message": "Активный бенчмарк отсутствует.",
                }
            self._active_runner.request_stop()
            return {
                "run_id": self._active_runner.run_id,
                "status": "stopping",
                "message": (
                    "Запрошена мягкая остановка (Graceful Cancellation). "
                    "Бенчмарк завершит текущую задачу и сохранит собранные результаты."
                ),
            }

    async def subscribe_stream(
        self, expected_run_id: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        if self._last_run_id is None:
            idle_payload = {
                "type": "benchmark_idle",
                "message": "Запуски бенчмарка еще не выполнялись.",
            }
            yield f"data: {json.dumps(idle_payload, ensure_ascii=False)}\n\n"
            return

        if expected_run_id and expected_run_id != self._last_run_id:
            mismatch_payload = {
                "type": "benchmark_log",
                "level": "warning",
                "message": (
                    f"Запрошен run_id='{expected_run_id}', но активен '{self._last_run_id}'. "
                    "Подключено к актуальному запуску."
                ),
            }
            yield f"data: {json.dumps(mismatch_payload, ensure_ascii=False)}\n\n"

        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        self._subscribers.add(queue)
        try:
            # Отдаем накопленную историю событий текущего запуска, чтобы не потерять старт
            history_snapshot = list(self._events_history)
            for packet in history_snapshot:
                yield packet

            if self._finished:
                return

            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            self._subscribers.discard(queue)


scanner = ModelScanner(settings.models_dir)
server_manager = LlamaServerManager()
llm_client = UnifiedLLMClient()
knowledge_base = BM25KnowledgeBase(settings.knowledge_dir)
response_evaluator = ResponseEvaluator(llm_client)
multi_orchestrator = MultiAgentOrchestrator(llm_client, knowledge_base)
single_baseline = SingleAgentBaseline(llm_client, knowledge_base)
benchmark_manager = BenchmarkSessionManager(
    knowledge_base=knowledge_base,
    llm_client=llm_client,
    evaluator=response_evaluator,
)


class ServerStartRequest(BaseModel):
    model_path: str = Field(..., description="Относительный или полный путь к базовой модели .gguf")
    draft_path: Optional[str] = Field(default=None, description="Путь к MTP/Draft модели .gguf")
    mmproj_path: Optional[str] = Field(default=None, description="Путь к проектору mmproj")
    ctx_size: int = Field(default=settings.default_ctx_size, ge=512, le=131072)


class InferenceTestRequest(BaseModel):
    backend: Literal["local", "google"] = Field(default="local")
    prompt: str = Field(..., min_length=1)
    model: str = Field(default="local-model")
    use_fallback: bool = Field(default=False)
    api_key: Optional[str] = Field(default=None)
    fallback_model: Optional[str] = Field(default="gemma-4-31b-it")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=16, le=8192)


class PipelineRunRequest(BaseModel):
    """Запрос на выполнение задачи в режиме Multi-Agent или Single-Agent Baseline."""

    task: str = Field(..., min_length=2, description="Вопрос или задача для базы знаний")
    mode: Literal["multi_agent", "single_agent"] = Field(default="multi_agent")
    max_iterations: int = Field(default=2, ge=0, le=5)
    memory_mode: MemoryMode = Field(default="curated")
    backend: Literal["local", "google"] = Field(default="local")
    model: str = Field(default="local-model")
    use_fallback: bool = Field(default=False)
    api_key: Optional[str] = Field(default=None)
    fallback_model: Optional[str] = Field(default="gemma-4-31b-it")
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    max_tokens: int = Field(default=2048, ge=128, le=8192)


@asynccontextmanager
async def lifespan(_: FastAPI):
    scanner.ensure_directory()
    scanner.rescan()
    knowledge_base.reload()
    settings.results_path.mkdir(parents=True, exist_ok=True)
    yield
    await benchmark_manager.stop()
    await server_manager.stop_server()


app = FastAPI(
    title="Multi-Agent Knowledge System & Benchmark Platform",
    version="3.0.0",
    description="Оркестратор мультиагентного RAG (ускоритель NVIDIA / Google AI Studio) и система бенчмаркинга",
    lifespan=lifespan,
)

static_dir = BASE_DIR / "web" / "static"
templates_dir = BASE_DIR / "web" / "templates"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(_: Request) -> HTMLResponse:
    index_file: Path = templates_dir / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=500, detail="Шаблон web/templates/index.html не найден.")
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/api/models", response_model=ScanSummary)
async def get_models() -> ScanSummary:
    return scanner.get_cached_or_scan()


@app.post("/api/models/refresh", response_model=ScanSummary)
async def refresh_models() -> ScanSummary:
    return scanner.rescan()


@app.get("/api/server/status")
async def get_server_status() -> dict:
    return server_manager.get_status()


@app.post("/api/server/start")
async def start_llama_server(payload: ServerStartRequest) -> dict:
    try:
        base_model_path = scanner.resolve_safe_path(payload.model_path)
        draft_model_path = (
            scanner.resolve_safe_path(payload.draft_path) if payload.draft_path else None
        )
        mmproj_model_path = (
            scanner.resolve_safe_path(payload.mmproj_path) if payload.mmproj_path else None
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    started = await server_manager.start_server(
        model_path=base_model_path,
        draft_path=draft_model_path,
        mmproj_path=mmproj_model_path,
        ctx_size=payload.ctx_size,
    )
    status = server_manager.get_status()
    if not started:
        raise HTTPException(
            status_code=500,
            detail=status.get("last_error") or "Не удалось запустить llama-server.exe",
        )
    return status


@app.post("/api/server/stop")
async def stop_llama_server() -> dict:
    stopped = await server_manager.stop_server()
    status = server_manager.get_status()
    if not stopped:
        raise HTTPException(
            status_code=500,
            detail=status.get("last_error") or "Не удалось остановить процесс",
        )
    return status


@app.get("/api/knowledge/status")
async def get_knowledge_status() -> dict:
    """Возвращает статистику индекса локальной базы знаний BM25."""
    return knowledge_base.get_stats()


@app.post("/api/knowledge/reload")
async def reload_knowledge_base() -> dict:
    """Горячая перезагрузка Markdown-файлов из data/knowledge/."""
    knowledge_base.reload()
    return knowledge_base.get_stats()


@app.post("/api/pipeline/run")
async def run_knowledge_pipeline(payload: PipelineRunRequest) -> StreamingResponse:
    """Запускает мультиагентный пайплайн или Single-Agent Baseline с передачей событий по SSE."""
    run_cfg = AgentRunConfig(
        backend=payload.backend,
        model=payload.model,
        use_fallback=payload.use_fallback,
        api_key=payload.api_key,
        fallback_model=payload.fallback_model or settings.default_google_model,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )

    if payload.mode == "multi_agent":
        generator = multi_orchestrator.run_stream(
            task=payload.task,
            config=run_cfg,
            max_iterations=payload.max_iterations,
            memory_mode=payload.memory_mode,
        )
    else:
        generator = single_baseline.run_stream(
            task=payload.task,
            config=run_cfg,
            memory_mode=payload.memory_mode,
        )

    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/inference/test")
async def run_inference_smoke_test(payload: InferenceTestRequest) -> StreamingResponse:
    sse_generator = llm_client.stream_inference(
        prompt=payload.prompt,
        backend=payload.backend,
        model=payload.model,
        use_fallback=payload.use_fallback,
        api_key=payload.api_key,
        fallback_model=payload.fallback_model or settings.default_google_model,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    return StreamingResponse(
        sse_generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Эндпоинты подсистемы бенчмаркинга (Этап 3)
# ---------------------------------------------------------------------------


@app.get("/api/benchmark/tasks", response_model=List[BenchmarkTaskSpec])
async def get_benchmark_tasks() -> List[BenchmarkTaskSpec]:
    """Читает актуальный список задач напрямую из data/benchmark_tasks.json без кэширования."""
    tasks_path = settings.benchmark_tasks_file
    if not tasks_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Файл задач бенчмарка не найден: '{tasks_path}'",
        )
    try:
        raw_content = tasks_path.read_text(encoding="utf-8")
        raw_items = json.loads(raw_content)
        if not isinstance(raw_items, list):
            raise ValueError("Корневым элементом benchmark_tasks.json должен быть массив.")
        return [BenchmarkTaskSpec.model_validate(item) for item in raw_items]
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка чтения или валидации data/benchmark_tasks.json: {exc}",
        ) from exc


@app.post("/api/benchmark/start")
async def start_benchmark(payload: BenchmarkRunRequest) -> Dict[str, object]:
    """Валидирует BenchmarkRunRequest и запускает BenchmarkRunner в фоновой задаче."""
    return await benchmark_manager.start(payload)


@app.post("/api/benchmark/stop")
async def stop_benchmark() -> Dict[str, object]:
    """Инициирует мягкую остановку активного BenchmarkRunner после завершения текущей задачи."""
    return await benchmark_manager.stop()


@app.get("/api/benchmark/stream")
async def stream_benchmark_events(
    run_id: Optional[str] = Query(default=None),
) -> StreamingResponse:
    """SSE-поток прогресса, 429-уведомлений, промежуточных результатов и итоговой сводки."""
    return StreamingResponse(
        benchmark_manager.subscribe_stream(expected_run_id=run_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    logging.getLogger("uvicorn.access").addFilter(StatusEndpointFilter())
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
        log_level="info",
    )