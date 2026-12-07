import asyncio
import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional, Tuple

from configs.settings import settings
from core.agents.base import AgentRunConfig
from core.evaluator import ResponseEvaluator
from core.knowledge_base import BM25KnowledgeBase
from core.llm_client import UnifiedLLMClient
from core.orchestrator import MultiAgentOrchestrator, SingleAgentBaseline
from core.state import (
    AgentState,
    BenchmarkProfileConfig,
    BenchmarkRunRequest,
    BenchmarkTaskResult,
    BenchmarkTaskSpec,
    PipelineMetrics,
)


def _format_sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _safe_avg(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 3)


class BenchmarkRunner:
    """
    Воспроизводимый асинхронный исполнитель матрицы экспериментов (задачи × профили).
    Поддерживает паузы между запросами, экспоненциальный backoff на HTTP 429,
    Graceful Cancellation через asyncio.Event с гарантированным сохранением частичных результатов
    и трансляцию прогресса через SSE.
    """

    def __init__(
        self,
        request: BenchmarkRunRequest,
        knowledge_base: BM25KnowledgeBase,
        llm_client: UnifiedLLMClient,
        evaluator: ResponseEvaluator,
        tasks_path: Optional[Path] = None,
        results_dir: Optional[Path] = None,
    ) -> None:
        self.request = request
        self.kb = knowledge_base
        self.llm_client = llm_client
        self.evaluator = evaluator
        self.tasks_path = (tasks_path or settings.benchmark_tasks_file).resolve()
        self.results_dir = (results_dir or settings.results_path).resolve()

        self.multi_orchestrator = MultiAgentOrchestrator(llm_client, knowledge_base)
        self.single_baseline = SingleAgentBaseline(llm_client, knowledge_base)

        self._stop_event = asyncio.Event()
        self.run_id = self._generate_run_id()
        self.results: List[BenchmarkTaskResult] = []
        self.status: Literal["pending", "running", "completed", "cancelled", "error"] = "pending"
        self.saved_json_path: Optional[str] = None
        self.saved_csv_path: Optional[str] = None

    @staticmethod
    def _generate_run_id() -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_uuid = uuid.uuid4().hex[:6]
        return f"bench_{ts}_{short_uuid}"

    def request_stop(self) -> None:
        """Инициирует мягкую остановку: текущая задача завершится, оставшиеся будут пропущены, результаты сохранятся."""
        self._stop_event.set()

    def is_stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def load_tasks(self) -> List[BenchmarkTaskSpec]:
        """Загружает и валидирует список тестовых задач из data/benchmark_tasks.json."""
        if not self.tasks_path.is_file():
            raise FileNotFoundError(
                f"Файл тестовых задач бенчмарка не найден: '{self.tasks_path}'"
            )

        raw_data = json.loads(self.tasks_path.read_text(encoding="utf-8"))
        all_tasks = [BenchmarkTaskSpec.model_validate(item) for item in raw_data]

        if not self.request.task_ids:
            return all_tasks

        by_id = {task.id: task for task in all_tasks}
        selected: List[BenchmarkTaskSpec] = []
        missing_ids: List[str] = []
        for tid in self.request.task_ids:
            if tid in by_id:
                selected.append(by_id[tid])
            else:
                missing_ids.append(tid)

        if missing_ids:
            raise ValueError(
                f"Не найдены задачи с ID: {', '.join(missing_ids)}"
            )
        if not selected:
            raise ValueError("Список выбранных задач для бенчмарка пуст.")
        return selected

    async def _cancellable_sleep(self, delay_sec: float) -> bool:
        """
        Выполняет паузу delay_sec с мгновенным прерыванием при вызове request_stop().
        Возвращает True, если пауза была прервана сигналом остановки.
        """
        if delay_sec <= 0.0:
            return self._stop_event.is_set()
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=delay_sec)
            return True
        except asyncio.TimeoutError:
            return False

    async def _execute_single_pair(
        self,
        task_spec: BenchmarkTaskSpec,
        profile: BenchmarkProfileConfig,
        event_queue: asyncio.Queue[Optional[str]],
    ) -> BenchmarkTaskResult:
        """Запускает одну пару (задача × профиль) и оценивает итоговый ответ."""
        effective_api_key = profile.api_key or self.request.api_key
        run_cfg = AgentRunConfig(
            backend=profile.backend,
            model=profile.model,
            use_fallback=profile.use_fallback,
            api_key=effective_api_key,
            fallback_model=profile.fallback_model or settings.default_google_model,
            temperature=profile.temperature,
            max_tokens=profile.max_tokens,
        )

        final_state: Optional[AgentState] = None
        final_metrics: Optional[PipelineMetrics] = None
        pipeline_error: Optional[str] = None

        with self.llm_client.retry_policy(
            max_retries=self.request.max_retries,
            base_backoff_sec=self.request.backoff_sec,
        ):
            if profile.mode == "multi":
                stream_gen = self.multi_orchestrator.run_stream(
                    task=task_spec.query,
                    config=run_cfg,
                    max_iterations=profile.max_iterations,
                    memory_mode=profile.memory_mode,
                )
            else:
                stream_gen = self.single_baseline.run_stream(
                    task=task_spec.query,
                    config=run_cfg,
                    memory_mode=profile.memory_mode,
                )

            async for raw_sse in stream_gen:
                line = raw_sse.strip()
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if not payload_str:
                    continue

                try:
                    packet = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue

                pkt_type = packet.get("type")
                if pkt_type == "system":
                    await event_queue.put(
                        _format_sse(
                            {
                                "type": "benchmark_log",
                                "level": "warning",
                                "task_id": task_spec.id,
                                "profile_name": profile.name,
                                "message": str(packet.get("content", "")),
                            }
                        )
                    )
                elif pkt_type == "error":
                    pipeline_error = str(packet.get("content", "Неизвестная ошибка пайплайна"))
                    await event_queue.put(
                        _format_sse(
                            {
                                "type": "benchmark_log",
                                "level": "error",
                                "task_id": task_spec.id,
                                "profile_name": profile.name,
                                "message": pipeline_error,
                            }
                        )
                    )
                elif pkt_type == "pipeline_result":
                    final_state = AgentState.model_validate(packet["state"])
                    final_metrics = PipelineMetrics.model_validate(packet["metrics"])

            if pipeline_error or final_state is None or final_metrics is None:
                return BenchmarkTaskResult(
                    task_id=task_spec.id,
                    task_category=task_spec.category,
                    task_title=task_spec.title,
                    profile_name=profile.name,
                    mode=profile.mode,
                    max_iterations=profile.max_iterations,
                    memory_mode=profile.memory_mode,
                    backend=profile.backend,
                    model=profile.model,
                    status="error",
                    error=pipeline_error or "Пайплайн завершился без итогового состояния.",
                    metrics=final_metrics,
                )

            # Этап автоматической и/или LLM-оценки ответа
            context_chunks = [
                f"[{c.source_file} | {c.section_title}]:\n{c.content}"
                for c in final_state.raw_evidence
            ]
            judge_api_key = self.request.judge_api_key or self.request.api_key

            evaluation = await self.evaluator.evaluate(
                query=task_spec.query,
                answer=final_state.final_answer,
                ground_truth_facts=task_spec.ground_truth_facts,
                expected_unanswerable=task_spec.expected_unanswerable,
                eval_mode=self.request.eval_mode,
                context_chunks=context_chunks,
                backend=self.request.judge_backend,
                model=self.request.judge_model,
                use_fallback=False,
                api_key=judge_api_key,
            )

        retrieved_sources = [
            f"{c.source_file} | {c.section_title} (score={c.score})"
            for c in final_state.raw_evidence
        ]

        result = BenchmarkTaskResult(
            task_id=task_spec.id,
            task_category=task_spec.category,
            task_title=task_spec.title,
            profile_name=profile.name,
            mode=profile.mode,
            max_iterations=profile.max_iterations,
            memory_mode=profile.memory_mode,
            backend=final_metrics.backend_used,
            model=profile.model,
            status="completed",
            metrics=final_metrics,
            evaluation=evaluation,
            final_answer=final_state.final_answer if self.request.save_full_traces else None,
            draft_history=(
                list(final_state.draft_history) if self.request.save_full_traces else []
            ),
            critic_feedback_history=(
                list(final_state.critic_feedback) if self.request.save_full_traces else []
            ),
            curated_knowledge=(
                final_state.curated_knowledge if self.request.save_full_traces else None
            ),
            search_queries=(
                list(final_state.search_queries) if self.request.save_full_traces else []
            ),
            retrieved_sources=retrieved_sources if self.request.save_full_traces else [],
        )
        return result

    def build_summary_table(self) -> List[Dict[str, Any]]:
        """Формирует агрегированную сводную таблицу метрик по каждому профилю."""
        summary_rows: List[Dict[str, Any]] = []

        for profile in self.request.profiles:
            p_results = [r for r in self.results if r.profile_name == profile.name]
            completed = [r for r in p_results if r.status == "completed"]

            latencies = [
                r.metrics.wall_clock_time_s
                for r in completed
                if r.metrics is not None
            ]
            total_tokens = [
                float(r.metrics.total_tokens)
                for r in completed
                if r.metrics is not None
            ]
            llm_calls = [
                float(r.metrics.llm_calls_count)
                for r in completed
                if r.metrics is not None
            ]
            revisions = [
                float(r.metrics.revision_count)
                for r in completed
                if r.metrics is not None
            ]
            critic_scores = [
                float(r.metrics.critic_score)
                for r in completed
                if r.metrics is not None and r.metrics.critic_score is not None
            ]
            fact_recalls = [
                r.evaluation.fact_recall
                for r in completed
                if r.evaluation is not None and r.evaluation.fact_recall is not None
            ]
            judge_scores = [
                r.evaluation.judge_score
                for r in completed
                if r.evaluation is not None and r.evaluation.judge_score is not None
            ]
            faithfulness_vals = [
                float(r.evaluation.faithfulness)
                for r in completed
                if r.evaluation is not None and r.evaluation.faithfulness is not None
            ]
            completeness_vals = [
                float(r.evaluation.completeness)
                for r in completed
                if r.evaluation is not None and r.evaluation.completeness is not None
            ]
            clarity_vals = [
                float(r.evaluation.clarity)
                for r in completed
                if r.evaluation is not None and r.evaluation.clarity is not None
            ]

            summary_rows.append(
                {
                    "profile_name": profile.name,
                    "mode": profile.mode,
                    "max_iterations": profile.max_iterations,
                    "memory_mode": profile.memory_mode,
                    "backend": profile.backend,
                    "model": profile.model,
                    "runs_total": len(p_results),
                    "runs_completed": len(completed),
                    "runs_failed": len([r for r in p_results if r.status == "error"]),
                    "avg_latency_s": _safe_avg(latencies),
                    "avg_tokens": _safe_avg(total_tokens),
                    "avg_llm_calls": _safe_avg(llm_calls),
                    "avg_revisions": _safe_avg(revisions),
                    "avg_critic_score": _safe_avg(critic_scores),
                    "avg_fact_recall": _safe_avg(fact_recalls),
                    "avg_judge_score": _safe_avg(judge_scores),
                    "avg_faithfulness": _safe_avg(faithfulness_vals),
                    "avg_completeness": _safe_avg(completeness_vals),
                    "avg_clarity": _safe_avg(clarity_vals),
                }
            )

        return summary_rows

    def save_results(
        self,
        final_status: Literal["completed", "cancelled", "error"],
        started_at_iso: str,
        total_planned_runs: int,
    ) -> Tuple[Path, Path]:
        """
        Сохраняет собранные результаты на диск в уникальные файлы:
        results/bench_YYYYMMDD_HHMMSS_<uuid6>.json и .csv.
        """
        self.results_dir.mkdir(parents=True, exist_ok=True)

        json_path = self.results_dir / f"{self.run_id}.json"
        csv_path = self.results_dir / f"{self.run_id}.csv"

        summary_table = self.build_summary_table()

        # Удаляем API-ключи из сохраняемой конфигурации запроса
        sanitized_request = self.request.model_dump()
        sanitized_request["api_key"] = None
        sanitized_request["judge_api_key"] = None
        for p in sanitized_request.get("profiles", []):
            p["api_key"] = None

        json_payload = {
            "run_id": self.run_id,
            "status": final_status,
            "started_at": started_at_iso,
            "finished_at": datetime.now(tz=timezone.utc).isoformat(),
            "planned_runs": total_planned_runs,
            "executed_runs": len(self.results),
            "save_full_traces": self.request.save_full_traces,
            "config": sanitized_request,
            "summary": summary_table,
            "results": [r.model_dump() for r in self.results],
        }

        json_path.write_text(
            json.dumps(json_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Запись сводной CSV-таблицы (UTF-8 with BOM для корректного открытия в Excel)
        csv_columns = [
            "run_id",
            "run_status",
            "task_id",
            "task_category",
            "task_title",
            "profile_name",
            "mode",
            "max_iterations",
            "memory_mode",
            "backend",
            "model",
            "status",
            "wall_clock_time_s",
            "llm_calls_count",
            "total_prompt_tokens",
            "total_completion_tokens",
            "total_tokens",
            "revision_count",
            "critic_score",
            "critic_issues_count",
            "fact_recall",
            "matched_facts_count",
            "missed_facts_count",
            "judge_score",
            "faithfulness",
            "completeness",
            "clarity",
            "error",
        ]

        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_columns)
            writer.writeheader()
            for r in self.results:
                m = r.metrics
                e = r.evaluation
                writer.writerow(
                    {
                        "run_id": self.run_id,
                        "run_status": final_status,
                        "task_id": r.task_id,
                        "task_category": r.task_category,
                        "task_title": r.task_title,
                        "profile_name": r.profile_name,
                        "mode": r.mode,
                        "max_iterations": r.max_iterations,
                        "memory_mode": r.memory_mode,
                        "backend": r.backend,
                        "model": r.model,
                        "status": r.status,
                        "wall_clock_time_s": m.wall_clock_time_s if m else "",
                        "llm_calls_count": m.llm_calls_count if m else "",
                        "total_prompt_tokens": m.total_prompt_tokens if m else "",
                        "total_completion_tokens": m.total_completion_tokens if m else "",
                        "total_tokens": m.total_tokens if m else "",
                        "revision_count": m.revision_count if m else "",
                        "critic_score": m.critic_score if m and m.critic_score is not None else "",
                        "critic_issues_count": len(m.critic_issues) if m else "",
                        "fact_recall": e.fact_recall if e and e.fact_recall is not None else "",
                        "matched_facts_count": len(e.matched_facts) if e else "",
                        "missed_facts_count": len(e.missed_facts) if e else "",
                        "judge_score": e.judge_score if e and e.judge_score is not None else "",
                        "faithfulness": e.faithfulness if e and e.faithfulness is not None else "",
                        "completeness": e.completeness if e and e.completeness is not None else "",
                        "clarity": e.clarity if e and e.clarity is not None else "",
                        "error": r.error or "",
                    }
                )

        self.saved_json_path = str(json_path)
        self.saved_csv_path = str(csv_path)
        return json_path, csv_path

    async def run_stream(self) -> AsyncGenerator[str, None]:
        """
        Запускает бенчмарк и транслирует SSE-события прогресса, 429-ожиданий,
        результатов по каждой задаче и итоговой сводной таблицы с путями к файлам.
        """
        event_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        async def _runner_worker() -> None:
            started_at_iso = datetime.now(tz=timezone.utc).isoformat()
            total_planned_runs = 0
            final_status: Literal["completed", "cancelled", "error"] = "completed"

            try:
                tasks = self.load_tasks()
                profiles = self.request.profiles
                total_planned_runs = len(tasks) * len(profiles)
                self.status = "running"

                await event_queue.put(
                    _format_sse(
                        {
                            "type": "benchmark_start",
                            "run_id": self.run_id,
                            "total_runs": total_planned_runs,
                            "tasks_count": len(tasks),
                            "profiles_count": len(profiles),
                            "eval_mode": self.request.eval_mode,
                        }
                    )
                )

                completed_runs = 0
                stop_triggered = False

                for task_spec in tasks:
                    if self._stop_event.is_set():
                        stop_triggered = True
                        break

                    for profile in profiles:
                        if self._stop_event.is_set():
                            stop_triggered = True
                            break

                        percent_before = round(
                            (completed_runs / max(1, total_planned_runs)) * 100.0, 1
                        )
                        await event_queue.put(
                            _format_sse(
                                {
                                    "type": "benchmark_progress",
                                    "run_id": self.run_id,
                                    "completed_runs": completed_runs,
                                    "total_runs": total_planned_runs,
                                    "percent": percent_before,
                                    "phase": "inference",
                                    "task_id": task_spec.id,
                                    "task_title": task_spec.title,
                                    "task_category": task_spec.category,
                                    "profile_name": profile.name,
                                }
                            )
                        )

                        try:
                            task_result = await self._execute_single_pair(
                                task_spec=task_spec,
                                profile=profile,
                                event_queue=event_queue,
                            )
                        except Exception as exc:
                            task_result = BenchmarkTaskResult(
                                task_id=task_spec.id,
                                task_category=task_spec.category,
                                task_title=task_spec.title,
                                profile_name=profile.name,
                                mode=profile.mode,
                                max_iterations=profile.max_iterations,
                                memory_mode=profile.memory_mode,
                                backend=profile.backend,
                                model=profile.model,
                                status="error",
                                error=str(exc),
                            )

                        self.results.append(task_result)
                        completed_runs += 1
                        percent_after = round(
                            (completed_runs / max(1, total_planned_runs)) * 100.0, 1
                        )

                        await event_queue.put(
                            _format_sse(
                                {
                                    "type": "benchmark_task_result",
                                    "run_id": self.run_id,
                                    "completed_runs": completed_runs,
                                    "total_runs": total_planned_runs,
                                    "percent": percent_after,
                                    "result": task_result.model_dump(),
                                }
                            )
                        )

                        # Проверяем сигнал мягкой остановки после завершения текущей задачи
                        if self._stop_event.is_set():
                            stop_triggered = True
                            await event_queue.put(
                                _format_sse(
                                    {
                                        "type": "benchmark_log",
                                        "level": "warning",
                                        "task_id": task_spec.id,
                                        "profile_name": profile.name,
                                        "message": (
                                            "Получен сигнал остановки (Graceful Cancellation). "
                                            "Текущая задача завершена, сохраняем собранные результаты..."
                                        ),
                                    }
                                )
                            )
                            break

                        # Пауза между запусками (если остались невыполненные задачи)
                        if completed_runs < total_planned_runs and self.request.delay_sec > 0:
                            await event_queue.put(
                                _format_sse(
                                    {
                                        "type": "benchmark_progress",
                                        "run_id": self.run_id,
                                        "completed_runs": completed_runs,
                                        "total_runs": total_planned_runs,
                                        "percent": percent_after,
                                        "phase": "delay",
                                        "task_id": task_spec.id,
                                        "task_title": task_spec.title,
                                        "task_category": task_spec.category,
                                        "profile_name": profile.name,
                                    }
                                )
                            )
                            interrupted = await self._cancellable_sleep(
                                self.request.delay_sec
                            )
                            if interrupted:
                                stop_triggered = True
                                break

                    if stop_triggered:
                        break

                final_status = "cancelled" if stop_triggered else "completed"
                self.status = final_status

            except Exception as exc:
                final_status = "error"
                self.status = "error"
                await event_queue.put(
                    _format_sse(
                        {
                            "type": "benchmark_log",
                            "level": "error",
                            "task_id": None,
                            "profile_name": None,
                            "message": f"Критическая ошибка бенчмарка: {exc}",
                        }
                    )
                )
            finally:
                # Гарантированное сохранение собранных результатов при любом исходе (включая cancelled)
                json_path, csv_path = self.save_results(
                    final_status=final_status,
                    started_at_iso=started_at_iso,
                    total_planned_runs=total_planned_runs,
                )
                summary_table = self.build_summary_table()

                await event_queue.put(
                    _format_sse(
                        {
                            "type": "benchmark_complete",
                            "run_id": self.run_id,
                            "status": final_status,
                            "completed_runs": len(self.results),
                            "total_runs": total_planned_runs,
                            "percent": round(
                                (len(self.results) / max(1, total_planned_runs)) * 100.0, 1
                            ),
                            "json_path": str(json_path),
                            "csv_path": str(csv_path),
                            "summary": summary_table,
                            "results": [r.model_dump() for r in self.results],
                        }
                    )
                )
                await event_queue.put(None)

        worker_task = asyncio.create_task(_runner_worker())
        try:
            while True:
                packet = await event_queue.get()
                if packet is None:
                    break
                yield packet
        finally:
            if not worker_task.done():
                worker_task.cancel()