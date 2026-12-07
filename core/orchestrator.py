import asyncio
import json
import time
from typing import AsyncGenerator, List, Optional

from core.agents import (
    AgentRunConfig,
    CriticAgent,
    CuratorAgent,
    EditorAgent,
    ResearcherAgent,
)
from core.knowledge_base import BM25KnowledgeBase
from core.llm_client import UnifiedLLMClient
from core.state import AgentState, DocumentChunk, MemoryMode, PipelineMetrics


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _format_raw_evidence(chunks: List[DocumentChunk]) -> str:
    """Форматирует сырые чанки BM25 для прямой передачи Редактору и Критику в режиме memory_mode='raw'."""
    if not chunks:
        return "В локальной базе знаний не найдено релевантных фрагментов."
    return "\n\n".join(
        f"{idx}. [{c.source_file} | {c.section_title}]:\n{c.content}"
        for idx, c in enumerate(chunks, start=1)
    )


class MultiAgentOrchestrator:
    """
    Оркестратор мультиагентного пайплайна с поддержкой:
    - memory_mode: 'curated' (фильтрация Куратором) и 'raw' (прямые чанки BM25 без Куратора);
    - max_iterations == 0: один проход Редактора + разовая оценка Критика без цикла правок;
    - max_iterations in 1..5: цикл Редактор <-> Критик с откатом к лучшему черновику (Best Draft Rollback).
    """

    def __init__(
        self, llm_client: UnifiedLLMClient, knowledge_base: BM25KnowledgeBase
    ) -> None:
        self.llm_client = llm_client
        self.kb = knowledge_base
        self.researcher = ResearcherAgent(llm_client, knowledge_base)
        self.curator = CuratorAgent(llm_client)
        self.editor = EditorAgent(llm_client)
        self.critic = CriticAgent(llm_client)

    async def run_stream(
        self,
        task: str,
        config: AgentRunConfig,
        max_iterations: int = 2,
        memory_mode: MemoryMode = "curated",
    ) -> AsyncGenerator[str, None]:
        state = AgentState(
            task=task,
            memory_mode=memory_mode,
            iteration=1,
            max_iterations=max_iterations,
        )
        metrics = PipelineMetrics(mode="multi_agent", backend_used=config.backend)
        pipeline_start = time.perf_counter()

        event_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        def make_token_cb(agent_name: str, iteration: int):
            async def _cb(token: str) -> None:
                await event_queue.put(
                    _sse_event(
                        {
                            "type": "agent_token",
                            "agent": agent_name,
                            "iteration": iteration,
                            "content": token,
                        }
                    )
                )

            return _cb

        async def on_system_cb(msg: str) -> None:
            if msg == UnifiedLLMClient.FALLBACK_NOTICE:
                metrics.fallback_triggered = True
                metrics.backend_used = "google (fallback)"
            await event_queue.put(_sse_event({"type": "system", "content": msg}))

        def record_llm_call(step_key: str, res_metrics) -> None:
            metrics.step_durations_s[step_key] = round(
                metrics.step_durations_s.get(step_key, 0.0) + res_metrics.wall_clock_s,
                3,
            )
            metrics.llm_calls_count += 1
            metrics.total_prompt_tokens += res_metrics.prompt_tokens
            metrics.total_completion_tokens += res_metrics.completion_tokens
            metrics.total_tokens = (
                metrics.total_prompt_tokens + metrics.total_completion_tokens
            )
            metrics.backend_used = res_metrics.backend_used
            if res_metrics.fallback_triggered:
                metrics.fallback_triggered = True

        async def _pipeline_worker() -> None:
            try:
                await event_queue.put(
                    _sse_event(
                        {
                            "type": "pipeline_start",
                            "mode": "multi_agent",
                            "max_iterations": max_iterations,
                            "memory_mode": memory_mode,
                        }
                    )
                )

                # Шаг 1: Исследователь
                await event_queue.put(
                    _sse_event(
                        {
                            "type": "agent_start",
                            "agent": "researcher",
                            "iteration": 1,
                            "max_iterations": max_iterations,
                        }
                    )
                )
                res_researcher = await self.researcher.run(
                    state=state,
                    config=config,
                    on_token=make_token_cb("researcher", 1),
                    on_system=on_system_cb,
                )
                record_llm_call("researcher", res_researcher.metrics)
                await event_queue.put(
                    _sse_event(
                        {
                            "type": "agent_done",
                            "agent": "researcher",
                            "iteration": 1,
                            "duration_s": res_researcher.metrics.wall_clock_s,
                            "tokens": res_researcher.metrics.prompt_tokens
                            + res_researcher.metrics.completion_tokens,
                        }
                    )
                )

                # Шаг 2: Куратор (curated) или прямая передача сырых чанков (raw)
                if memory_mode == "curated":
                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "agent_start",
                                "agent": "curator",
                                "iteration": 1,
                                "max_iterations": max_iterations,
                            }
                        )
                    )
                    res_curator = await self.curator.run(
                        state=state,
                        config=config,
                        on_token=make_token_cb("curator", 1),
                        on_system=on_system_cb,
                    )
                    record_llm_call("curator", res_curator.metrics)
                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "agent_done",
                                "agent": "curator",
                                "iteration": 1,
                                "duration_s": res_curator.metrics.wall_clock_s,
                                "tokens": res_curator.metrics.prompt_tokens
                                + res_curator.metrics.completion_tokens,
                            }
                        )
                    )
                else:
                    state.curated_knowledge = _format_raw_evidence(state.raw_evidence)
                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "agent_start",
                                "agent": "curator",
                                "iteration": 1,
                                "max_iterations": max_iterations,
                            }
                        )
                    )
                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "agent_token",
                                "agent": "curator",
                                "iteration": 1,
                                "content": (
                                    "[Режим memory_mode='raw': шаг Куратора пропущен. "
                                    f"Напрямую передано чанков BM25: {len(state.raw_evidence)}]"
                                ),
                            }
                        )
                    )
                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "agent_done",
                                "agent": "curator",
                                "iteration": 1,
                                "duration_s": 0.0,
                                "tokens": 0,
                            }
                        )
                    )

                # Шаг 3 и 4: либо max_iterations == 0 (без цикла правок), либо цикл 1..max_iterations
                if max_iterations == 0:
                    state.iteration = 1

                    # Однократный синтез ответа Редактором
                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "agent_start",
                                "agent": "editor",
                                "iteration": 1,
                                "max_iterations": 0,
                            }
                        )
                    )
                    res_editor = await self.editor.run(
                        state=state,
                        config=config,
                        on_token=make_token_cb("editor", 1),
                        on_system=on_system_cb,
                    )
                    record_llm_call("editor_iter_1", res_editor.metrics)
                    state.draft_history.append(state.draft)
                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "agent_done",
                                "agent": "editor",
                                "iteration": 1,
                                "duration_s": res_editor.metrics.wall_clock_s,
                                "tokens": res_editor.metrics.prompt_tokens
                                + res_editor.metrics.completion_tokens,
                            }
                        )
                    )

                    # Однократный вызов Критика исключительно для оценки и списка замечаний
                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "agent_start",
                                "agent": "critic",
                                "iteration": 1,
                                "max_iterations": 0,
                            }
                        )
                    )
                    verdict, res_critic = await self.critic.run(
                        state=state,
                        config=config,
                        on_token=make_token_cb("critic", 1),
                        on_system=on_system_cb,
                    )
                    record_llm_call("critic_eval", res_critic.metrics)

                    metrics.revision_count = 0
                    metrics.critic_score = verdict.score
                    metrics.final_score = verdict.score
                    metrics.critic_issues = list(verdict.issues)

                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "critic_verdict",
                                "iteration": 1,
                                "max_iterations": 0,
                                "verdict": verdict.model_dump(),
                            }
                        )
                    )
                    await event_queue.put(
                        _sse_event(
                            {
                                "type": "agent_done",
                                "agent": "critic",
                                "iteration": 1,
                                "duration_s": res_critic.metrics.wall_clock_s,
                                "tokens": res_critic.metrics.prompt_tokens
                                + res_critic.metrics.completion_tokens,
                            }
                        )
                    )

                    state.final_answer = state.draft
                else:
                    best_draft: str = ""
                    best_score: int = -1
                    best_issues: List[str] = []
                    last_verdict = None

                    for current_iter in range(1, max_iterations + 1):
                        state.iteration = current_iter

                        # Запуск Редактора
                        await event_queue.put(
                            _sse_event(
                                {
                                    "type": "agent_start",
                                    "agent": "editor",
                                    "iteration": current_iter,
                                    "max_iterations": max_iterations,
                                }
                            )
                        )
                        res_editor = await self.editor.run(
                            state=state,
                            config=config,
                            on_token=make_token_cb("editor", current_iter),
                            on_system=on_system_cb,
                        )
                        record_llm_call(f"editor_iter_{current_iter}", res_editor.metrics)
                        state.draft_history.append(state.draft)
                        await event_queue.put(
                            _sse_event(
                                {
                                    "type": "agent_done",
                                    "agent": "editor",
                                    "iteration": current_iter,
                                    "duration_s": res_editor.metrics.wall_clock_s,
                                    "tokens": res_editor.metrics.prompt_tokens
                                    + res_editor.metrics.completion_tokens,
                                }
                            )
                        )

                        # Запуск Критика
                        await event_queue.put(
                            _sse_event(
                                {
                                    "type": "agent_start",
                                    "agent": "critic",
                                    "iteration": current_iter,
                                    "max_iterations": max_iterations,
                                }
                            )
                        )
                        verdict, res_critic = await self.critic.run(
                            state=state,
                            config=config,
                            on_token=make_token_cb("critic", current_iter),
                            on_system=on_system_cb,
                        )
                        last_verdict = verdict
                        record_llm_call(f"critic_iter_{current_iter}", res_critic.metrics)

                        current_draft_clean = state.draft.strip()
                        if len(current_draft_clean) > 120 and verdict.score >= best_score:
                            best_score = verdict.score
                            best_draft = current_draft_clean
                            best_issues = list(verdict.issues)
                        elif not best_draft and current_draft_clean:
                            best_draft = current_draft_clean
                            best_score = verdict.score
                            best_issues = list(verdict.issues)

                        metrics.critic_score = best_score if best_score > 0 else verdict.score
                        metrics.final_score = metrics.critic_score
                        metrics.critic_issues = (
                            best_issues if best_score > 0 else list(verdict.issues)
                        )

                        await event_queue.put(
                            _sse_event(
                                {
                                    "type": "critic_verdict",
                                    "iteration": current_iter,
                                    "max_iterations": max_iterations,
                                    "verdict": verdict.model_dump(),
                                }
                            )
                        )
                        await event_queue.put(
                            _sse_event(
                                {
                                    "type": "agent_done",
                                    "agent": "critic",
                                    "iteration": current_iter,
                                    "duration_s": res_critic.metrics.wall_clock_s,
                                    "tokens": res_critic.metrics.prompt_tokens
                                    + res_critic.metrics.completion_tokens,
                                }
                            )
                        )

                        if verdict.approved:
                            best_draft = current_draft_clean or best_draft
                            best_score = verdict.score
                            best_issues = list(verdict.issues)
                            metrics.critic_score = best_score
                            metrics.final_score = best_score
                            metrics.critic_issues = best_issues
                            break

                        if current_iter < max_iterations:
                            metrics.revision_count += 1
                            if len(current_draft_clean) < 120 and best_draft:
                                state.draft = best_draft

                    state.final_answer = best_draft or state.draft
                    if last_verdict is not None and metrics.critic_score is None:
                        metrics.critic_score = last_verdict.score
                        metrics.final_score = last_verdict.score
                        metrics.critic_issues = list(last_verdict.issues)

                metrics.wall_clock_time_s = round(
                    time.perf_counter() - pipeline_start, 3
                )

                await event_queue.put(
                    _sse_event(
                        {
                            "type": "pipeline_result",
                            "state": state.model_dump(),
                            "metrics": metrics.model_dump(),
                        }
                    )
                )
            except Exception as exc:
                await event_queue.put(
                    _sse_event({"type": "error", "content": str(exc)})
                )
            finally:
                await event_queue.put(None)

        worker_task = asyncio.create_task(_pipeline_worker())
        try:
            while True:
                packet = await event_queue.get()
                if packet is None:
                    break
                yield packet
        finally:
            if not worker_task.done():
                worker_task.cancel()


class SingleAgentBaseline:
    """
    Контрольный режим Single-Agent Baseline:
    Прямой поиск BM25 -> единый вызов LLM для генерации ответа ->
    однократный финальный вызов CriticAgent исключительно для выставления critic_score и critic_issues
    без цикла правок (с учетом затрат Критика в метриках).
    """

    SYSTEM_PROMPT = (
        "Ты — ИИ-ассистент системы управления знаниями.\n"
        "Ответь подробно на русском языке, используя исключительно предоставленные фрагменты документации из базы знаний.\n"
        "Если в базе знаний нет информации для ответа на вопрос, прямо укажи на отсутствие данных и не выдумывай параметры.\n"
        "Указывай источники в квадратных скобках [файл.md]."
    )

    def __init__(
        self, llm_client: UnifiedLLMClient, knowledge_base: BM25KnowledgeBase
    ) -> None:
        self.llm_client = llm_client
        self.kb = knowledge_base
        self.critic = CriticAgent(llm_client)

    async def run_stream(
        self,
        task: str,
        config: AgentRunConfig,
        memory_mode: MemoryMode = "raw",
    ) -> AsyncGenerator[str, None]:
        state = AgentState(
            task=task,
            memory_mode=memory_mode,
            iteration=1,
            max_iterations=0,
        )
        metrics = PipelineMetrics(mode="single_agent", backend_used=config.backend)
        pipeline_start = time.perf_counter()

        event_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        def make_token_cb(agent_name: str):
            async def _cb(token: str) -> None:
                await event_queue.put(
                    _sse_event(
                        {
                            "type": "agent_token",
                            "agent": agent_name,
                            "iteration": 1,
                            "content": token,
                        }
                    )
                )

            return _cb

        async def on_system_cb(msg: str) -> None:
            if msg == UnifiedLLMClient.FALLBACK_NOTICE:
                metrics.fallback_triggered = True
                metrics.backend_used = "google (fallback)"
            await event_queue.put(_sse_event({"type": "system", "content": msg}))

        async def _baseline_worker() -> None:
            try:
                await event_queue.put(
                    _sse_event(
                        {
                            "type": "pipeline_start",
                            "mode": "single_agent",
                            "max_iterations": 0,
                            "memory_mode": memory_mode,
                        }
                    )
                )

                # Однократный прямой поиск BM25
                t_search_start = time.perf_counter()
                found_chunks = self.kb.search(task, top_k=5)
                state.search_queries = [task]
                state.raw_evidence = found_chunks
                metrics.step_durations_s["bm25_search"] = round(
                    time.perf_counter() - t_search_start, 4
                )

                context_text = _format_raw_evidence(found_chunks)
                state.curated_knowledge = context_text

                # Шаг 1: Генерация ответа одиночным агентом
                await event_queue.put(
                    _sse_event(
                        {
                            "type": "agent_start",
                            "agent": "editor",
                            "iteration": 1,
                            "max_iterations": 1,
                        }
                    )
                )

                user_prompt = (
                    f"Контекст из базы знаний:\n{context_text}\n\n"
                    f"Вопрос пользователя:\n{task}\n\n"
                    "Напиши подробный технический ответ на русском языке:"
                )

                res = await self.llm_client.stream_chat_completion(
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    backend=config.backend,
                    model=config.model,
                    use_fallback=config.use_fallback,
                    api_key=config.api_key,
                    fallback_model=config.fallback_model,
                    temperature=config.temperature,
                    max_tokens=max(config.max_tokens, 2048),
                    on_token=make_token_cb("editor"),
                    on_system=on_system_cb,
                    check_abrupt_ending=True,
                )

                state.draft = res.content
                state.draft_history.append(res.content)
                state.final_answer = res.content

                metrics.step_durations_s["single_agent_llm"] = res.metrics.wall_clock_s
                metrics.llm_calls_count += 1
                metrics.total_prompt_tokens += res.metrics.prompt_tokens
                metrics.total_completion_tokens += res.metrics.completion_tokens
                metrics.total_tokens = (
                    metrics.total_prompt_tokens + metrics.total_completion_tokens
                )
                metrics.backend_used = res.metrics.backend_used
                if res.metrics.fallback_triggered:
                    metrics.fallback_triggered = True

                await event_queue.put(
                    _sse_event(
                        {
                            "type": "agent_done",
                            "agent": "editor",
                            "iteration": 1,
                            "duration_s": res.metrics.wall_clock_s,
                            "tokens": res.metrics.prompt_tokens
                            + res.metrics.completion_tokens,
                        }
                    )
                )

                # Шаг 2: Однократная финальная оценка Критика (без цикла правок)
                await event_queue.put(
                    _sse_event(
                        {
                            "type": "agent_start",
                            "agent": "critic",
                            "iteration": 1,
                            "max_iterations": 0,
                        }
                    )
                )

                verdict, res_critic = await self.critic.run(
                    state=state,
                    config=config,
                    on_token=make_token_cb("critic"),
                    on_system=on_system_cb,
                )

                metrics.step_durations_s["critic_eval"] = res_critic.metrics.wall_clock_s
                metrics.llm_calls_count += 1
                metrics.total_prompt_tokens += res_critic.metrics.prompt_tokens
                metrics.total_completion_tokens += res_critic.metrics.completion_tokens
                metrics.total_tokens = (
                    metrics.total_prompt_tokens + metrics.total_completion_tokens
                )
                metrics.revision_count = 0
                metrics.critic_score = verdict.score
                metrics.final_score = verdict.score
                metrics.critic_issues = list(verdict.issues)
                if res_critic.metrics.fallback_triggered:
                    metrics.fallback_triggered = True

                await event_queue.put(
                    _sse_event(
                        {
                            "type": "critic_verdict",
                            "iteration": 1,
                            "max_iterations": 0,
                            "verdict": verdict.model_dump(),
                        }
                    )
                )
                await event_queue.put(
                    _sse_event(
                        {
                            "type": "agent_done",
                            "agent": "critic",
                            "iteration": 1,
                            "duration_s": res_critic.metrics.wall_clock_s,
                            "tokens": res_critic.metrics.prompt_tokens
                            + res_critic.metrics.completion_tokens,
                        }
                    )
                )

                metrics.wall_clock_time_s = round(
                    time.perf_counter() - pipeline_start, 3
                )

                await event_queue.put(
                    _sse_event(
                        {
                            "type": "pipeline_result",
                            "state": state.model_dump(),
                            "metrics": metrics.model_dump(),
                        }
                    )
                )
            except Exception as exc:
                await event_queue.put(
                    _sse_event({"type": "error", "content": str(exc)})
                )
            finally:
                await event_queue.put(None)

        worker_task = asyncio.create_task(_baseline_worker())
        try:
            while True:
                packet = await event_queue.get()
                if packet is None:
                    break
                yield packet
        finally:
            if not worker_task.done():
                worker_task.cancel()