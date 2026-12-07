import asyncio
import json
import logging
import re
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    TypeVar,
)

import httpx
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    RateLimitError,
)
from pydantic import BaseModel

from configs.settings import settings

logger = logging.getLogger(__name__)

BackendType = Literal["local", "google"]
TokenCallback = Callable[[str], Awaitable[None]]
SystemCallback = Callable[[str], Awaitable[None]]
T = TypeVar("T")

RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}

# Контекстные переопределения политики повторов для проброса через вложенные вызовы агентов
_active_max_retries: ContextVar[Optional[int]] = ContextVar(
    "llm_active_max_retries", default=None
)
_active_backoff_sec: ContextVar[Optional[float]] = ContextVar(
    "llm_active_backoff_sec", default=None
)


class EmptyModelResponseError(RuntimeError):
    """Исключение при возврате моделью пустого текста (например, при исчерпании лимита на рассуждения)."""


def strip_thinking_blocks(raw_text: str) -> str:
    """
    Удаляет блоки рассуждений <thought>...</thought> только в самом начале вывода модели,
    не затрагивая буквальные упоминания тегов внутри технического текста и цитат.
    """
    if not raw_text:
        return ""

    text = raw_text.strip()
    while text.startswith("<thought>"):
        if "</thought>" in text:
            _, _, text = text.partition("</thought>")
            text = text.strip()
        else:
            return ""

    return text


class TelemetryMetrics(BaseModel):
    backend_used: str
    model_used: str
    fallback_triggered: bool = False
    ttft_ms: float
    wall_clock_s: float
    prompt_tokens: int
    completion_tokens: int
    tokens_per_sec: float


class AgentLLMResult(BaseModel):
    content: str
    metrics: TelemetryMetrics
    finish_reason: Optional[str] = None


class UnifiedLLMClient:
    """
    Унифицированный OpenAI-совместимый клиент для локального llama-server и Google AI Studio.
    Поддерживает стриминг, нестриминговые вызовы, автоматический fallback и retry с экспоненциальным backoff.
    """

    FALLBACK_NOTICE = (
        "[System: Локальный сервер недоступен, переключение на резервный Google API...]"
    )

    @contextmanager
    def retry_policy(
        self,
        max_retries: Optional[int] = None,
        base_backoff_sec: Optional[float] = None,
    ) -> Iterator[None]:
        """Временно переопределяет параметры retry/backoff для всех вызовов в текущем asyncio-контексте."""
        tok_retries = _active_max_retries.set(max_retries)
        tok_backoff = _active_backoff_sec.set(base_backoff_sec)
        try:
            yield
        finally:
            _active_max_retries.reset(tok_retries)
            _active_backoff_sec.reset(tok_backoff)

    @staticmethod
    def _resolve_retry_params(
        max_retries: Optional[int],
        base_backoff_sec: Optional[float],
    ) -> tuple[int, float]:
        ctx_retries = _active_max_retries.get()
        ctx_backoff = _active_backoff_sec.get()

        resolved_retries = (
            max_retries
            if max_retries is not None
            else (
                ctx_retries
                if ctx_retries is not None
                else settings.default_max_retries
            )
        )
        resolved_backoff = (
            base_backoff_sec
            if base_backoff_sec is not None
            else (
                ctx_backoff
                if ctx_backoff is not None
                else settings.default_backoff_sec
            )
        )
        return max(0, int(resolved_retries)), max(0.1, float(resolved_backoff))

    @staticmethod
    def _is_retryable_error(exc: Exception) -> tuple[bool, bool, str]:
        """
        Определяет, подлежит ли исключение повторному выполнению.
        Возвращает кортеж: (retryable, is_rate_limit_429, human_reason).
        """
        if isinstance(exc, EmptyModelResponseError):
            return True, False, str(exc)

        if isinstance(exc, RateLimitError):
            return True, True, f"HTTP 429 Rate Limit ({exc})"

        if isinstance(exc, APIStatusError):
            status = getattr(exc, "status_code", None)
            if status == 429:
                return True, True, f"HTTP 429 Rate Limit ({exc})"
            if status in RETRYABLE_HTTP_STATUS_CODES:
                return True, False, f"Транзиентная ошибка сервера HTTP {status} ({exc})"
            return False, False, str(exc)

        if isinstance(
            exc,
            (
                APIConnectionError,
                APITimeoutError,
                httpx.TimeoutException,
                httpx.ConnectError,
                httpx.ReadError,
                httpx.RemoteProtocolError,
            ),
        ):
            return True, False, f"Транзиентная сетевая ошибка ({type(exc).__name__}: {exc})"

        return False, False, str(exc)

    async def _execute_with_retry(
        self,
        coro_factory: Callable[[], Awaitable[T]],
        backend_label: str,
        max_retries: Optional[int] = None,
        base_backoff_sec: Optional[float] = None,
        on_system: Optional[SystemCallback] = None,
    ) -> T:
        """
        Выполняет асинхронный вызов с экспоненциальным backoff: backoff_sec * (2 ** attempt)
        при HTTP 429, пустом ответе модели или транзиентных сетевых сбоях.
        """
        resolved_retries, resolved_backoff = self._resolve_retry_params(
            max_retries, base_backoff_sec
        )

        last_exc: Optional[Exception] = None
        for attempt in range(resolved_retries + 1):
            try:
                return await coro_factory()
            except Exception as exc:
                last_exc = exc
                retryable, is_429, reason = self._is_retryable_error(exc)
                if not retryable or attempt >= resolved_retries:
                    raise

                wait_sec = round(resolved_backoff * (2 ** attempt), 2)
                tag = "HTTP 429 Rate Limit" if is_429 else "Транзиентный сбой / пустой ответ"
                notice = (
                    f"[Retry {attempt + 1}/{resolved_retries} | {backend_label}] "
                    f"{tag}. Ожидание {wait_sec} с перед повтором... ({reason})"
                )

                logger.warning(notice)
                sys.stdout.write(f"\n{notice}\n")
                sys.stdout.flush()

                if on_system is not None:
                    await on_system(notice)

                await asyncio.sleep(wait_sec)

        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _build_local_client() -> AsyncOpenAI:
        raw_http_client = httpx.AsyncClient(
            base_url=settings.llama_openai_url,
            timeout=httpx.Timeout(180.0, connect=5.0),
            http1=True,
            http2=False,
        )
        return AsyncOpenAI(
            base_url=settings.llama_openai_url,
            api_key="sk-local-llama-cpp",
            http_client=raw_http_client,
            max_retries=0,
        )

    @staticmethod
    def _build_google_client(api_key: Optional[str]) -> AsyncOpenAI:
        resolved_key = (api_key or settings.google_api_key or "").strip()
        if not resolved_key:
            raise ValueError(
                "Не указан API-ключ для Google AI Studio. Задайте ключ в интерфейсе или в .env."
            )
        return AsyncOpenAI(
            base_url=settings.google_openai_base_url,
            api_key=resolved_key,
            timeout=httpx.Timeout(120.0, connect=10.0),
            max_retries=0,
        )

    @staticmethod
    def _format_sse(payload: dict) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def stream_chat_completion(
        self,
        messages: List[Dict[str, str]],
        backend: BackendType = "local",
        model: str = "local-model",
        use_fallback: bool = False,
        api_key: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        response_format: Optional[dict] = None,
        on_token: Optional[TokenCallback] = None,
        on_system: Optional[SystemCallback] = None,
        max_retries: Optional[int] = None,
        base_backoff_sec: Optional[float] = None,
        check_abrupt_ending: bool = False,
    ) -> AgentLLMResult:
        """Стриминговый запрос к LLM с автоматическим retry (backoff) и опциональным fallback на Google API."""
        if backend == "local":
            try:
                return await self._execute_with_retry(
                    coro_factory=lambda: self._run_completion_stream(
                        client=self._build_local_client(),
                        backend_label="local (llama.cpp)",
                        model_name=model or "local-gguf",
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                        fallback_triggered=False,
                        is_local=True,
                        on_token=on_token,
                        check_abrupt_ending=check_abrupt_ending,
                    ),
                    backend_label="local (llama.cpp)",
                    max_retries=max_retries,
                    base_backoff_sec=base_backoff_sec,
                    on_system=on_system,
                )
            except (APIConnectionError, APITimeoutError, APIError, httpx.HTTPError, Exception) as exc:
                sys.stdout.write(f"\n[ERROR] Сбой локального инференса: {exc}\n")
                sys.stdout.flush()

                if not use_fallback:
                    raise RuntimeError(f"Ошибка локального сервера llama.cpp: {exc}") from exc

                sys.stdout.write(f"\n{self.FALLBACK_NOTICE}\n")
                sys.stdout.flush()
                if on_system is not None:
                    await on_system(self.FALLBACK_NOTICE)

                target_google_model = (
                    fallback_model or settings.default_google_model or "gemma-4-31b-it"
                )
                return await self._execute_with_retry(
                    coro_factory=lambda: self._run_completion_stream(
                        client=self._build_google_client(api_key),
                        backend_label="google (fallback)",
                        model_name=target_google_model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                        fallback_triggered=True,
                        is_local=False,
                        on_token=on_token,
                        check_abrupt_ending=check_abrupt_ending,
                    ),
                    backend_label="google (fallback)",
                    max_retries=max_retries,
                    base_backoff_sec=base_backoff_sec,
                    on_system=on_system,
                )

        target_model = model or settings.default_google_model
        return await self._execute_with_retry(
            coro_factory=lambda: self._run_completion_stream(
                client=self._build_google_client(api_key),
                backend_label="google (direct)",
                model_name=target_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                fallback_triggered=False,
                is_local=False,
                on_token=on_token,
                check_abrupt_ending=check_abrupt_ending,
            ),
            backend_label="google (direct)",
            max_retries=max_retries,
            base_backoff_sec=base_backoff_sec,
            on_system=on_system,
        )

    async def complete_chat(
        self,
        messages: List[Dict[str, str]],
        backend: BackendType = "local",
        model: str = "local-model",
        use_fallback: bool = False,
        api_key: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        response_format: Optional[dict] = None,
        on_system: Optional[SystemCallback] = None,
        max_retries: Optional[int] = None,
        base_backoff_sec: Optional[float] = None,
    ) -> AgentLLMResult:
        """Нестриминговый (обычный) запрос к LLM с поддержкой retry/backoff и fallback."""
        if backend == "local":
            try:
                return await self._execute_with_retry(
                    coro_factory=lambda: self._run_completion_non_stream(
                        client=self._build_local_client(),
                        backend_label="local (llama.cpp)",
                        model_name=model or "local-gguf",
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                        fallback_triggered=False,
                        is_local=True,
                    ),
                    backend_label="local (llama.cpp)",
                    max_retries=max_retries,
                    base_backoff_sec=base_backoff_sec,
                    on_system=on_system,
                )
            except (APIConnectionError, APITimeoutError, APIError, httpx.HTTPError, Exception) as exc:
                sys.stdout.write(f"\n[ERROR] Сбой локального инференса (non-stream): {exc}\n")
                sys.stdout.flush()

                if not use_fallback:
                    raise RuntimeError(f"Ошибка локального сервера llama.cpp: {exc}") from exc

                sys.stdout.write(f"\n{self.FALLBACK_NOTICE}\n")
                sys.stdout.flush()
                if on_system is not None:
                    await on_system(self.FALLBACK_NOTICE)

                target_google_model = (
                    fallback_model or settings.default_google_model or "gemma-4-31b-it"
                )
                return await self._execute_with_retry(
                    coro_factory=lambda: self._run_completion_non_stream(
                        client=self._build_google_client(api_key),
                        backend_label="google (fallback)",
                        model_name=target_google_model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                        fallback_triggered=True,
                        is_local=False,
                    ),
                    backend_label="google (fallback)",
                    max_retries=max_retries,
                    base_backoff_sec=base_backoff_sec,
                    on_system=on_system,
                )

        target_model = model or settings.default_google_model
        return await self._execute_with_retry(
            coro_factory=lambda: self._run_completion_non_stream(
                client=self._build_google_client(api_key),
                backend_label="google (direct)",
                model_name=target_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                fallback_triggered=False,
                is_local=False,
            ),
            backend_label="google (direct)",
            max_retries=max_retries,
            base_backoff_sec=base_backoff_sec,
            on_system=on_system,
        )

    async def _run_completion_non_stream(
        self,
        client: AsyncOpenAI,
        backend_label: str,
        model_name: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: Optional[dict],
        fallback_triggered: bool,
        is_local: bool,
    ) -> AgentLLMResult:
        start_time = time.perf_counter()
        joined_prompt = " ".join(m.get("content", "") for m in messages)
        prompt_tokens_estimated = max(1, int(len(joined_prompt.split()) * 1.35))

        create_kwargs: dict = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        if response_format is not None:
            create_kwargs["response_format"] = response_format

        if is_local:
            create_kwargs["frequency_penalty"] = 0.15
            create_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False},
            }
        else:
            create_kwargs["reasoning_effort"] = "low"

        try:
            response = await client.chat.completions.create(**create_kwargs)
        except BadRequestError:
            create_kwargs.pop("extra_body", None)
            create_kwargs.pop("reasoning_effort", None)
            create_kwargs.pop("response_format", None)
            response = await client.chat.completions.create(**create_kwargs)

        end_time = time.perf_counter()
        wall_clock_s = max(0.001, end_time - start_time)

        finish_reason: Optional[str] = None
        raw_content = ""
        if response.choices:
            choice = response.choices[0]
            if getattr(choice, "finish_reason", None) is not None:
                finish_reason = str(choice.finish_reason)
            raw_content = (getattr(choice.message, "content", None) or "").strip()

        cleaned_final = strip_thinking_blocks(raw_content)
        if not cleaned_final:
            raise EmptyModelResponseError(
                f"Модель '{model_name}' вернула пустой ответ (finish_reason={finish_reason})."
            )

        usage = getattr(response, "usage", None)
        final_prompt_tokens = (
            int(usage.prompt_tokens)
            if usage is not None and getattr(usage, "prompt_tokens", None) is not None
            else prompt_tokens_estimated
        )
        final_completion_tokens = (
            int(usage.completion_tokens)
            if usage is not None and getattr(usage, "completion_tokens", None) is not None
            else max(1, int(len(cleaned_final.split()) * 1.35))
        )
        tokens_per_sec = round(final_completion_tokens / wall_clock_s, 2)

        metrics = TelemetryMetrics(
            backend_used=backend_label,
            model_used=model_name,
            fallback_triggered=fallback_triggered,
            ttft_ms=round(wall_clock_s * 1000.0, 2),
            wall_clock_s=round(wall_clock_s, 3),
            prompt_tokens=final_prompt_tokens,
            completion_tokens=final_completion_tokens,
            tokens_per_sec=tokens_per_sec,
        )

        return AgentLLMResult(
            content=cleaned_final,
            metrics=metrics,
            finish_reason=finish_reason,
        )

    async def _run_completion_stream(
        self,
        client: AsyncOpenAI,
        backend_label: str,
        model_name: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: Optional[dict],
        fallback_triggered: bool,
        is_local: bool,
        on_token: Optional[TokenCallback] = None,
        check_abrupt_ending: bool = False,
    ) -> AgentLLMResult:
        start_time = time.perf_counter()
        first_token_time: Optional[float] = None

        joined_prompt = " ".join(m.get("content", "") for m in messages)
        prompt_tokens_estimated = max(1, int(len(joined_prompt.split()) * 1.35))
        prompt_tokens_reported: Optional[int] = None
        completion_tokens_reported: Optional[int] = None
        received_chunks_count = 0
        finish_reason: Optional[str] = None

        collected_content: List[str] = []
        in_thought_block = False
        has_emitted_visible_text = False
        stream_buffer = ""

        create_kwargs: dict = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        if response_format is not None:
            create_kwargs["response_format"] = response_format

        if is_local:
            create_kwargs["frequency_penalty"] = 0.15
            create_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False},
            }
        else:
            create_kwargs["reasoning_effort"] = "low"

        try:
            stream = await client.chat.completions.create(**create_kwargs)
        except BadRequestError:
            create_kwargs.pop("extra_body", None)
            create_kwargs.pop("reasoning_effort", None)
            create_kwargs.pop("response_format", None)
            create_kwargs.pop("stream_options", None)
            stream = await client.chat.completions.create(**create_kwargs)

        async for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                if getattr(usage, "prompt_tokens", None) is not None:
                    prompt_tokens_reported = int(usage.prompt_tokens)
                if getattr(usage, "completion_tokens", None) is not None:
                    completion_tokens_reported = int(usage.completion_tokens)

            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            if getattr(choice, "finish_reason", None) is not None:
                finish_reason = str(choice.finish_reason)

            delta = choice.delta
            content_part = getattr(delta, "content", None)
            reasoning_part = getattr(delta, "reasoning_content", None)

            if reasoning_part is None and hasattr(delta, "model_extra") and delta.model_extra:
                reasoning_part = (
                    delta.model_extra.get("reasoning_content")
                    or delta.model_extra.get("reasoning")
                )

            if content_part or reasoning_part:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                received_chunks_count += 1

            # Скрытый reasoning никогда не попадает ни в UI, ни в AgentState
            if reasoning_part and not content_part:
                continue

            if not content_part:
                continue

            collected_content.append(content_part)
            sys.stdout.write(content_part)
            sys.stdout.flush()

            # Фильтрация <thought>...</thought> только до появления первого видимого текста
            if has_emitted_visible_text:
                if on_token is not None:
                    await on_token(content_part)
            else:
                stream_buffer += content_part
                while stream_buffer:
                    if not in_thought_block:
                        stripped_buf = stream_buffer.lstrip()
                        if stripped_buf.startswith("<thought>"):
                            _, _, after = stripped_buf.partition("<thought>")
                            in_thought_block = True
                            stream_buffer = after
                        elif "<thought>".startswith(stripped_buf) and len(stripped_buf) < 9:
                            break
                        else:
                            has_emitted_visible_text = True
                            if on_token is not None:
                                await on_token(stream_buffer)
                            stream_buffer = ""
                            break
                    else:
                        if "</thought>" in stream_buffer:
                            _, _, after = stream_buffer.partition("</thought>")
                            in_thought_block = False
                            stream_buffer = after.lstrip("\n ")
                        else:
                            if len(stream_buffer) > 12:
                                stream_buffer = stream_buffer[-12:]
                            break

        if stream_buffer and not in_thought_block and on_token is not None:
            await on_token(stream_buffer)

        end_time = time.perf_counter()
        wall_clock_s = max(0.001, end_time - start_time)
        ttft_ms = (
            (first_token_time - start_time) * 1000.0
            if first_token_time is not None
            else wall_clock_s * 1000.0
        )

        raw_full_content = "".join(collected_content).strip()
        cleaned_final = strip_thinking_blocks(raw_full_content)

        # Обрыв без финального знака препинания / закрывающей скобки / markdown-символа
        ends_cleanly = bool(re.search(r'[.!?)}\]"»`*]$', cleaned_final))
        abnormal_finish = (
            (finish_reason is not None and finish_reason.lower() not in ("stop", "length", "tool_calls", "content_filter"))
            or (finish_reason is None and not ends_cleanly)
        )
        is_abrupt_prose = (
            check_abrupt_ending
            and len(cleaned_final) < 80
            and not ends_cleanly
        )

        if not cleaned_final or abnormal_finish or is_abrupt_prose:
            raise EmptyModelResponseError(
                f"Модель '{model_name}' вернула пустой или оборванный ответ "
                f"(len={len(cleaned_final)}, finish_reason={finish_reason})."
            )

        final_prompt_tokens = prompt_tokens_reported or prompt_tokens_estimated
        final_completion_tokens = completion_tokens_reported or max(1, received_chunks_count)

        generation_duration_s = (
            max(0.001, end_time - first_token_time)
            if first_token_time is not None and final_completion_tokens > 1
            else wall_clock_s
        )
        tokens_per_sec = round(final_completion_tokens / generation_duration_s, 2)

        metrics = TelemetryMetrics(
            backend_used=backend_label,
            model_used=model_name,
            fallback_triggered=fallback_triggered,
            ttft_ms=round(ttft_ms, 2),
            wall_clock_s=round(wall_clock_s, 3),
            prompt_tokens=final_prompt_tokens,
            completion_tokens=final_completion_tokens,
            tokens_per_sec=tokens_per_sec,
        )

        return AgentLLMResult(
            content=cleaned_final,
            metrics=metrics,
            finish_reason=finish_reason,
        )

    async def stream_inference(
        self,
        prompt: str,
        backend: BackendType = "local",
        model: str = "local-model",
        use_fallback: bool = False,
        api_key: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        max_retries: Optional[int] = None,
        base_backoff_sec: Optional[float] = None,
    ) -> AsyncGenerator[str, None]:
        """Прямой SSE-генератор для одиночного Smoke Test (совместимость с Этапом 1)."""
        async_q: asyncio.Queue[Optional[str]] = asyncio.Queue()

        async def _push_tok(tok: str) -> None:
            await async_q.put(self._format_sse({"type": "token", "content": tok}))

        async def _push_sys(msg: str) -> None:
            await async_q.put(self._format_sse({"type": "system", "content": msg}))

        messages = [
            {
                "role": "system",
                "content": "Ты — высокоточный аналитический ИИ-ассистент в системе управления знаниями.",
            },
            {"role": "user", "content": prompt},
        ]

        async def _worker() -> None:
            try:
                res = await self.stream_chat_completion(
                    messages=messages,
                    backend=backend,
                    model=model,
                    use_fallback=use_fallback,
                    api_key=api_key,
                    fallback_model=fallback_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_token=_push_tok,
                    on_system=_push_sys,
                    max_retries=max_retries,
                    base_backoff_sec=base_backoff_sec,
                )
                await async_q.put(
                    self._format_sse({"type": "metrics", "data": res.metrics.model_dump()})
                )
            except Exception as exc:
                await async_q.put(self._format_sse({"type": "error", "content": str(exc)}))
            finally:
                await async_q.put(None)

        task = asyncio.create_task(_worker())
        try:
            while True:
                item = await async_q.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                task.cancel()