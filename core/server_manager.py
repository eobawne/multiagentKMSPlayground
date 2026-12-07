import asyncio
import shutil
import socket
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from threading import Thread
from typing import Deque, Dict, List, Literal, Optional

import httpx
from pydantic import BaseModel

from configs.settings import settings

ServerState = Literal["Stopped", "Starting", "Running", "Error"]


class ServerStatusResponse(BaseModel):
    """Схема состояния субпроцесса llama-server.exe."""

    state: ServerState
    pid: Optional[int] = None
    host: str
    port: int
    active_model: Optional[str] = None
    active_draft_model: Optional[str] = None
    active_mmproj_model: Optional[str] = None
    ctx_size: Optional[int] = None
    uptime_seconds: Optional[float] = None
    last_error: Optional[str] = None
    command_line: Optional[List[str]] = None
    recent_logs: List[str] = []


class LlamaServerManager:
    """
    Менеджер жизненного цикла llama-server.exe.
    Поддерживает как запуск из UI с профилем ускоритель NVIDIA 12GB, так и подключение к уже запущенному внешнему процессу.
    """

    def __init__(self) -> None:
        self._process: Optional[subprocess.Popen[str]] = None
        self._state: ServerState = "Stopped"
        self._active_model: Optional[str] = None
        self._active_draft: Optional[str] = None
        self._active_mmproj: Optional[str] = None
        self._ctx_size: Optional[int] = None
        self._started_at: Optional[float] = None
        self._last_error: Optional[str] = None
        self._command_line: Optional[List[str]] = None
        self._log_buffer: Deque[str] = deque(maxlen=1000)
        self._lock = asyncio.Lock()

    def _resolve_binary(self) -> str:
        configured = settings.llama_server_bin
        candidate_path = Path(configured)

        if candidate_path.is_file():
            return str(candidate_path.resolve())

        found_in_path = shutil.which(configured)
        if found_in_path:
            return found_in_path

        raise FileNotFoundError(
            f"Бинарный файл '{configured}' не найден. Укажите полный путь в LLAMA_SERVER_BIN в файле .env."
        )

    @staticmethod
    def _is_port_in_use(host: str, port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.4)
            return sock.connect_ex((host, port)) == 0

    def _consume_stdout(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for line in iter(proc.stdout.readline, ""):
                cleaned = line.strip()
                if cleaned:
                    self._log_buffer.append(cleaned)
        except Exception:
            pass

    async def start_server(
        self,
        model_path: Path,
        draft_path: Optional[Path] = None,
        mmproj_path: Optional[Path] = None,
        ctx_size: int = settings.default_ctx_size,
    ) -> bool:
        async with self._lock:
            if self._process is not None and self._process.poll() is None:
                await self._stop_unlocked()

            self._last_error = None
            self._log_buffer.clear()

            # Если llama-server уже запущен вручную в терминале — подключаемся к нему без ошибки
            if self._is_port_in_use(settings.llama_host, settings.llama_port):
                if await self._wait_for_health(timeout_s=3.0):
                    self._state = "Running"
                    self._active_model = f"{model_path.name} (External CLI)"
                    self._ctx_size = ctx_size
                    self._started_at = time.monotonic()
                    self._log_buffer.append(
                        f"[INFO] Обнаружен уже работающий внешний сервер на {settings.llama_base_url}."
                    )
                    return True

                self._state = "Error"
                self._last_error = (
                    f"Порт {settings.llama_host}:{settings.llama_port} занят процессом, не отвечающим на /health."
                )
                return False

            try:
                binary_exec = self._resolve_binary()
            except FileNotFoundError as exc:
                self._state = "Error"
                self._last_error = str(exc)
                return False

            # Полный набор флагов под ваш профиль запуска
            cmd: List[str] = [
                binary_exec,
                "-m",
                str(model_path),
                "-ngl",
                str(settings.gpu_layers),
                "-c",
                str(ctx_size),
                "--flash-attn",
                "on",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "-b",
                str(settings.batch_size),
                "-ub",
                str(settings.ubatch_size),
                "-np",
                str(settings.parallel_slots),
                "-cram",
                str(settings.cache_ram),
                "--no-cache-idle-slots",
                "-lm",
                "none",
                "--host",
                settings.llama_host,
                "--port",
                str(settings.llama_port),
            ]

            if draft_path is not None:
                cmd.extend([
                    "--model-draft",
                    str(draft_path),
                    "-ngld",
                    str(settings.gpu_layers),
                ])

            if mmproj_path is not None:
                cmd.extend(["--mmproj", str(mmproj_path)])

            self._command_line = cmd
            self._state = "Starting"
            self._active_model = model_path.name
            self._active_draft = draft_path.name if draft_path else None
            self._active_mmproj = mmproj_path.name if mmproj_path else None
            self._ctx_size = ctx_size

            creation_flags = 0
            if sys.platform == "win32":
                creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP

            try:
                self._process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creation_flags,
                )
            except Exception as exc:
                self._state = "Error"
                self._last_error = f"Не удалось запустить процесс llama-server: {exc}"
                self._process = None
                return False

            reader_thread = Thread(
                target=self._consume_stdout,
                args=(self._process,),
                daemon=True,
                name="llama-stdout-reader",
            )
            reader_thread.start()

            ready = await self._wait_for_health(timeout_s=settings.health_check_timeout_s)
            if ready:
                self._state = "Running"
                self._started_at = time.monotonic()
                return True

            await self._stop_unlocked()
            self._state = "Error"
            if not self._last_error:
                tail_logs = " | ".join(list(self._log_buffer)[-8:])
                self._last_error = f"Сервер не вышел в готовность. Лог: {tail_logs or 'нет вывода'}"
            return False

    async def _wait_for_health(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        health_url = f"{settings.llama_base_url}/health"

        async with httpx.AsyncClient(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._process is not None and self._process.poll() is not None:
                    exit_code = self._process.returncode
                    tail_logs = " | ".join(list(self._log_buffer)[-8:])
                    self._last_error = (
                        f"Процесс llama-server завершился с кодом {exit_code}. Детали: {tail_logs}"
                    )
                    return False

                try:
                    resp = await client.get(health_url)
                    if resp.status_code == 200:
                        payload = resp.json()
                        status_str = str(payload.get("status", "")).lower()
                        if status_str in ("ok", "ready", ""):
                            return True
                except (httpx.RequestError, ValueError):
                    pass

                await asyncio.sleep(0.5)

        return False

    async def stop_server(self) -> bool:
        async with self._lock:
            return await self._stop_unlocked()

    async def _stop_unlocked(self) -> bool:
        if self._process is None:
            self._state = "Stopped"
            self._started_at = None
            self._active_model = None
            return True

        pid = self._process.pid
        proc = self._process

        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    await asyncio.to_thread(proc.wait, 3.0)
                except subprocess.TimeoutExpired:
                    if sys.platform == "win32":
                        await asyncio.to_thread(
                            subprocess.run,
                            ["taskkill", "/F", "/T", "/PID", str(pid)],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                    else:
                        proc.kill()
                    try:
                        await asyncio.to_thread(proc.wait, 2.0)
                    except subprocess.TimeoutExpired:
                        pass
        except Exception as exc:
            self._last_error = f"Ошибка при остановке процесса (PID {pid}): {exc}"
            return False
        finally:
            self._process = None
            self._state = "Stopped"
            self._started_at = None
            self._active_model = None
            self._active_draft = None
            self._active_mmproj = None

        return True

    def get_status(self) -> Dict[str, object]:
        if self._process is not None:
            return_code = self._process.poll()
            if return_code is not None and self._state in ("Running", "Starting"):
                self._state = "Error"
                tail_logs = " | ".join(list(self._log_buffer)[-8:])
                self._last_error = f"Процесс неожиданно завершился (код {return_code}). Лог: {tail_logs}"
                self._process = None
                self._started_at = None
        else:
            # Автоматическое определение внешнего процесса llama-server.exe
            port_busy = self._is_port_in_use(settings.llama_host, settings.llama_port)
            if port_busy and self._state == "Stopped":
                self._state = "Running"
                self._active_model = "External CLI llama-server"
            elif not port_busy and self._state == "Running":
                self._state = "Stopped"
                self._active_model = None

        uptime = (
            round(time.monotonic() - self._started_at, 1)
            if self._started_at is not None and self._state == "Running"
            else None
        )

        status_obj = ServerStatusResponse(
            state=self._state,
            pid=self._process.pid if self._process else None,
            host=settings.llama_host,
            port=settings.llama_port,
            active_model=self._active_model,
            active_draft_model=self._active_draft,
            active_mmproj_model=self._active_mmproj,
            ctx_size=self._ctx_size or settings.default_ctx_size,
            uptime_seconds=uptime,
            last_error=self._last_error,
            command_line=self._command_line,
            recent_logs=list(self._log_buffer),
        )
        return status_obj.model_dump()