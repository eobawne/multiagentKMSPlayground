from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal
from pydantic import BaseModel, Field


ModelCategory = Literal["base", "draft", "mmproj"]


class GGUFModelInfo(BaseModel):
    """Метаданные обнаруженного GGUF-файла."""

    name: str = Field(..., description="Имя файла модели")
    relative_path: str = Field(..., description="Путь относительно директории models/")
    full_path: str = Field(..., description="Абсолютный путь в файловой системе")
    size_bytes: int = Field(..., description="Размер файла в байтах")
    size_mb: float = Field(..., description="Размер файла в мегабайтах")
    size_gb: float = Field(..., description="Размер файла в гигабайтах")
    modified_at: str = Field(..., description="ISO-время последнего изменения")
    category: ModelCategory = Field(..., description="Классификация весов: base, draft, mmproj")


class ScanSummary(BaseModel):
    """Структурированный результат сканирования каталога моделей."""

    models_directory: str
    scanned_at: str
    total_count: int
    base_models: List[GGUFModelInfo] = Field(default_factory=list)
    draft_models: List[GGUFModelInfo] = Field(default_factory=list)
    mmproj_models: List[GGUFModelInfo] = Field(default_factory=list)


class ModelScanner:
    """Сервис рекурсивного обнаружения и классификации моделей GGUF."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir: Path = models_dir.resolve()
        self._last_scan: ScanSummary | None = None

    def ensure_directory(self) -> None:
        """Создает каталог models/, если он еще не существует."""
        self.models_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _classify_file(filename: str) -> ModelCategory:
        """Определяет назначение GGUF-файла по маркерам в имени."""
        lower_name = filename.lower()
        if "mmproj" in lower_name or "projector" in lower_name:
            return "mmproj"
        if "mtp" in lower_name or "draft" in lower_name:
            return "draft"
        return "base"

    def rescan(self) -> ScanSummary:
        """Рекурсивно сканирует каталог models/ и обновляет кэш доступных весов."""
        self.ensure_directory()

        base_list: List[GGUFModelInfo] = []
        draft_list: List[GGUFModelInfo] = []
        mmproj_list: List[GGUFModelInfo] = []

        for file_path in sorted(self.models_dir.rglob("*.gguf")):
            if not file_path.is_file():
                continue

            try:
                stat = file_path.stat()
            except OSError:
                continue

            size_bytes = stat.st_size
            size_mb = round(size_bytes / (1024 * 1024), 2)
            size_gb = round(size_bytes / (1024 * 1024 * 1024), 3)
            modified_iso = datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).isoformat()

            category = self._classify_file(file_path.name)
            rel_path = file_path.relative_to(self.models_dir).as_posix()

            info = GGUFModelInfo(
                name=file_path.name,
                relative_path=rel_path,
                full_path=str(file_path.resolve()),
                size_bytes=size_bytes,
                size_mb=size_mb,
                size_gb=size_gb,
                modified_at=modified_iso,
                category=category,
            )

            if category == "base":
                base_list.append(info)
            elif category == "draft":
                draft_list.append(info)
            else:
                mmproj_list.append(info)

        self._last_scan = ScanSummary(
            models_directory=str(self.models_dir),
            scanned_at=datetime.now(tz=timezone.utc).isoformat(),
            total_count=len(base_list) + len(draft_list) + len(mmproj_list),
            base_models=base_list,
            draft_models=draft_list,
            mmproj_models=mmproj_list,
        )
        return self._last_scan

    def get_cached_or_scan(self) -> ScanSummary:
        """Возвращает последний результат сканирования или выполняет первичный обход."""
        if self._last_scan is None:
            return self.rescan()
        return self._last_scan

    def resolve_safe_path(self, relative_or_full_path: str) -> Path:
        """Безопасно разрешает путь к модели внутри директории models/."""
        candidate = Path(relative_or_full_path)
        if not candidate.is_absolute():
            candidate = (self.models_dir / candidate).resolve()
        else:
            candidate = candidate.resolve()

        # Защита от Path Traversal
        if self.models_dir not in candidate.parents and candidate != self.models_dir:
            raise ValueError(
                f"Доступ запрещен: файл '{candidate}' находится вне каталога '{self.models_dir}'"
            )

        if not candidate.is_file() or candidate.suffix.lower() != ".gguf":
            raise FileNotFoundError(f"GGUF файл не найден: '{candidate}'")

        return candidate