import re
from pathlib import Path
from typing import List, Set

from rank_bm25 import BM25Okapi

from core.state import DocumentChunk


STOP_WORDS: Set[str] = {
    # Русские стоп-слова
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще", "нет",
    "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли", "если",
    "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь", "опять",
    "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей", "может", "они",
    "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем", "была",
    "сам", "чтоб", "без", "будто", "чего", "раз", "тоже", "себе", "под", "будет",
    "ж", "тогда", "кто", "этот", "того", "потому", "этого", "какой", "совсем",
    "ним", "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас",
    "были", "куда", "зачем", "всех", "никогда", "можно", "при", "наконец", "два",
    "об", "другой", "хоть", "после", "над", "больше", "тот", "через", "эти", "нас",
    "про", "всего", "них", "какая", "много", "разве", "три", "эту", "моя", "впрочем",
    "хорошо", "свою", "этой", "перед", "иногда", "лучше", "чуть", "том", "нельзя",
    "такой", "им", "более", "всегда", "конечно", "всю", "между", "это",
    # Английские стоп-слова
    "the", "and", "of", "to", "in", "is", "for", "on", "that", "with", "as", "by",
    "at", "from", "be", "this", "are", "or", "an", "it", "not", "can", "have",
}

TOKEN_PATTERN = re.compile(r"[a-zа-яё0-9_+-]+(?:[./][a-zа-яё0-9_+-]+)*", re.IGNORECASE)
SUBTOKEN_SPLIT_PATTERN = re.compile(r"[./]+")
HEADER_PATTERN = re.compile(r"^(#{1,3})\s+(.+)$")


class BM25KnowledgeBase:
    """Локальный поисковый движок по Markdown-корпусу на базе алгоритма BM25Okapi."""

    def __init__(self, knowledge_dir: Path) -> None:
        self.knowledge_dir: Path = knowledge_dir.resolve()
        self.chunks: List[DocumentChunk] = []
        self._tokenized_corpus: List[List[str]] = []
        self._bm25: BM25Okapi | None = None
        self.reload()

    def ensure_directory(self) -> None:
        """Гарантирует наличие директории data/knowledge/."""
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Приводит текст к нижнему регистру, очищает от пунктуации и фильтрует стоп-слова."""
        raw_tokens = TOKEN_PATTERN.findall(text.lower().replace("ё", "е"))
        processed: List[str] = []

        for tok in raw_tokens:
            if tok in STOP_WORDS or len(tok) < 2:
                continue

            processed.append(tok)
            is_compound = "." in tok or "/" in tok

            if not is_compound and len(tok) >= 6 and not tok.isdigit():
                processed.append(f"stem_{tok[:5]}")

            if is_compound:
                for sub_tok in SUBTOKEN_SPLIT_PATTERN.split(tok):
                    if not sub_tok or sub_tok in STOP_WORDS or len(sub_tok) < 2:
                        continue
                    processed.append(sub_tok)
                    if len(sub_tok) >= 6 and not sub_tok.isdigit():
                        processed.append(f"stem_{sub_tok[:5]}")

        return processed

    def _parse_markdown_file(self, file_path: Path) -> List[DocumentChunk]:
        """Разбивает Markdown-документ на логические секции по заголовкам #, ##, ###."""
        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError:
            return []

        lines = text.splitlines()
        current_title = file_path.stem
        current_buffer: List[str] = []
        file_chunks: List[DocumentChunk] = []
        section_idx = 0

        def flush_section(title: str, buf: List[str]) -> None:
            nonlocal section_idx
            body = "\n".join(buf).strip()
            if not body:
                return

            if len(body) > 1400:
                paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
                acc: List[str] = []
                acc_len = 0
                for para in paragraphs:
                    if acc_len + len(para) > 1100 and acc:
                        section_idx += 1
                        file_chunks.append(
                            DocumentChunk(
                                chunk_id=f"{file_path.stem}#{section_idx}",
                                source_file=file_path.name,
                                section_title=title,
                                content="\n\n".join(acc),
                            )
                        )
                        acc = [para]
                        acc_len = len(para)
                    else:
                        acc.append(para)
                        acc_len += len(para)
                if acc:
                    section_idx += 1
                    file_chunks.append(
                        DocumentChunk(
                            chunk_id=f"{file_path.stem}#{section_idx}",
                            source_file=file_path.name,
                            section_title=title,
                            content="\n\n".join(acc),
                        )
                    )
            else:
                section_idx += 1
                file_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{file_path.stem}#{section_idx}",
                        source_file=file_path.name,
                        section_title=title,
                        content=body,
                    )
                )

        for line in lines:
            header_match = HEADER_PATTERN.match(line.strip())
            if header_match:
                flush_section(current_title, current_buffer)
                current_title = header_match.group(2).strip()
                current_buffer = []
            else:
                current_buffer.append(line)

        flush_section(current_title, current_buffer)
        return file_chunks

    def reload(self) -> int:
        """Пересканирует директорию data/knowledge/*.md и перестраивает индекс BM25Okapi."""
        self.ensure_directory()
        loaded_chunks: List[DocumentChunk] = []

        for md_path in sorted(self.knowledge_dir.glob("*.md")):
            if md_path.is_file():
                loaded_chunks.extend(self._parse_markdown_file(md_path))

        self.chunks = loaded_chunks
        self._tokenized_corpus = [
            self.tokenize(f"{chunk.section_title} {chunk.content}")
            for chunk in self.chunks
        ]

        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
            # Коррекция отрицательных значений IDF для частотных токенов в малых корпусах
            for token, idf_val in self._bm25.idf.items():
                if idf_val <= 0:
                    self._bm25.idf[token] = 0.05
        else:
            self._bm25 = None

        return len(self.chunks)

    def search(self, query: str, top_k: int = 3) -> List[DocumentChunk]:
        """Выполняет ранжированный поиск чанков по запросу с использованием BM25Okapi."""
        if not self.chunks or self._bm25 is None:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return [
                chunk.model_copy(update={"score": 0.0})
                for chunk in self.chunks[:top_k]
            ]

        raw_scores = self._bm25.get_scores(query_tokens)
        scored_indices = sorted(
            enumerate(raw_scores), key=lambda item: item[1], reverse=True
        )

        results: List[DocumentChunk] = []
        for idx, score in scored_indices[:top_k]:
            if score > 0.0 or len(results) == 0:
                results.append(
                    self.chunks[idx].model_copy(update={"score": round(float(score), 4)})
                )

        return results

    def get_stats(self) -> dict:
        """Возвращает сводку по загруженной базе знаний."""
        files = sorted({c.source_file for c in self.chunks})
        return {
            "knowledge_dir": str(self.knowledge_dir),
            "files_count": len(files),
            "files": files,
            "chunks_count": len(self.chunks),
        }