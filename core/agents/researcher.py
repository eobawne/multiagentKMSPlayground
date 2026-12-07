from typing import Dict, Optional

from core.agents.base import AgentRunConfig, BaseAgent
from core.knowledge_base import BM25KnowledgeBase
from core.llm_client import AgentLLMResult, SystemCallback, TokenCallback, UnifiedLLMClient
from core.state import AgentState, DocumentChunk


class ResearcherAgent(BaseAgent):
    """
    Роль «Исследователь»: генерирует 3 поисковых запроса для BM25 и собирает релевантные чанки БЗ.
    """

    role_name = "researcher"
    system_prompt = (
        "Ты — Агент-Исследователь (Researcher) в системе управления знаниями.\n"
        "Твоя задача — выдать ровно 3 точных поисковых запроса на русском языке "
        "(ключевые термины, названия объектов и флагов) для поиска по документации BM25.\n"
        "Выведи ровно 3 строки, по одному запросу на строку, без нумерации и вводных слов."
    )

    def __init__(
        self, llm_client: UnifiedLLMClient, knowledge_base: BM25KnowledgeBase
    ) -> None:
        super().__init__(llm_client)
        self.kb = knowledge_base

    async def run(
        self,
        state: AgentState,
        config: AgentRunConfig,
        top_k_per_query: int = 5,
        on_token: Optional[TokenCallback] = None,
        on_system: Optional[SystemCallback] = None,
    ) -> AgentLLMResult:
        user_prompt = (
            f"Вопрос пользователя:\n{state.task}\n\n"
            "3 поисковых запроса для базы знаний:"
        )

        llm_result = await self._invoke_llm(
            user_prompt=user_prompt,
            config=config,
            on_token=on_token,
            on_system=on_system,
            temperature_override=0.1,
            max_tokens_override=512,
        )

        ignore_prefixes = ("*", "role:", "constraint", "topic", "query", "draft:")
        raw_lines = []
        for line in llm_result.content.splitlines():
            cleaned_line = line.strip().lstrip("1234567890.-*• ")
            if len(cleaned_line) >= 4 and not cleaned_line.lower().startswith(ignore_prefixes):
                raw_lines.append(cleaned_line)

        queries = raw_lines[:3]

        if not queries:
            queries = [state.task]
            if on_token is not None:
                await on_token(state.task)
        elif state.task not in queries:
            queries.append(state.task)

        state.search_queries = queries

        unique_chunks: Dict[str, DocumentChunk] = {}
        for q in queries:
            found = self.kb.search(q, top_k=top_k_per_query)
            for chunk in found:
                existing = unique_chunks.get(chunk.chunk_id)
                if existing is None or chunk.score > existing.score:
                    unique_chunks[chunk.chunk_id] = chunk

        sorted_evidence = sorted(
            unique_chunks.values(), key=lambda c: c.score, reverse=True
        )[:6]
        state.raw_evidence = sorted_evidence

        summary_lines = ["\n\n--- Извлеченные фрагменты БЗ (BM25) ---"]
        for c in sorted_evidence:
            summary_lines.append(
                f"• [{c.source_file} | {c.section_title}] (score: {c.score})"
            )
        summary_block = "\n".join(summary_lines)
        if on_token is not None:
            await on_token(summary_block)

        llm_result.content = f"{'\n'.join(queries[:3])}{summary_block}"
        return llm_result