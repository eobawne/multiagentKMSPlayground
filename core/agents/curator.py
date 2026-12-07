from typing import Optional

from core.agents.base import AgentRunConfig, BaseAgent
from core.llm_client import AgentLLMResult, SystemCallback, TokenCallback
from core.state import AgentState

import re

_CURATOR_REFUSAL_RE = re.compile(
    r"(?:"
    r"(?:информац\w*|данн\w*|сведен\w*|значен\w*|упоминан\w*|настройк\w*|параметр\w*)"
    r"[^.\n]{0,80}(?:отсутству\w*|не\s+(?:указан\w*|найден\w*|содерж\w*|определен\w*|упомина\w*))"
    r"|"
    r"(?:отсутству\w*|нет)\s+(?:информац\w*|данн\w*|сведен\w*|упоминан\w*|конкретн\w*\s+значен\w*)"
    r")",
    re.IGNORECASE,
)

class CuratorAgent(BaseAgent):
    """
    Роль «Куратор»: отбирает подтвержденные факты из найденных чанков БЗ.
    Обнаруживает обрыв по max_tokens (finish_reason == 'length') или потерю источников
    и гарантирует передачу полной фактуры Редактору.
    """

    role_name = "curator"
    system_prompt = (
        "Ты — Агент-Куратор знаний (Curator).\n"
        "Сопоставь фрагменты базы знаний с вопросом пользователя и составь сжатый, "
        "но полный нумерованный список подтвержденных фактов на русском языке.\n"
        "Обязательно сохраняй все точные имена полей, числовые значения и CLI-флаги из текста.\n"
        "Запрещено добавлять информацию не из контекста. В конце каждого пункта указывай источник в скобках [файл.md]."
    )

    async def run(
        self,
        state: AgentState,
        config: AgentRunConfig,
        on_token: Optional[TokenCallback] = None,
        on_system: Optional[SystemCallback] = None,
    ) -> AgentLLMResult:
        if not state.raw_evidence:
            evidence_text = "В локальной базе знаний не найдено релевантных фрагментов."
        else:
            blocks = []
            for idx, chunk in enumerate(state.raw_evidence, start=1):
                blocks.append(
                    f"Фрагмент #{idx} [{chunk.source_file} | {chunk.section_title}]:\n{chunk.content}"
                )
            evidence_text = "\n\n".join(blocks)

        user_prompt = (
            f"Вопрос пользователя:\n{state.task}\n\n"
            f"Фрагменты базы знаний:\n{evidence_text}\n\n"
            "Сформируй нумерованный список фактов на русском языке (с сохранением всех флагов и источников):"
        )

        llm_result = await self._invoke_llm(
            user_prompt=user_prompt,
            config=config,
            on_token=on_token,
            on_system=on_system,
            temperature_override=0.1,
            max_tokens_override=2048,
        )

        cleaned_content = llm_result.content.strip()

        # Проверка целостности вывода Куратора: обрыв по лимиту, незакрытая скобка или потеря файла-источника
        expected_sources = {c.source_file for c in state.raw_evidence}
        has_any_source = any(src in cleaned_content for src in expected_sources)
        ends_cleanly = bool(re.search(r'[.!?)}\]"»`*]$', cleaned_content))

        # Краткий законченный отказ при отсутствии данных в БЗ не считается обрывом сжатия
        is_valid_refusal = (
            len(cleaned_content) >= 40
            and ends_cleanly
            and _CURATOR_REFUSAL_RE.search(cleaned_content) is not None
        )

        is_truncated = (
            llm_result.finish_reason == "length"
            or cleaned_content.count("[") != cleaned_content.count("]")
            or (
                not is_valid_refusal
                and (
                    len(cleaned_content) < 200
                    or (bool(expected_sources) and not has_any_source)
                )
            )
        )

        if is_truncated and state.raw_evidence:
            raw_reference = "\n\n".join(
                f"{idx}. [{c.source_file} | {c.section_title}]: {c.content}"
                for idx, c in enumerate(state.raw_evidence, start=1)
            )
            state.curated_knowledge = raw_reference
            notice = (
                "\n\n[Авто-дополнение: ответ Куратора был неполным или оборван по лимиту — "
                "в AgentState передан полный верифицированный контекст BM25]"
            )
            if on_token is not None:
                await on_token(notice)
        else:
            state.curated_knowledge = cleaned_content

        return llm_result