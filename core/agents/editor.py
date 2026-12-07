from typing import Optional

from core.agents.base import AgentRunConfig, BaseAgent
from core.llm_client import AgentLLMResult, SystemCallback, TokenCallback
from core.state import AgentState


class EditorAgent(BaseAgent):
    """
    Роль «Редактор»: синтезирует исчерпывающий структурированный ответ на русском языке
    строго на основе фактов Куратора и точечно исправляет замечания Критика.
    """

    role_name = "editor"
    system_prompt = (
        "Ты — ведущий технический писатель и Агент-Редактор (Editor).\n"
        "Напиши точный, логически структурированный ответ на русском языке "
        "исключительно на основе предоставленных фактов Куратора.\n"
        "Обязательно перечисли все релевантные названия полей, CLI-флаги, числовые параметры "
        "и ссылки на источники в квадратных скобках [файл.md]. Не выдумывай флаги, которых нет в фактах."
    )

    async def run(
        self,
        state: AgentState,
        config: AgentRunConfig,
        on_token: Optional[TokenCallback] = None,
        on_system: Optional[SystemCallback] = None,
    ) -> AgentLLMResult:
        has_valid_prev_draft = len(state.draft.strip()) > 100

        if state.critic_feedback and has_valid_prev_draft:
            last_verdict = state.critic_feedback[-1]
            issues_str = "\n".join(f"- {item}" for item in last_verdict.issues) or "Нет"
            suggestions_str = (
                "\n".join(f"- {item}" for item in last_verdict.suggestions) or "Нет"
            )
            user_prompt = (
                f"Вопрос пользователя:\n{state.task}\n\n"
                f"Проверенные факты Куратора:\n{state.curated_knowledge}\n\n"
                f"Предыдущий черновик:\n{state.draft}\n\n"
                f"Замечания Критика:\n"
                f"Проблемы:\n{issues_str}\n"
                f"Инструкции:\n{suggestions_str}\n\n"
                "Напиши исправленный и полный ответ на русском языке, опираясь строго на факты Куратора:"
            )
        else:
            user_prompt = (
                f"Вопрос пользователя:\n{state.task}\n\n"
                f"Проверенные факты Куратора:\n{state.curated_knowledge}\n\n"
                "Напиши подробный структурированный технический ответ на русском языке:"
            )

        effective_max_tokens = max(config.max_tokens, 2048)

        llm_result = await self._invoke_llm(
            user_prompt=user_prompt,
            config=config,
            on_token=on_token,
            on_system=on_system,
            temperature_override=config.temperature,
            max_tokens_override=effective_max_tokens,
            check_abrupt_ending=True,
        )
        state.draft = llm_result.content
        return llm_result