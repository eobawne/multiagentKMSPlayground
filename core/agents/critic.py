import json
import re
from typing import Optional, Tuple

from pydantic import ValidationError

from core.agents.base import AgentRunConfig, BaseAgent
from core.llm_client import (
    AgentLLMResult,
    SystemCallback,
    TokenCallback,
    strip_thinking_blocks,
)
from core.state import AgentState, CriticVerdict


class CriticAgent(BaseAgent):
    """
    Роль «Критик»: сверяет черновик Редактора строго с фактами Куратора и возвращает CriticVerdict в JSON.
    """

    role_name = "critic"
    system_prompt = (
        "Ты — строгий Агент-Критик (Critic) в системе контроля качества знаний.\n"
        "Сверь черновик Редактора с вопросом пользователя и фактами Куратора:\n"
        "1. Проверь отсутствие галлюцинаций (каждый флаг и параметр в черновике обязан присутствовать в фактах Куратора).\n"
        "2. Проверь, не упущены ли важные факты, флаги или источники из списка Куратора.\n"
        "3. Запрещено предлагать в suggestions флаги, которых нет в фактах Куратора.\n\n"
        "Верни ответ СТРОГО в формате валидного JSON на русском языке по схеме:\n"
        "{\n"
        '  "approved": true или false,\n'
        '  "score": целое число от 1 до 10,\n'
        '  "issues": ["список проблем или []"],\n'
        '  "suggestions": ["конкретные правки по фактам Куратора или []"]\n'
        "}\n"
        "Если score >= 8 и черновик точно отражает все факты Куратора, ставь \"approved\": true."
    )

    @staticmethod
    def extract_and_validate_json(raw_text: str) -> Optional[CriticVerdict]:
        cleaned = strip_thinking_blocks(raw_text) or raw_text.strip()

        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            candidate = fence_match.group(1)
        else:
            start_idx = cleaned.find("{")
            end_idx = cleaned.rfind("}")
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                candidate = cleaned[start_idx : end_idx + 1]
            else:
                candidate = ""

        if candidate:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    score_val = int(parsed.get("score", 8))
                    score_val = max(1, min(10, score_val))
                    parsed["score"] = score_val
                    if "approved" not in parsed:
                        parsed["approved"] = score_val >= 8
                    if not isinstance(parsed.get("issues"), list):
                        parsed["issues"] = []
                    if not isinstance(parsed.get("suggestions"), list):
                        parsed["suggestions"] = []
                return CriticVerdict.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError, ValueError, TypeError):
                pass

        # Резервное извлечение при обрезанном JSON, чтобы не потерять реальный отказ Критика
        approved_m = re.search(r'"approved"\s*:\s*(true|false)', cleaned, re.IGNORECASE)
        score_m = re.search(r'"score"\s*:\s*(\d+)', cleaned)
        if approved_m or score_m:
            score_val = max(1, min(10, int(score_m.group(1)))) if score_m else 6
            approved_val = (
                approved_m.group(1).lower() == "true"
                if approved_m
                else score_val >= 8
            )
            issues_block = re.search(r'"issues"\s*:\s*\[(.*?)\]', cleaned, re.DOTALL)
            extracted_issues = (
                re.findall(r'"([^"]+)"', issues_block.group(1))
                if issues_block
                else []
            )
            return CriticVerdict(
                approved=approved_val,
                score=score_val,
                issues=extracted_issues,
                suggestions=["Устрани указанные замечания и проверь полноту ответа."],
            )

        return None

    async def run(
        self,
        state: AgentState,
        config: AgentRunConfig,
        on_token: Optional[TokenCallback] = None,
        on_system: Optional[SystemCallback] = None,
    ) -> Tuple[CriticVerdict, AgentLLMResult]:
        user_prompt = (
            f"Вопрос пользователя:\n{state.task}\n\n"
            f"Факты Куратора (единственный источник истины):\n{state.curated_knowledge}\n\n"
            f"Черновик Редактора (Итерация {state.iteration}):\n{state.draft}\n\n"
            "Вынеси вердикт в формате JSON:"
        )

        # JSON-грамматику активируем только на локальном llama-server (для совместимости с Gemma на Google API)
        resp_fmt = {"type": "json_object"}

        llm_result = await self._invoke_llm(
            user_prompt=user_prompt,
            config=config,
            on_token=on_token,
            on_system=on_system,
            temperature_override=0.1,
            max_tokens_override=1024,
            response_format={"type": "json_object"},
        )

        verdict = self.extract_and_validate_json(llm_result.content)
        if verdict is not None:
            state.critic_feedback.append(verdict)
            return verdict, llm_result

        draft_len = len(state.draft.strip())
        if draft_len < 120:
            verdict = CriticVerdict(
                approved=False,
                score=3,
                issues=["Черновик Редактора пуст или оборван (короче 120 символов)."],
                suggestions=["Сформируй полный развёрнутый ответ на русском языке строго по фактам Куратора."],
            )
        else:
            verdict = CriticVerdict(
                approved=False,
                score=6,
                issues=["Сбой парсинга JSON-вердикта Критика — автоматическое одобрение отключено."],
                suggestions=["Проверь полноту и структуру ответа, сохранив все факты и ссылки на источники."],
            )

        if on_token is not None:
            await on_token(
                "\n" + json.dumps(verdict.model_dump(), ensure_ascii=False, indent=2)
            )

        state.critic_feedback.append(verdict)
        return verdict, llm_result