from typing import Dict, List, Optional
from pydantic import BaseModel

from core.llm_client import (
    AgentLLMResult,
    BackendType,
    SystemCallback,
    TokenCallback,
    UnifiedLLMClient,
)


class AgentRunConfig(BaseModel):
    backend: BackendType = "local"
    model: str = "local-model"
    use_fallback: bool = False
    api_key: Optional[str] = None
    fallback_model: Optional[str] = "gemini-3.5-flash-lite"
    temperature: float = 0.2
    max_tokens: int = 2048


class BaseAgent:
    role_name: str = "base"
    system_prompt: str = "Ты — специализированный агент в мультиагентной системе управления знаниями."

    def __init__(self, llm_client: UnifiedLLMClient) -> None:
        self.llm_client = llm_client

    async def _invoke_llm(
        self,
        user_prompt: str,
        config: AgentRunConfig,
        on_token: Optional[TokenCallback] = None,
        on_system: Optional[SystemCallback] = None,
        temperature_override: Optional[float] = None,
        max_tokens_override: Optional[int] = None,
        response_format: Optional[dict] = None,
        check_abrupt_ending: bool = False,
    ) -> AgentLLMResult:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return await self.llm_client.stream_chat_completion(
            messages=messages,
            backend=config.backend,
            model=config.model,
            use_fallback=config.use_fallback,
            api_key=config.api_key,
            fallback_model=config.fallback_model,
            temperature=(
                temperature_override
                if temperature_override is not None
                else config.temperature
            ),
            max_tokens=(
                max_tokens_override
                if max_tokens_override is not None
                else config.max_tokens
            ),
            response_format=response_format,
            on_token=on_token,
            on_system=on_system,
            check_abrupt_ending=check_abrupt_ending,
        )