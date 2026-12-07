"""Пакет специализированных ролей мультиагентного пайплайна."""
from core.agents.base import AgentRunConfig, BaseAgent
from core.agents.critic import CriticAgent
from core.agents.curator import CuratorAgent
from core.agents.editor import EditorAgent
from core.agents.researcher import ResearcherAgent

__all__ = [
    "AgentRunConfig",
    "BaseAgent",
    "ResearcherAgent",
    "CuratorAgent",
    "EditorAgent",
    "CriticAgent",
]