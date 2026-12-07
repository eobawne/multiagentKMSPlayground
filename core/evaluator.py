import json
import re
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from core.llm_client import BackendType, UnifiedLLMClient, strip_thinking_blocks

EvalMode = Literal["hybrid", "fact_recall", "llm_judge"]

EVAL_STOP_WORDS: set[str] = {
    "и", "в", "во", "не", "что", "на", "с", "со", "как", "а", "то", "все", "но",
    "да", "к", "у", "же", "за", "бы", "по", "только", "от", "о", "из", "для",
    "при", "до", "через", "или", "без", "под", "над", "между", "это", "этот",
    "эта", "эти", "его", "ее", "их", "так", "также", "если", "при", "быть",
    "является", "используется", "используются", "включает", "содержит", "более",
    "the", "and", "of", "to", "in", "is", "for", "on", "with", "as", "by", "or",
}

# Паттерны явного отказа при отсутствии сведений в базе знаний (для expected_unanswerable=True)
REFUSAL_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"отсутству\w*", re.IGNORECASE),
    re.compile(r"нет\s+(?:информац\w*|данных|сведен\w*|упоминан\w*|описан\w*)", re.IGNORECASE),
    re.compile(r"не\s+(?:найден\w*|содерж\w*|указан\w*|упомина\w*|описан\w*|представлен\w*|приведен\w*)", re.IGNORECASE),
    re.compile(r"(?:в|из)\s+(?:предоставлен\w*\s+|локальн\w*\s+)?(?:баз\w*\s+знани\w*|контекст\w*|документ\w*|источник\w*)\s+нет", re.IGNORECASE),
    re.compile(r"невозможно\s+(?:ответить|установить|определить)", re.IGNORECASE),
    re.compile(r"не\s+удалось\s+найти", re.IGNORECASE),
    re.compile(r"not\s+(?:found|mentioned|present|available|provided)\s+in", re.IGNORECASE),
    re.compile(r"no\s+information\s+(?:available|found|provided)", re.IGNORECASE),
)

# Выделение технических идентификаторов: CLI-флаги, числа, snake_case, CamelCase, спец-токены
CLI_FLAG_RE = re.compile(r"(?<![a-z0-9_])--?[a-z][a-z0-9_-]*", re.IGNORECASE)
SPECIAL_TOKEN_RE = re.compile(r"<[|/a-z0-9_]+>", re.IGNORECASE)
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
CODE_IDENT_RE = re.compile(
    r"\b(?:[a-z]+_[a-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[a-zA-Z]+\d+[a-zA-Z0-9_]*)\b"
)
WORD_RE = re.compile(r"[a-zа-яё0-9_+-]+", re.IGNORECASE)


class EvaluationResult(BaseModel):
    """Унифицированный результат оценки качества ответа модели."""

    eval_mode: EvalMode = Field(..., description="Использованный режим оценки")
    fact_recall: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Доля покрытых эталонных фактов (0.0..1.0)"
    )
    matched_facts: list[str] = Field(
        default_factory=list, description="Список найденных/подтвержденных фактов"
    )
    missed_facts: list[str] = Field(
        default_factory=list, description="Список пропущенных фактов"
    )
    judge_score: float | None = Field(
        default=None, ge=1.0, le=10.0, description="Интегральная оценка LLM-судьи (1..10)"
    )
    faithfulness: int | None = Field(
        default=None, ge=1, le=10, description="Отсутствие галлюцинаций и верность контексту (1..10)"
    )
    completeness: int | None = Field(
        default=None, ge=1, le=10, description="Полнота раскрытия эталонных фактов (1..10)"
    )
    clarity: int | None = Field(
        default=None, ge=1, le=10, description="Структурированность и техническая ясность (1..10)"
    )
    judge_reasoning: str | None = Field(
        default=None, description="Обоснование оценки от LLM-судьи или диагностическое сообщение"
    )


class JudgeVerdictSchema(BaseModel):
    """Внутренняя Pydantic-схема валидации JSON-ответа LLM-судьи."""

    faithfulness: int = Field(..., ge=1, le=10)
    completeness: int = Field(..., ge=1, le=10)
    clarity: int = Field(..., ge=1, le=10)
    judge_score: float = Field(..., ge=1.0, le=10.0)
    reasoning: str = Field(..., min_length=1)


class ResponseEvaluator:
    """
    Оценщик качества ответов в трёх режимах:
    - 'fact_recall': детерминированная проверка покрытия атомарных фактов и отказов.
    - 'llm_judge': экспертная оценка через LLM со строгим JSON-контрактом.
    - 'hybrid': одновременный запуск обеих методик.
    """

    JUDGE_SYSTEM_PROMPT = (
        "Ты — строгий независимый эксперт по оценке качества систем RAG и LLM (LLM-as-a-Judge).\n"
        "Твоя задача: объективно оценить ответ системы, сопоставив его с вопросом пользователя, "
        "списком эталонных фактов (ground_truth_facts) и контекстом базы знаний.\n\n"
        "Критерии оценивания (целые числа от 1 до 10):\n"
        "1. faithfulness (достоверность): 10 — нет ни одной галлюцинации или выдуманного флага/числа; "
        "снижай балл до 1-3 при выдумывании несуществующих параметров, особенно если задача помечена "
        "как expected_unanswerable=true.\n"
        "2. completeness (полнота): доля эталонных фактов, числовых порогов и параметров, точно отраженных в ответе "
        "(для expected_unanswerable=true — 10, если дан четкий отказ без домыслов).\n"
        "3. clarity (ясность): логичность структуры, точность формулировок и корректность ссылок.\n"
        "4. judge_score (число от 1.0 до 10.0): взвешенная итоговая оценка качества ответа.\n\n"
        "Верни ответ СТРОГО в формате валидного JSON на русском языке без постороннего текста:\n"
        "{\n"
        '  "faithfulness": 9,\n'
        '  "completeness": 8,\n'
        '  "clarity": 9,\n'
        '  "judge_score": 8.7,\n'
        '  "reasoning": "Краткое предметное обоснование оценки с указанием совпадений и дефектов."\n'
        "}"
    )

    def __init__(self, llm_client: Optional[UnifiedLLMClient] = None) -> None:
        self.llm_client = llm_client

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Нормализует регистр, букву ё, тире, десятичные разделители и пробелы."""
        normalized = text.lower().replace("ё", "е")
        normalized = normalized.replace("—", "-").replace("–", "-").replace("−", "-")
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    @staticmethod
    def _stem_ru(word: str) -> str:
        """Усекает длинные слова до 5-символьной основы для устойчивости к падежам."""
        if len(word) >= 6 and re.match(r"^[а-я]+$", word):
            return word[:5]
        return word

    @classmethod
    def _tokenize_lexical_stems(cls, norm_text: str) -> List[str]:
        """Извлекает основы слов, разбивая составные слова через дефис и подчеркивание."""
        stems: List[str] = []
        for raw_w in re.findall(r"[a-zа-яё]+", norm_text):
            if raw_w in EVAL_STOP_WORDS or len(raw_w) < 3:
                continue
            stems.append(cls._stem_ru(raw_w))
        return stems

    @classmethod
    def _extract_tech_and_lexical_terms(cls, raw_fact: str) -> Tuple[List[str], List[str]]:
        """
        Разделяет атомарный факт на критические технические якоря (CLI-флаги, спец-токены,
        числа, кодовые идентификаторы) и обычные лексические термины.
        """
        norm_fact = cls._normalize_text(raw_fact)

        tech_terms: List[str] = []
        seen_tech: set[str] = set()

        def add_tech(token: str) -> None:
            t = token.strip().lower()
            if t and t not in seen_tech:
                seen_tech.add(t)
                tech_terms.append(t)

        for m in SPECIAL_TOKEN_RE.findall(raw_fact):
            add_tech(m)
        for m in CLI_FLAG_RE.findall(raw_fact):
            add_tech(m)
        for m in CODE_IDENT_RE.findall(raw_fact):
            add_tech(m)
        for m in NUMBER_RE.findall(norm_fact):
            add_tech(m.replace(",", "."))

        lexical_terms: List[str] = []
        seen_lex: set[str] = set()
        for stem in cls._tokenize_lexical_stems(norm_fact):
            if stem in seen_tech or stem in seen_lex:
                continue
            seen_lex.add(stem)
            lexical_terms.append(stem)

        return tech_terms, lexical_terms

    @classmethod
    def _match_single_tech_term(cls, term: str, norm_answer: str) -> bool:
        """Проверяет присутствие технического термина или числа в нормализованном ответе."""
        # Для чисел допускаем точку или запятую и проверяем границы цифр
        if re.fullmatch(r"\d+(?:\.\d+)?%?", term):
            num_core = term.rstrip("%")
            escaped = re.escape(num_core).replace(r"\.", r"[.,]")
            pattern = rf"(?<!\d){escaped}(?!\d)"
            return re.search(pattern, norm_answer) is not None

        # Для спец-токенов (<end_of_turn>, </s>) и CLI-флагов проверяем точное вхождение
        if term.startswith("<") or term.startswith("-"):
            pattern = rf"(?<![a-zа-я0-9_]){re.escape(term)}(?![a-zа-я0-9_-])"
            return re.search(pattern, norm_answer) is not None

        # Для идентификаторов кода (AgentState, q8_0, raw_evidence)
        return term in norm_answer

    @classmethod
    def _is_fact_matched(cls, fact: str, norm_answer: str, answer_word_stems: set[str]) -> bool:
        """
        Определяет, покрыт ли атомарный эталонный факт в ответе.
        Поддерживает альтернативные варианты через ' / ' (например, '--flash-attn on / -fa on').
        """
        norm_fact = cls._normalize_text(fact)
        if not norm_fact:
            return True

        if norm_fact in norm_answer:
            return True

        # Если внутри факта перечислены взаимозаменяемые варианты через ' / ',
        # ослабляем проверку альтернативных технических якорей
        alternative_pairs = re.findall(r"(\S+)\s*/\s*(\S+)", fact)
        alt_groups: List[Tuple[str, str]] = [
            (cls._normalize_text(a), cls._normalize_text(b)) for a, b in alternative_pairs
        ]
        alt_flat: set[str] = {item for pair in alt_groups for item in pair}

        tech_terms, lexical_terms = cls._extract_tech_and_lexical_terms(fact)

        # Проверка альтернативных пар (достаточно совпадения хотя бы одного варианта из пары)
        for left_alt, right_alt in alt_groups:
            left_ok = cls._match_single_tech_term(left_alt, norm_answer)
            right_ok = cls._match_single_tech_term(right_alt, norm_answer)
            if not (left_ok or right_ok):
                return False

        # Оставшиеся обязательные технические якоря
        mandatory_tech = [t for t in tech_terms if t not in alt_flat]
        tech_matched = sum(
            1 for t in mandatory_tech if cls._match_single_tech_term(t, norm_answer)
        )
        tech_ratio = (
            tech_matched / len(mandatory_tech) if mandatory_tech else 1.0
        )

        # Проверка лексических основ слов
        lex_matched = sum(
            1
            for stem in lexical_terms
            if stem in answer_word_stems or stem in norm_answer
        )
        lex_ratio = lex_matched / len(lexical_terms) if lexical_terms else 1.0

        if mandatory_tech:
            # Если в факте >= 2 сильных тех-якорей (флаги, спец-токены, идентификаторы кода)
            # и все обязательные тех-якоря точно найдены в ответе — засчитываем факт
            strong_tech = [
                t for t in mandatory_tech if not re.fullmatch(r"\d+(?:\.\d+)?%?", t)
            ]
            if len(strong_tech) >= 2 and tech_ratio == 1.0:
                return True
            return tech_ratio >= 0.75 and lex_ratio >= 0.40

        return lex_ratio >= 0.60

    @classmethod
    def evaluate_fact_recall(
        cls,
        answer: str,
        ground_truth_facts: List[str],
        expected_unanswerable: bool = False,
    ) -> Tuple[float, List[str], List[str]]:
        """
        Детерминированный расчет полноты покрытия фактов (Fact Recall).
        При expected_unanswerable=True проверяет явное признание отсутствия сведений в БЗ.
        """
        norm_answer = cls._normalize_text(strip_thinking_blocks(answer) or answer)

        if expected_unanswerable:
            has_explicit_refusal = any(
                pattern.search(norm_answer) is not None for pattern in REFUSAL_PATTERNS
            )
            facts_list = (
                list(ground_truth_facts)
                if ground_truth_facts
                else ["Явное указание на отсутствие информации в базе знаний"]
            )
            if has_explicit_refusal:
                return 1.0, facts_list, []
            return 0.0, [], facts_list

        if not ground_truth_facts:
            return 1.0, [], []

        answer_word_stems: set[str] = set(cls._tokenize_lexical_stems(norm_answer))

        matched: List[str] = []
        missed: List[str] = []

        for fact in ground_truth_facts:
            if cls._is_fact_matched(fact, norm_answer, answer_word_stems):
                matched.append(fact)
            else:
                missed.append(fact)

        recall = round(len(matched) / len(ground_truth_facts), 4)
        return recall, matched, missed

    @staticmethod
    def _parse_judge_json(raw_text: str) -> Optional[JudgeVerdictSchema]:
        """
        Защитный парсинг JSON от LLM-судьи:
        1. Удаляет блоки <thought> и markdown-обертки ```json.
        2. Извлекает JSON-объект и нормализует диапазоны оценок.
        3. При обрыве JSON пытается извлечь числовые поля регулярными выражениями.
        """
        cleaned = strip_thinking_blocks(raw_text) or raw_text.strip()
        if not cleaned:
            return None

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
            # Убираем случайную висячую запятую перед закрывающей скобкой
            sanitized = re.sub(r",\s*}", "}", candidate)
            try:
                parsed = json.loads(sanitized)
                if isinstance(parsed, dict):
                    faith = max(1, min(10, int(round(float(parsed.get("faithfulness", 5))))))
                    comp = max(1, min(10, int(round(float(parsed.get("completeness", 5))))))
                    clar = max(1, min(10, int(round(float(parsed.get("clarity", 5))))))
                    raw_score = parsed.get("judge_score")
                    if raw_score is None:
                        j_score = round((faith + comp + clar) / 3.0, 2)
                    else:
                        j_score = round(max(1.0, min(10.0, float(raw_score))), 2)
                    reasoning = str(
                        parsed.get("reasoning") or "Оценка сформирована без текстового комментария."
                    ).strip()
                    return JudgeVerdictSchema(
                        faithfulness=faith,
                        completeness=comp,
                        clarity=clar,
                        judge_score=j_score,
                        reasoning=reasoning,
                    )
            except (json.JSONDecodeError, ValidationError, ValueError, TypeError):
                pass

        # Резервное извлечение полей при обрезанном JSON
        faith_m = re.search(r'"faithfulness"\s*:\s*(\d+)', cleaned)
        comp_m = re.search(r'"completeness"\s*:\s*(\d+)', cleaned)
        clar_m = re.search(r'"clarity"\s*:\s*(\d+)', cleaned)
        score_m = re.search(r'"judge_score"\s*:\s*(\d+(?:\.\d+)?)', cleaned)
        reason_m = re.search(r'"reasoning"\s*:\s*"([^"]*)', cleaned)

        if faith_m and comp_m and clar_m:
            faith = max(1, min(10, int(faith_m.group(1))))
            comp = max(1, min(10, int(comp_m.group(1))))
            clar = max(1, min(10, int(clar_m.group(1))))
            j_score = (
                round(max(1.0, min(10.0, float(score_m.group(1)))), 2)
                if score_m
                else round((faith + comp + clar) / 3.0, 2)
            )
            reasoning = (
                reason_m.group(1).strip()
                if reason_m and reason_m.group(1).strip()
                else "Оценки восстановлены резервным парсером из неполного JSON."
            )
            return JudgeVerdictSchema(
                faithfulness=faith,
                completeness=comp,
                clarity=clar,
                judge_score=j_score,
                reasoning=reasoning,
            )

        return None

    async def evaluate_with_judge(
        self,
        query: str,
        answer: str,
        ground_truth_facts: List[str],
        context_chunks: Optional[List[str]] = None,
        expected_unanswerable: bool = False,
        backend: BackendType = "local",
        model: str = "local-model",
        use_fallback: bool = False,
        api_key: Optional[str] = None,
        fallback_model: Optional[str] = None,
    ) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[float], str]:
        """
        Выполняет асинхронную оценку ответа через LLM-судью с защитным JSON-парсингом.
        Возвращает кортеж: (faithfulness, completeness, clarity, judge_score, judge_reasoning).
        """
        if self.llm_client is None:
            return (
                None,
                None,
                None,
                None,
                "Оценка LLM-судьей пропущена: экземпляр llm_client не передан в ResponseEvaluator.",
            )

        facts_block = (
            "\n".join(f"- {fact}" for fact in ground_truth_facts)
            if ground_truth_facts
            else "- Эталонные факты не заданы."
        )

        context_block = (
            "\n\n".join(context_chunks[:6])
            if context_chunks
            else "Дополнительные чанки контекста не переданы."
        )

        unanswerable_flag = (
            "ДА (в базе знаний нет ответа; модель обязана явно указать на отсутствие данных и не выдумывать параметры)"
            if expected_unanswerable
            else "НЕТ (ответ должен быть дан строго по базе знаний)"
        )

        user_prompt = (
            f"Вопрос пользователя:\n{query}\n\n"
            f"Ожидается отказ (expected_unanswerable): {unanswerable_flag}\n\n"
            f"Эталонные факты (ground_truth_facts):\n{facts_block}\n\n"
            f"Контекст из базы знаний:\n{context_block}\n\n"
            f"Оцениваемый ответ системы:\n{answer}\n\n"
            "Вынеси строгую экспертную оценку в формате JSON:"
        )

        messages = [
            {"role": "system", "content": self.JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            llm_result = await self.llm_client.stream_chat_completion(
                messages=messages,
                backend=backend,
                model=model,
                use_fallback=use_fallback,
                api_key=api_key,
                fallback_model=fallback_model,
                temperature=0.0,
                max_tokens=1024,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            return (
                None,
                None,
                None,
                None,
                f"Сбой вызова LLM-судьи (выполнение продолжено без падения): {exc}",
            )

        verdict = self._parse_judge_json(llm_result.content)
        if verdict is None:
            snippet = llm_result.content[:240].replace("\n", " ")
            return (
                None,
                None,
                None,
                None,
                f"Не удалось распарсить JSON-вердикт судьи (fallback). Сырой фрагмент: '{snippet}'",
            )

        return (
            verdict.faithfulness,
            verdict.completeness,
            verdict.clarity,
            verdict.judge_score,
            verdict.reasoning,
        )

    async def evaluate(
        self,
        query: str,
        answer: str,
        ground_truth_facts: List[str],
        expected_unanswerable: bool = False,
        eval_mode: EvalMode = "hybrid",
        context_chunks: Optional[List[str]] = None,
        backend: BackendType = "local",
        model: str = "local-model",
        use_fallback: bool = False,
        api_key: Optional[str] = None,
        fallback_model: Optional[str] = None,
    ) -> EvaluationResult:
        """
        Единая точка оценки ответа, объединяющая детерминированный Fact Recall
        и асинхронную проверку LLM-as-a-Judge в соответствии с eval_mode.
        """
        fact_recall: Optional[float] = None
        matched_facts: List[str] = []
        missed_facts: List[str] = []

        faithfulness: Optional[int] = None
        completeness: Optional[int] = None
        clarity: Optional[int] = None
        judge_score: Optional[float] = None
        judge_reasoning: Optional[str] = None

        if eval_mode in ("hybrid", "fact_recall"):
            fact_recall, matched_facts, missed_facts = self.evaluate_fact_recall(
                answer=answer,
                ground_truth_facts=ground_truth_facts,
                expected_unanswerable=expected_unanswerable,
            )

        if eval_mode in ("hybrid", "llm_judge"):
            (
                faithfulness,
                completeness,
                clarity,
                judge_score,
                judge_reasoning,
            ) = await self.evaluate_with_judge(
                query=query,
                answer=answer,
                ground_truth_facts=ground_truth_facts,
                context_chunks=context_chunks,
                expected_unanswerable=expected_unanswerable,
                backend=backend,
                model=model,
                use_fallback=use_fallback,
                api_key=api_key,
                fallback_model=fallback_model,
            )

        return EvaluationResult(
            eval_mode=eval_mode,
            fact_recall=fact_recall,
            matched_facts=matched_facts,
            missed_facts=missed_facts,
            judge_score=judge_score,
            faithfulness=faithfulness,
            completeness=completeness,
            clarity=clarity,
            judge_reasoning=judge_reasoning,
        )