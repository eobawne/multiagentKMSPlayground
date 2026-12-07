#!/usr/bin/env python3
"""Генерация 4 графиков (PNG, 300 DPI) и сводных таблиц (Markdown + CSV)
из JSON-отчётов бенчмарков в каталоге results/."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from decimal import Decimal, ROUND_HALF_UP

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8

# Основная симметричная матрица: 128 прогонов (4 профиля × 8 задач × 2 домена × 2 контура)
MAIN_RUN_SPECS: List[Tuple[str, str, str]] = [
    ("bench_20261129_195246_95e9ff.json", "LLM", "ЛК"),
    ("bench_20261129_202813_074719.json", "LLM", "ОК"),
    ("bench_20261129_110956_e44686.json", "ТРВ", "ЛК"),
    ("bench_20261129_104728_dacff2.json", "ТРВ", "ОК"),
    ("bench_20261129_124040_7f7876.json", "ТРВ", "ОК"),
]

# Опциональные исторические прогоны для абляционного сравнения (загружаются при наличии)
ABLATION_RUN_SPECS: List[Tuple[str, str]] = [
    ("bench_20261127_115801_834b09.json", "LLM · ЛК (4 файла, Self-Judge)"),
    ("bench_20261127_100619_de0ea3.json", "LLM · ЛК (4 файла, Self-Judge, ранний)"),
    ("bench_20261115_225533_d1c9a6.json", "LLM · ЛК (4 файла, API-судья)"),
    ("bench_20261122_235336_*.json", "LLM · ОК gemini-3.5-flash-lite (4 файла, 2 iter)"),
    ("bench_20261115_233554_*.json", "LLM · ОК gemma-4-31b-it (до оптимизаций)"),
]

PROFILE_ORDER = ["ОАР", "МАР-Н", "МАР-С (0)", "МАР-С (3)"]
DOMAIN_ORDER = ["LLM", "ТРВ"]
CONTOUR_ORDER = ["ЛК", "ОК"]
CATEGORY_ORDER = ["multi_hop", "hallucination_trap", "high_detail", "simple_factual"]

CATEGORY_LABELS = {
    "multi_hop": "Многошаговый\nсинтез",
    "hallucination_trap": "Провокация\nвымысла",
    "high_detail": "Высокая\nдетализация",
    "simple_factual": "Простые\nфакты",
}

CATEGORY_LABELS_INLINE = {
    "multi_hop": "Многошаговый синтез",
    "hallucination_trap": "Провокация вымысла",
    "high_detail": "Высокая детализация",
    "simple_factual": "Простые факты",
}

PROFILE_COLORS = {
    "ОАР": "#64748B",
    "МАР-Н": "#E67E22",
    "МАР-С (0)": "#2E86C1",
    "МАР-С (3)": "#1E8449",
}

ROLE_COLORS = {
    "researcher": ("#5B8FF9", "Исследователь"),
    "curator": ("#5AD8A6", "Куратор"),
    "editor": ("#F6BD16", "Редактор / Генерация ОАР"),
    "critic_work": ("#E86452", "Критик (рабочий)"),
    "critic_diag": ("#F4A698", "Критик (диагностический)"),
    "overhead": ("#BDC3C7", "BM25, оркестрация и паузы retry"),
}

def rhu(val: float, digits: int = 2) -> float:
    """Стандартное математическое округление (half up)."""
    q = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    return float(Decimal(f"{val:.10f}").quantize(q, rounding=ROUND_HALF_UP))

def extract_records(payload: Any) -> List[Dict[str, Any]]:
    """Извлекает список прогонов из JSON независимо от имени корневого поля."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict) and "task_id" in r]
    if isinstance(payload, dict):
        for key in ("results", "runs", "records", "items", "entries"):
            val = payload.get(key)
            if isinstance(val, list) and val and isinstance(val[0], dict):
                return val
        for val in payload.values():
            if isinstance(val, list) and val and isinstance(val[0], dict) and "task_id" in val[0]:
                return val
    return []


def classify_profile(rec: Dict[str, Any]) -> str:
    """Нормализует имя профиля к единым обозначениям тезауруса."""
    mode = str(rec.get("mode", "")).lower()
    memory_mode = str(rec.get("memory_mode", "")).lower()
    max_iter = int(rec.get("max_iterations", 0) or 0)
    pname = str(rec.get("profile_name", "")).lower()

    if mode == "single" or "baseline" in pname or "single" in pname:
        return "ОАР"
    if memory_mode == "raw" or "raw" in pname:
        return "МАР-Н"
    if max_iter == 0 or "0 iter" in pname:
        return "МАР-С (0)"
    if max_iter == 2 or "2 iter" in pname:
        return "МАР-С (2)"
    return "МАР-С (3)"


def parse_record(rec: Dict[str, Any], domain: str, contour: str, source_file: str) -> Dict[str, Any]:
    """Приводит запись одного прогона к плоскому словарю с очищенными метриками."""
    metrics = rec.get("metrics") or {}
    evaluation = rec.get("evaluation") or {}
    steps = metrics.get("step_durations_s") or {}

    wall = float(metrics.get("wall_clock_time_s") or 0.0)
    researcher_t = float(steps.get("researcher") or 0.0)
    curator_t = float(steps.get("curator") or 0.0)
    editor_t = float(steps.get("single_agent_llm") or 0.0) + sum(
        float(v or 0.0) for k, v in steps.items() if k.startswith("editor_iter_")
    )
    critic_work_t = sum(
        float(v or 0.0) for k, v in steps.items() if k.startswith("critic_iter_")
    )
    critic_diag_t = float(steps.get("critic_eval") or 0.0)
    bm25_t = float(steps.get("bm25_search") or 0.0)

    known_sum = researcher_t + curator_t + editor_t + critic_work_t + critic_diag_t + bm25_t
    overhead_t = bm25_t + max(0.0, wall - known_sum)

    has_diag_critic = "critic_eval" in steps and critic_diag_t > 0.0
    clean_wall = max(0.0, wall - critic_diag_t) if has_diag_critic else wall

    calls_total = int(metrics.get("llm_calls_count") or 0)
    calls_clean = max(1, calls_total - 1) if has_diag_critic else calls_total

    raw_recall = evaluation.get("fact_recall")
    if raw_recall is not None:
        recall_pct = float(raw_recall) * 100.0 if float(raw_recall) <= 1.0 else float(raw_recall)
    else:
        recall_pct = None

    return {
        "source_file": source_file,
        "domain": domain,
        "contour": contour,
        "profile": classify_profile(rec),
        "task_id": rec.get("task_id", ""),
        "category": rec.get("task_category", "unknown"),
        "status": rec.get("status", ""),
        "wall_s": wall,
        "clean_wall_s": clean_wall,
        "researcher_s": researcher_t,
        "curator_s": curator_t,
        "editor_s": editor_t,
        "critic_work_s": critic_work_t,
        "critic_diag_s": critic_diag_t,
        "overhead_s": overhead_t,
        "calls_total": calls_total,
        "calls_clean": calls_clean,
        "prompt_tokens": int(metrics.get("total_prompt_tokens") or 0),
        "completion_tokens": int(metrics.get("total_completion_tokens") or 0),
        "total_tokens": int(metrics.get("total_tokens") or 0),
        "revisions": int(metrics.get("revision_count") or 0),
        "critic_score": (
            float(metrics["critic_score"]) if metrics.get("critic_score") is not None else None
        ),
        "recall_pct": recall_pct,
        "judge_score": (
            float(evaluation["judge_score"]) if evaluation.get("judge_score") is not None else None
        ),
        "faithfulness": (
            float(evaluation["faithfulness"]) if evaluation.get("faithfulness") is not None else None
        ),
        "completeness": (
            float(evaluation["completeness"]) if evaluation.get("completeness") is not None else None
        ),
        "clarity": (
            float(evaluation["clarity"]) if evaluation.get("clarity") is not None else None
        ),
    }


def safe_mean(values: List[Optional[float]]) -> float:
    clean = [v for v in values if v is not None]
    return statistics.mean(clean) if clean else 0.0


def safe_median(values: List[Optional[float]]) -> float:
    clean = [v for v in values if v is not None]
    return statistics.median(clean) if clean else 0.0


def load_main_dataset(results_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    missing: List[str] = []

    for filename, domain, contour in MAIN_RUN_SPECS:
        fpath = results_dir / filename
        if not fpath.exists():
            missing.append(filename)
            continue
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        for rec in extract_records(payload):
            rows.append(parse_record(rec, domain=domain, contour=contour, source_file=filename))

    if missing:
        print("[WARN] Не найдены файлы основной матрицы:", ", ".join(missing))
    return rows


def load_ablation_dataset(results_dir: Path) -> List[Tuple[str, List[Dict[str, Any]]]]:
    found: List[Tuple[str, List[Dict[str, Any]]]] = []
    for pattern, label in ABLATION_RUN_SPECS:
        matches = sorted(results_dir.glob(pattern))
        if not matches:
            continue
        fpath = matches[-1]
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        recs = [
            parse_record(r, domain="Абляция", contour=label, source_file=fpath.name)
            for r in extract_records(payload)
        ]
        if recs:
            found.append((label, recs))
    return found


def aggregate_group(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    completed = sum(1 for r in items if r["status"] == "completed")
    return {
        "n_total": len(items),
        "n_ok": completed,
        "avg_wall_s": safe_mean([r["wall_s"] for r in items]),
        "med_wall_s": safe_median([r["wall_s"] for r in items]),
        "avg_clean_wall_s": safe_mean([r["clean_wall_s"] for r in items]),
        "med_clean_wall_s": safe_median([r["clean_wall_s"] for r in items]),
        "researcher_s": safe_mean([r["researcher_s"] for r in items]),
        "curator_s": safe_mean([r["curator_s"] for r in items]),
        "editor_s": safe_mean([r["editor_s"] for r in items]),
        "critic_work_s": safe_mean([r["critic_work_s"] for r in items]),
        "critic_diag_s": safe_mean([r["critic_diag_s"] for r in items]),
        "overhead_s": safe_mean([r["overhead_s"] for r in items]),
        "calls_total": sum(r["calls_total"] for r in items),
        "calls_clean": sum(r["calls_clean"] for r in items),
        "prompt_tokens": sum(r["prompt_tokens"] for r in items),
        "completion_tokens": sum(r["completion_tokens"] for r in items),
        "total_tokens": sum(r["total_tokens"] for r in items),
        "avg_revisions": safe_mean([float(r["revisions"]) for r in items]),
        "avg_recall_pct": safe_mean([r["recall_pct"] for r in items]),
        "avg_critic": safe_mean([r["critic_score"] for r in items]),
        "avg_judge": safe_mean([r["judge_score"] for r in items]),
        "avg_faithfulness": safe_mean([r["faithfulness"] for r in items]),
        "avg_completeness": safe_mean([r["completeness"] for r in items]),
        "avg_clarity": safe_mean([r["clarity"] for r in items]),
    }


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def md_table(headers: List[str], rows: List[List[str]], alignments: Optional[List[str]] = None) -> str:
    if alignments is None:
        alignments = [":---"] + [":---:"] * (len(headers) - 1)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def generate_tables(
    rows: List[Dict[str, Any]],
    ablation_sets: List[Tuple[str, List[Dict[str, Any]]]],
    out_dir: Path,
) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["domain"], r["contour"], r["profile"])].append(r)

    summary_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    t1_csv_rows: List[Dict[str, Any]] = []
    t1_md_rows: List[List[str]] = []

    t2_csv_rows: List[Dict[str, Any]] = []
    t2_md_rows: List[List[str]] = []

    for domain in DOMAIN_ORDER:
        for contour in CONTOUR_ORDER:
            for profile in PROFILE_ORDER:
                items = grouped.get((domain, contour, profile), [])
                if not items:
                    continue
                agg = aggregate_group(items)
                summary_map[(domain, contour, profile)] = agg

                t1_csv_rows.append(
                    {
                        "Домен": domain,
                        "Контур": contour,
                        "Профиль": profile,
                        "Успешно": f"{agg['n_ok']}/{agg['n_total']}",
                        "Среднее время (с)": rhu(agg["avg_wall_s"], 2),
                        "Очищенное время (с)": rhu(agg["avg_clean_wall_s"], 2),
                        "Медиана времени (с)": rhu(agg["med_wall_s"], 2),
                        "Вызовы (всего)": agg["calls_total"],
                        "Вызовы (чистые)": agg["calls_clean"],
                        "Входные токены": agg["prompt_tokens"],
                        "Выходные токены": agg["completion_tokens"],
                        "Всего токенов": agg["total_tokens"],
                        "Исправления": rhu(agg["avg_revisions"], 2),
                        "ПО-фактов (%)": rhu(agg["avg_recall_pct"], 1),
                        "ОУ-критика": rhu(agg["avg_critic"], 2),
                        "ЭО-судьи": rhu(agg["avg_judge"], 2),
                        "Достоверность": rhu(agg["avg_faithfulness"], 2),
                        "Полнота": rhu(agg["avg_completeness"], 2),
                        "Ясность": rhu(agg["avg_clarity"], 2),
                    }
                )
                t1_md_rows.append(
                    [
                        domain,
                        contour,
                        profile,
                        f"{rhu(agg['avg_wall_s']):.2f}",
                        f"{rhu(agg['avg_clean_wall_s']):.2f}",
                        f"{rhu(agg['med_wall_s']):.2f}",
                        f"{agg['calls_total']} ({agg['calls_clean']})",
                        f"{agg['prompt_tokens']:,} / {agg['completion_tokens']:,}".replace(",", " "),
                        f"{agg['total_tokens']:,}".replace(",", " "),
                        f"{rhu(agg['avg_revisions']):.2f}",
                        f"{rhu(agg['avg_recall_pct']):.1f}%",
                        f"{rhu(agg['avg_critic']):.2f}",
                        f"{rhu(agg['avg_judge']):.2f}",
                    ]
                )

                t2_csv_rows.append(
                    {
                        "Домен": domain,
                        "Контур": contour,
                        "Профиль": profile,
                        "Исследователь (с)": rhu(agg["researcher_s"], 2),
                        "Куратор (с)": rhu(agg["curator_s"], 2),
                        "Редактор / ОАР (с)": rhu(agg["editor_s"], 2),
                        "Критик рабочий (с)": rhu(agg["critic_work_s"], 2),
                        "Критик диагн. (с)": rhu(agg["critic_diag_s"], 2),
                        "BM25 и накладные (с)": rhu(agg["overhead_s"], 2),
                        "Итого (с)": rhu(agg["avg_wall_s"], 2),
                        "Без диагн. Критика (с)": rhu(agg["avg_clean_wall_s"], 2),
                    }
                )
                t2_md_rows.append(
                    [
                        domain,
                        contour,
                        profile,
                        f"{agg['researcher_s']:.2f}",
                        f"{agg['curator_s']:.2f}",
                        f"{agg['editor_s']:.2f}",
                        f"{agg['critic_work_s']:.2f}",
                        f"{agg['critic_diag_s']:.2f}",
                        f"{agg['overhead_s']:.2f}",
                        f"{agg['avg_wall_s']:.2f}",
                        f"{agg['avg_clean_wall_s']:.2f}",
                    ]
                )

    write_csv(out_dir / "table1_main_summary.csv", list(t1_csv_rows[0].keys()), t1_csv_rows)
    write_csv(out_dir / "table2_latency_by_role.csv", list(t2_csv_rows[0].keys()), t2_csv_rows)

    # Таблица 3: Качество по классам задач
    cat_grouped: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cat_grouped[(r["domain"], r["contour"], r["category"], r["profile"])].append(r)

    t3_csv_rows: List[Dict[str, Any]] = []
    t3_md_rows: List[List[str]] = []
    for domain in DOMAIN_ORDER:
        for contour in CONTOUR_ORDER:
            for cat in CATEGORY_ORDER:
                row_csv: Dict[str, Any] = {
                    "Домен": domain,
                    "Контур": contour,
                    "Класс задач": CATEGORY_LABELS_INLINE[cat],
                }
                row_md = [domain, contour, CATEGORY_LABELS_INLINE[cat]]
                for profile in PROFILE_ORDER:
                    items = cat_grouped.get((domain, contour, cat, profile), [])
                    if items:
                        j_avg = safe_mean([x["judge_score"] for x in items])
                        r_avg = safe_mean([x["recall_pct"] for x in items])
                        row_csv[f"{profile} ЭО-судьи"] = rhu(j_avg, 2)
                        row_csv[f"{profile} ПО-фактов (%)"] = rhu(r_avg, 1)
                        row_md.append(f"{j_avg:.2f} / {r_avg:.0f}%")
                    else:
                        row_csv[f"{profile} ЭО-судьи"] = ""
                        row_csv[f"{profile} ПО-фактов (%)"] = ""
                        row_md.append("—")
                t3_csv_rows.append(row_csv)
                t3_md_rows.append(row_md)

    write_csv(out_dir / "table3_quality_by_category.csv", list(t3_csv_rows[0].keys()), t3_csv_rows)

    # Таблица 4: Исторические / абляционные прогоны (если файлы есть в results/)
    t4_csv_rows: List[Dict[str, Any]] = []
    t4_md_rows: List[List[str]] = []
    for label, recs in ablation_sets:
        by_prof: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_prof[r["profile"]].append(r)
        ablation_profile_order = ["ОАР", "МАР-Н", "МАР-С (0)", "МАР-С (2)", "МАР-С (3)"]
        for profile in ablation_profile_order:
            items = by_prof.get(profile, [])
            if not items:
                continue
            agg = aggregate_group(items)
            t4_csv_rows.append(
                {
                    "Серия": label,
                    "Профиль": profile,
                    "Среднее время (с)": rhu(agg["avg_wall_s"], 2),
                    "Очищенное время (с)": rhu(agg["avg_clean_wall_s"], 2),
                    "Вызовы": agg["calls_total"],
                    "Всего токенов": agg["total_tokens"],
                    "Исправления": rhu(agg["avg_revisions"], 2),
                    "ПО-фактов (%)": rhu(agg["avg_recall_pct"], 1),
                    "ОУ-критика": rhu(agg["avg_critic"], 2),
                    "ЭО-судьи": rhu(agg["avg_judge"], 2),
                }
            )
            t4_md_rows.append(
                [
                    label,
                    profile,
                    f"{rhu(agg['avg_wall_s']):.2f}",
                    f"{rhu(agg['avg_clean_wall_s']):.2f}",
                    str(agg["calls_total"]),
                    f"{agg['total_tokens']:,}".replace(",", " "),
                    f"{rhu(agg['avg_revisions']):.2f}",
                    f"{rhu(agg['avg_recall_pct']):.1f}%",
                    f"{rhu(agg['avg_critic']):.2f}",
                    f"{rhu(agg['avg_judge']):.2f}",
                ]
            )

    if t4_csv_rows:
        write_csv(out_dir / "table4_ablation.csv", list(t4_csv_rows[0].keys()), t4_csv_rows)

    # Единый Markdown-файл со всеми таблицами для быстрой вставки в отчёт
    md_sections = [
        "# Сводные таблицы результатов экспериментов (128 прогонов основной матрицы)",
        "",
        "## Таблица 1. Сводка метрик (с полным, очищенным и медианным временем отклика)",
        "",
        md_table(
            [
                "Домен", "Контур", "Профиль", "Время (с)", "Очищ. время (с)",
                "Медиана (с)", "Вызовы (чист.)", "Токены (In / Out)",
                "Токены (Всего)", "Правки", "ПО-фактов", "ОУ-критика", "ЭО-судьи",
            ],
            t1_md_rows,
        ),
        "",
        "## Таблица 2. Структура среднего времени отклика по ролям агентов (с)",
        "",
        md_table(
            [
                "Домен", "Контур", "Профиль", "Исследователь", "Куратор",
                "Редактор / ОАР", "Критик (раб.)", "Критик (диагн.)",
                "BM25 и накл.", "Итого", "Без диагн. Критика",
            ],
            t2_md_rows,
        ),
        "",
        "## Таблица 3. Качество по классам задач (ЭО-судьи / ПО-фактов)",
        "",
        md_table(
            ["Домен", "Контур", "Класс задач"] + PROFILE_ORDER,
            t3_md_rows,
        ),
    ]

    if t4_md_rows:
        md_sections.extend(
            [
                "",
                "## Таблица 4. Исторические и абляционные серии",
                "",
                md_table(
                    [
                        "Серия", "Профиль", "Время (с)", "Очищ. время (с)",
                        "Вызовы", "Всего токенов", "Правки", "ПО-фактов",
                        "ОУ-критика", "ЭО-судьи",
                    ],
                    t4_md_rows,
                ),
            ]
        )

    (out_dir / "tables_summary.md").write_text("\n".join(md_sections) + "\n", encoding="utf-8")
    return summary_map


def plot_fig1_pareto(
    summary_map: Dict[Tuple[str, str, str], Dict[str, Any]], out_dir: Path
) -> None:
    """График 1: Диаграмма Парето «Время отклика — качество (ЭО-судьи)» раздельно для ЛК и ОК."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), sharey=True)
    domain_markers = {"LLM": "o", "ТРВ": "s"}
    domain_styles = {"LLM": ("--", "#2C3E50"), "ТРВ": ("-.", "#7F8C8D")}

    label_offsets = {
        # Локальный контур
        ("ЛК", "LLM", "ОАР"): (10, -18),
        ("ЛК", "ТРВ", "ОАР"): (10, -14),
        ("ЛК", "LLM", "МАР-Н"): (10, 8),
        ("ЛК", "ТРВ", "МАР-Н"): (-25, -30),
        ("ЛК", "LLM", "МАР-С (0)"): (-30, -28),
        ("ЛК", "LLM", "МАР-С (3)"): (-58, 12),
        ("ЛК", "ТРВ", "МАР-С (0)"): (-58, 18),
        ("ЛК", "ТРВ", "МАР-С (3)"): (-64, -30),
        # Облачный контур
        ("ОК", "LLM", "ОАР"): (10, -10),
        ("ОК", "LLM", "МАР-Н"): (-88, 10),
        ("ОК", "ТРВ", "МАР-Н"): (-88, -32),
        ("ОК", "LLM", "МАР-С (0)"): (-62, 26),
        ("ОК", "LLM", "МАР-С (3)"): (14, 18),
        ("ОК", "ТРВ", "МАР-С (0)"): (8, -32),
        ("ОК", "ТРВ", "ОАР"): (-24, 16),
        ("ОК", "ТРВ", "МАР-С (3)"): (-66, 16),
    }

    for ax, contour, title, xlim in zip(
        axes,
        CONTOUR_ORDER,
        ["Локальный контур (ЛК · Gemma4-12B)", "Облачный контур (ОК · gemini-3.5-flash-lite)"],
        [(16.5, 51.0), (1.3, 13.7)],
    ):
        for domain in DOMAIN_ORDER:
            dom_pts: List[Tuple[float, float]] = []
            for profile in PROFILE_ORDER:
                agg = summary_map.get((domain, contour, profile))
                if not agg:
                    continue
                x_full = agg["avg_wall_s"]
                x_clean = agg["avg_clean_wall_s"]
                y_val = agg["avg_judge"]
                tok_k = agg["total_tokens"] / 1000.0
                color = PROFILE_COLORS[profile]
                marker = domain_markers[domain]
                size = 70 + tok_k * 3.0

                ax.scatter(
                    x_full,
                    y_val,
                    s=size,
                    c=color,
                    marker=marker,
                    edgecolors="#222222",
                    linewidths=0.9,
                    alpha=0.92,
                    zorder=4,
                )
                dom_pts.append((x_full, y_val))

                if x_full - x_clean > 0.35:
                    ax.plot(
                        [x_clean, x_full],
                        [y_val, y_val],
                        linestyle=":",
                        color=color,
                        linewidth=1.2,
                        alpha=0.75,
                        zorder=2,
                    )
                    ax.scatter(
                        x_clean,
                        y_val,
                        s=size * 0.62,
                        facecolors="white",
                        edgecolors=color,
                        marker=marker,
                        linewidths=1.4,
                        zorder=3,
                    )

                dx, dy = label_offsets.get((contour, domain, profile), (8, 8))
                use_arrow = abs(dx) > 35 or abs(dy) > 20
                ax.annotate(
                    f"{profile} ({domain})\n{tok_k:.1f}k ток.",
                    (x_full, y_val),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.6,
                    color="#222222",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#DDDDDD", lw=0.5, alpha=0.88),
                    arrowprops=(
                        dict(arrowstyle="-", color="#888888", lw=0.7, shrinkA=0, shrinkB=6)
                        if use_arrow
                        else None
                    ),
                    zorder=5,
                )

            # Отдельный фронт Парето для каждого домена
            sorted_pts = sorted(dom_pts, key=lambda p: (p[0], -p[1]))
            frontier: List[Tuple[float, float]] = []
            best_y = -1.0
            for px, py in sorted_pts:
                if py > best_y + 1e-6:
                    frontier.append((px, py))
                    best_y = py
            if len(frontier) >= 2:
                ls, lc = domain_styles[domain]
                ax.plot(
                    [p[0] for p in frontier],
                    [p[1] for p in frontier],
                    linestyle=ls,
                    color=lc,
                    linewidth=1.35,
                    alpha=0.78,
                    zorder=1,
                )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Среднее время отклика на задачу, с (меньше — лучше)", fontsize=9.5)
        ax.set_xlim(*xlim)
        ax.set_ylim(9.34, 10.11)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Экспертная оценка судьи (ЭО-судьи, 1–10)", fontsize=10)

    legend_handles = [
        mpatches.Patch(color=PROFILE_COLORS[p], label=p) for p in PROFILE_ORDER
    ] + [
        mlines.Line2D([], [], color="#333333", marker="o", linestyle="None", markersize=7, label="Домен LLM"),
        mlines.Line2D([], [], color="#333333", marker="s", linestyle="None", markersize=7, label="Домен ТРВ"),
        mlines.Line2D([], [], color="#2C3E50", linestyle="--", linewidth=1.35, label="Фронт Парето (LLM)"),
        mlines.Line2D([], [], color="#7F8C8D", linestyle="-.", linewidth=1.35, label="Фронт Парето (ТРВ)"),
        mlines.Line2D(
            [], [], color="#555555", marker="o", markerfacecolor="white",
            linestyle=":", markersize=7, label="Очищенное время (без диагн. Критика)"
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        fontsize=8.3,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.suptitle(
        "Диаграмма Парето: время отклика и расход токенов (размер маркера) против качества",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    fig.savefig(out_dir / "fig1_pareto_cost_quality.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_tokens(
    summary_map: Dict[Tuple[str, str, str], Dict[str, Any]], out_dir: Path
) -> None:
    """График 2: Расход входных и выходных токенов (МАР-С против МАР-Н и ОАР) в 2 доменах и 2 контурах."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharey=True)

    for r_idx, domain in enumerate(DOMAIN_ORDER):
        for c_idx, contour in enumerate(CONTOUR_ORDER):
            ax = axes[r_idx][c_idx]
            x_pos = list(range(len(PROFILE_ORDER)))
            prompt_k: List[float] = []
            comp_k: List[float] = []
            totals_k: List[float] = []

            for p in PROFILE_ORDER:
                agg = summary_map.get((domain, contour, p))
                pk = (agg["prompt_tokens"] / 1000.0) if agg else 0.0
                ck = (agg["completion_tokens"] / 1000.0) if agg else 0.0
                prompt_k.append(pk)
                comp_k.append(ck)
                totals_k.append(pk + ck)

            bar_colors = [PROFILE_COLORS[p] for p in PROFILE_ORDER]
            ax.bar(
                x_pos,
                prompt_k,
                width=0.58,
                color=bar_colors,
                alpha=0.88,
                edgecolor="#222222",
                linewidth=0.7,
                label="Входные токены (Prompt)",
            )
            ax.bar(
                x_pos,
                comp_k,
                bottom=prompt_k,
                width=0.58,
                color=bar_colors,
                alpha=0.40,
                hatch="///",
                edgecolor="#222222",
                linewidth=0.7,
                label="Выходные токены (Completion)",
            )

            for idx, (tot, ck) in enumerate(zip(totals_k, comp_k)):
                if tot > 0:
                    ax.text(
                        idx,
                        tot + 1.0,
                        f"{tot:.1f}k\n(out {ck:.1f}k)",
                        ha="center",
                        va="bottom",
                        fontsize=8.2,
                        fontweight="bold" if PROFILE_ORDER[idx] == "МАР-С (3)" else "normal",
                    )

            # Расчёт экономии МАР-С (3) относительно МАР-Н
            agg_raw = summary_map.get((domain, contour, "МАР-Н"))
            agg_cur = summary_map.get((domain, contour, "МАР-С (3)"))
            subtitle = f"Домен {domain} · {contour}"
            if agg_raw and agg_cur and agg_raw["total_tokens"] > 0:
                delta_pct = (agg_cur["total_tokens"] - agg_raw["total_tokens"]) / agg_raw["total_tokens"] * 100.0
                sign = "+" if delta_pct > 0 else ""
                subtitle += f"  |  МАР-С (3) vs МАР-Н: {sign}{delta_pct:.1f}%"

            ax.set_title(subtitle, fontsize=10.2, fontweight="bold", pad=8)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(PROFILE_ORDER, fontsize=9)
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax.set_ylim(0, 68)
            if c_idx == 0:
                ax.set_ylabel("Суммарный расход за 8 задач, тыс. токенов", fontsize=9.2)

    handles = [
        mpatches.Patch(facecolor="#5D6D7E", edgecolor="#222222", alpha=0.88, label="Входные токены (Prompt)"),
        mpatches.Patch(
            facecolor="#5D6D7E", edgecolor="#222222", alpha=0.40, hatch="///",
            label="Выходные токены (Completion)"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9.2, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Расход токенов по профилям (с учётом контрольного вызова Критика в ОАР и МАР-С (0))",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out_dir / "fig2_tokens_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_latency_by_role(
    summary_map: Dict[Tuple[str, str, str], Dict[str, Any]], out_dir: Path
) -> None:
    """График 3: Структура среднего времени отклика по ролям агентов (столбчатая диаграмма с накоплением)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))
    role_keys = ["researcher", "curator", "editor", "critic_work", "critic_diag", "overhead"]

    for r_idx, domain in enumerate(DOMAIN_ORDER):
        for c_idx, contour in enumerate(CONTOUR_ORDER):
            ax = axes[r_idx][c_idx]
            x_pos = list(range(len(PROFILE_ORDER)))
            bottoms = [0.0] * len(PROFILE_ORDER)

            for rk in role_keys:
                vals = []
                for p in PROFILE_ORDER:
                    agg = summary_map.get((domain, contour, p))
                    vals.append(agg[f"{rk}_s"] if agg else 0.0)
                color, label = ROLE_COLORS[rk]
                hatch = "///" if rk == "critic_diag" else None
                ax.bar(
                    x_pos,
                    vals,
                    bottom=bottoms,
                    width=0.56,
                    color=color,
                    hatch=hatch,
                    edgecolor="#333333",
                    linewidth=0.6,
                    label=label,
                )
                bottoms = [b + v for b, v in zip(bottoms, vals)]

            max_h = max(bottoms) if bottoms else 10.0
            for idx, p in enumerate(PROFILE_ORDER):
                agg = summary_map.get((domain, contour, p))
                if not agg:
                    continue
                tot = agg["avg_wall_s"]
                clean = agg["avg_clean_wall_s"]
                txt = f"{tot:.1f} с"
                if tot - clean > 0.35:
                    txt += f"\n(чист. {clean:.1f} с)"
                ax.text(
                    idx,
                    tot + max_h * 0.025,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )

            ax.set_title(f"Домен {domain} · {contour}", fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(PROFILE_ORDER, fontsize=9)
            ax.set_ylim(0, max_h * 1.24)
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)
            if c_idx == 0:
                ax.set_ylabel("Среднее время на задачу, с", fontsize=9.5)

    handles = [
        mpatches.Patch(
            facecolor=ROLE_COLORS[rk][0],
            edgecolor="#333333",
            hatch="///" if rk == "critic_diag" else None,
            label=ROLE_COLORS[rk][1],
        )
        for rk in role_keys
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        "Структура времени отклика по ролям агентов (выделен диагностический вызов Критика)",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.savefig(out_dir / "fig3_latency_by_role.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_quality_by_category(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    """График 4: Сравнение ЭО-судьи по четырём классам тестовых задач."""
    cat_grouped: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cat_grouped[(r["domain"], r["contour"], r["category"], r["profile"])].append(r)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), sharey=True)
    bar_width = 0.19

    for r_idx, domain in enumerate(DOMAIN_ORDER):
        for c_idx, contour in enumerate(CONTOUR_ORDER):
            ax = axes[r_idx][c_idx]
            x_base = list(range(len(CATEGORY_ORDER)))

            for p_idx, profile in enumerate(PROFILE_ORDER):
                offsets = [x + (p_idx - 1.5) * bar_width for x in x_base]
                scores: List[float] = []
                for cat in CATEGORY_ORDER:
                    items = cat_grouped.get((domain, contour, cat, profile), [])
                    scores.append(safe_mean([it["judge_score"] for it in items]) if items else 0.0)

                bars = ax.bar(
                    offsets,
                    scores,
                    width=bar_width * 0.92,
                    color=PROFILE_COLORS[profile],
                    edgecolor="#222222",
                    linewidth=0.6,
                    label=profile,
                )
                for bar, sc in zip(bars, scores):
                    if sc > 0:
                        rounded_sc = int(sc * 10 + 0.5) / 10.0
                        ax.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            sc + 0.05,
                            f"{rounded_sc:.1f}",
                            ha="center",
                            va="bottom",
                            fontsize=7.1,
                            rotation=0,
                        )

            ax.set_title(f"Домен {domain} · {contour}", fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xticks(x_base)
            ax.set_xticklabels([CATEGORY_LABELS[c] for c in CATEGORY_ORDER], fontsize=8.8)
            ax.set_ylim(7.2, 10.45)
            ax.axhline(9.5, color="#888888", linestyle=":", linewidth=0.9, alpha=0.7)
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)
            if c_idx == 0:
                ax.set_ylabel("Средняя ЭО-судьи (1–10)", fontsize=9.5)

    handles = [mpatches.Patch(facecolor=PROFILE_COLORS[p], edgecolor="#222222", label=p) for p in PROFILE_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9.2, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Сравнение качества (перекрёстная ЭО-судьи) по четырём классам тестовых задач",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out_dir / "fig4_quality_by_category.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Сбор таблиц и генерация 4 графиков для отчёта из results/*.json"
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/report_artifacts"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    main_rows = load_main_dataset(args.results_dir)
    if not main_rows:
        raise SystemExit(
            f"[ERROR] Не удалось загрузить записи основной матрицы из {args.results_dir.resolve()}"
        )

    ablation_sets = load_ablation_dataset(args.results_dir)
    summary_map = generate_tables(main_rows, ablation_sets, args.output_dir)

    plot_fig1_pareto(summary_map, args.output_dir)
    plot_fig2_tokens(summary_map, args.output_dir)
    plot_fig3_latency_by_role(summary_map, args.output_dir)
    plot_fig4_quality_by_category(main_rows, args.output_dir)

    print(f"[OK] Обработано записей основной матрицы: {len(main_rows)}")
    print(f"[OK] Найдено абляционных серий: {len(ablation_sets)}")
    print(f"[OK] Графики и таблицы сохранены в: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()