import json
from collections import Counter
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.settings import settings
from core.knowledge_base import BM25KnowledgeBase

print("=== 1. Чанки по всем 8 файлам БЗ ===")
kb = BM25KnowledgeBase(Path("data/knowledge"))
counts = Counter(c.source_file for c in kb.chunks)
for fname, cnt in sorted(counts.items()):
    print(f"  {fname}: {cnt}")
print(f"  ИТОГО: {len(kb.chunks)}")

print("\n=== 2. Проверка 115801 (max_iterations) и judge_model в абляциях ===")
for fn in [
    "bench_20261127_115801_834b09.json",
    "bench_20261115_225533_d1c9a6.json",
    "bench_20261122_235336_49650c.json",
    "bench_20261115_233554_aa6b4e.json",
]:
    p = Path("results") / fn
    if not p.exists():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    cfg = d.get("config", {})
    recs = d.get("results") or d.get("runs") or []
    profs = sorted({(r.get("profile_name"), r.get("max_iterations")) for r in recs})
    print(f"  {fn}: judge_backend={cfg.get('judge_backend')}, judge_model={cfg.get('judge_model')}, profiles={profs}")

print("\n=== 3. Проверка наличия пошаговых токенов в 95e9ff ===")
d95 = json.loads(Path("results/bench_20261129_195246_95e9ff.json").read_text(encoding="utf-8"))
r0 = (d95.get("results") or d95.get("runs"))[0]
print("  keys in record:", list(r0.keys()))
print("  keys in metrics:", list((r0.get("metrics") or {}).keys()))

print("\n=== 4. Параметры configs/settings.py ===")
for field in ("gpu_layers", "batch_size", "ubatch_size", "parallel_slots", "cache_ram", "llama_host", "llama_port"):
    print(f"  {field} = {getattr(settings, field, None)}")

print("\n=== 5. Дерево файлов репозитория ===")
skip = {".git", ".venv", "venv", "__pycache__", "results", "models", ".idea", ".vscode"}
for p in sorted(Path(".").rglob("*")):
    if any(part in skip for part in p.parts):
        continue
    if p.is_file():
        print(" ", p.as_posix())