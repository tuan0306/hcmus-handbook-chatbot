import json
import time
import sys
from pathlib import Path

# Thêm thư mục backend vào sys.path để có thể import 'src...'
backend_dir = str(Path(__file__).resolve().parents[1])
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import yaml

from src.intent.config import IntentConfig
from src.intent.router import IntentRouter
from src.llm.client import GroqClient
from src.llm.config import LLMConfig


ALLOWED_INTENTS = {"HANDBOOK_RELATED", "GENERAL", "AMBIGUOUS"}


def load_queries(dataset_path: Path) -> list[dict]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    queries = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("intent") not in ALLOWED_INTENTS:
                raise ValueError(f"Invalid gold intent: {item}")
            queries.append(item)
    return queries


def main():
    repo_root = Path(__file__).resolve().parents[2]
    config_path = repo_root / "backend" / "config.yaml"
    dataset_path = repo_root / "data" / "evaluation" / "intent_gold.jsonl"
    artifact_path = repo_root / "data" / "evaluation" / "intent_router_benchmark.json"

    with config_path.open("r", encoding="utf-8") as f:
        app_config = yaml.safe_load(f) or {}

    queries = load_queries(dataset_path)
    llm_config = LLMConfig.from_config(app_config["llm"])
    client = GroqClient(config=llm_config)
    intent_config = IntentConfig(**app_config["intent_routing"])
    router = IntentRouter(llm_client=client, config=intent_config)

    results = []
    metrics = {
        "total": len(queries),
        "correct": 0,
        "handbook_total": 0,
        "handbook_correct": 0,
        "general_total": 0,
        "general_correct": 0,
        "ambiguous_total": 0,
        "ambiguous_correct": 0,
        "router_fallbacks": 0,
        "success": 0,
    }

    for item in queries:
        query_id = item["query_id"]
        question = item["question"]
        gold_intent = item["intent"]
        metric_prefix = {
            "HANDBOOK_RELATED": "handbook",
            "GENERAL": "general",
            "AMBIGUOUS": "ambiguous",
        }[gold_intent]
        metrics[f"{metric_prefix}_total"] += 1

        benchmark_start = time.perf_counter()
        result = router.route(question)
        benchmark_latency_ms = (time.perf_counter() - benchmark_start) * 1000.0
        is_correct = result.intent == gold_intent

        if is_correct:
            metrics["correct"] += 1
            metrics[f"{metric_prefix}_correct"] += 1
        if result.fallback:
            metrics["router_fallbacks"] += 1
        else:
            metrics["success"] += 1

        results.append({
            "query_id": query_id,
            "question": question,
            "gold_intent": gold_intent,
            "router": {
                "predicted_intent": result.intent,
                "confidence": result.confidence,
                "reason": result.reason,
                "model": result.model,
                "status": result.status,
                "fallback": result.fallback,
                "latency_ms": result.latency_ms,
                "benchmark_latency_ms": benchmark_latency_ms,
            },
            "metrics": {"correct": is_correct},
        })

    total = metrics["total"]
    metrics["accuracy"] = metrics["correct"] / total if total else 0.0
    for name in ("handbook", "general", "ambiguous"):
        metrics[f"{name}_recall"] = (
            metrics[f"{name}_correct"] / metrics[f"{name}_total"]
            if metrics[f"{name}_total"]
            else 0.0
        )

    latencies = sorted(r["router"]["latency_ms"] for r in results)
    if latencies:
        metrics["latency_mean"] = sum(latencies) / len(latencies)
        metrics["latency_p50"] = latencies[len(latencies) // 2]
        metrics["latency_p95"] = latencies[min(int(len(latencies) * 0.95), len(latencies) - 1)]
        metrics["latency_max"] = latencies[-1]

    output = {"metrics": metrics, "results": results}
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Benchmark completed. Accuracy: {metrics['accuracy']:.2f}")
    print(f"Results saved to {artifact_path}")


if __name__ == "__main__":
    main()