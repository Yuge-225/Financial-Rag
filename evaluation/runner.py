"""Layer 7 — Evaluation runner.

Orchestrates: for each EvalCase, run the pipeline (retrieve → generate) to get a
RAGResponse, compute the four metrics + refusal correctness, aggregate, and
write a timestamped report to reports/.

Critical rule (dev manual = Fatal): metrics come from the RAGResponse the
pipeline actually produced. The runner NEVER re-retrieves — the retrieval
metrics read `response.retrieved_contexts`.

Design for testability: `run_evaluation` takes a `pipeline_fn(EvalCase) ->
RAGResponse` and a judge client, both injectable. Unit tests pass fakes; the
real live path (DeepSeek + ChromaDB + models) is wired in `build_live_pipeline`
and `main`, run via `python -m evaluation.runner`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.dataset import EvalCase, load_dataset
from evaluation.judge import judge_answer_relevancy, judge_faithfulness
from evaluation.metrics import (
    hit_at_k,
    numeric_answer_correct,
    reciprocal_rank,
    retrieved_ids,
)
from generation.llm import LLMClient
from models import RAGResponse
from observability.logger import get_layer_logger

logger = get_layer_logger("layer7_runner")

PipelineFn = Callable[[EvalCase], RAGResponse]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_case(
    case: EvalCase,
    response: RAGResponse,
    judge_client: Optional[LLMClient] = None,
    k: int = 5,
) -> dict:
    """Compute per-case metrics from an already-produced RAGResponse.

    Retrieval metrics only for cases with a ground-truth chunk_id.
    Judge metrics only when the case was answered (skip refusals — saves API
    calls and relevancy of a refusal is meaningless).
    """
    ranked = retrieved_ids(response.retrieved_contexts)
    result: dict = {
        "question": case.question,
        "case_type": case.case_type,
        "answer_location": case.answer_location,
        "has_answer": response.has_answer,
        "expected_has_answer": case.expected_has_answer,
        "refusal_correct": response.has_answer == case.expected_has_answer,
        "confidence": response.confidence,
    }

    if case.ground_truth_chunk_id:
        result["hit@k"] = hit_at_k(case.ground_truth_chunk_id, ranked, k)
        result["reciprocal_rank"] = reciprocal_rank(case.ground_truth_chunk_id, ranked)

    # False refusal: a positive case (answer exists) that the system refused.
    if case.expected_has_answer:
        result["false_refusal"] = not response.has_answer

    if response.has_answer:
        # Numeric answer correctness (None for narrative refs with no figure).
        correct = numeric_answer_correct(response.answer, case.reference_answer)
        if correct is not None:
            result["answer_correct"] = correct

        if judge_client is not None:
            result["faithfulness"] = judge_faithfulness(
                response.answer, response.retrieved_contexts, judge_client
            )
            result["answer_relevancy"] = judge_answer_relevancy(
                case.question, response.answer, judge_client
            )

    return result


def _bundle(rows: list[dict], k: int = 5) -> dict:
    """Metric bundle for a subset of case results (used per-group and overall)."""
    hits = [r["hit@k"] for r in rows if "hit@k" in r]
    rrs = [r["reciprocal_rank"] for r in rows if "reciprocal_rank" in r]
    faiths = [r["faithfulness"] for r in rows if "faithfulness" in r]
    rels = [r["answer_relevancy"] for r in rows if "answer_relevancy" in r]
    corrects = [r["answer_correct"] for r in rows if "answer_correct" in r]
    false_refusals = [1.0 if r["false_refusal"] else 0.0 for r in rows if "false_refusal" in r]
    return {
        f"hit_rate@{k}": _mean(hits),
        "mrr": _mean(rrs),
        "faithfulness": _mean(faiths),
        "answer_relevancy": _mean(rels),
        "answer_accuracy": _mean(corrects),
        "false_refusal_rate": _mean(false_refusals),
        "n": len(rows),
        "n_scored_retrieval": len(hits),
        "n_numeric": len(corrects),
    }


def aggregate(case_results: list[dict], k: int = 5) -> dict:
    """Aggregate per-case results: overall + grouped by answer_location.

    The answer_location split (table vs narrative) is the control for the
    table-enrichment A/B — enrichment should move the table group only.
    """
    negatives = [r for r in case_results if r["case_type"] == "negative"]
    refusals = [1.0 if r["refusal_correct"] else 0.0 for r in negatives]
    overall = _bundle(case_results, k)

    return {
        # top-level headline (kept for backward compat)
        f"hit_rate@{k}": overall[f"hit_rate@{k}"],
        "mrr": overall["mrr"],
        "faithfulness": overall["faithfulness"],
        "answer_relevancy": overall["answer_relevancy"],
        "answer_accuracy": overall["answer_accuracy"],
        "false_refusal_rate": overall["false_refusal_rate"],
        "refusal_accuracy": _mean(refusals),
        "num_scored_retrieval": overall["n_scored_retrieval"],
        "num_negative": len(negatives),
        # the A/B split
        "by_answer_location": {
            "table": _bundle([r for r in case_results if r["answer_location"] == "table"], k),
            "narrative": _bundle([r for r in case_results if r["answer_location"] == "narrative"], k),
        },
    }


def run_evaluation(
    cases: list[EvalCase],
    pipeline_fn: PipelineFn,
    judge_client: Optional[LLMClient] = None,
    k: int = 5,
    timestamp: Optional[str] = None,
) -> dict:
    """Run the full evaluation and return a report dict.

    Args:
        cases:        the test set.
        pipeline_fn:  EvalCase -> RAGResponse (the live retrieve+generate path,
                      or a fake in tests).
        judge_client: LLM for Faithfulness/Relevancy; None skips judge metrics.
        k:            top-k for Hit Rate.
        timestamp:    report timestamp; if None, computed from the clock.
    """
    import time

    case_results: list[dict] = []
    latencies: list[float] = []
    for i, case in enumerate(cases, start=1):
        logger.info("Evaluating case %d/%d: %.60s", i, len(cases), case.question)
        t0 = time.perf_counter()
        response = pipeline_fn(case)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)
        row = evaluate_case(case, response, judge_client, k)
        row["latency_ms"] = round(elapsed_ms, 1)
        case_results.append(row)

    agg = aggregate(case_results, k)
    agg["latency_ms_avg"] = round(_mean(latencies), 1)
    agg["latency_ms_p95"] = round(sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0.0, 1)

    report = {
        "timestamp": timestamp or _now(),
        "num_cases": len(cases),
        "aggregate": agg,
        "by_case": case_results,
    }
    logger.info("Evaluation done: %s", {k2: v for k2, v in agg.items() if k2 != "by_answer_location"})
    return report


def _now() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


def save_report(report: dict, reports_dir: str | Path = "reports") -> Path:
    """Write the report to reports/evaluation_<timestamp>.json and return the path."""
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    path = Path(reports_dir) / f"evaluation_{report['timestamp']}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Live wiring (integration path) — run: python -m evaluation.runner
# ---------------------------------------------------------------------------

def build_live_pipeline(tickers: list[str], fiscal_years: list[int]) -> PipelineFn:
    """Wire the real retrieve → generate pipeline. Requires .venv + DeepSeek key.

    Loads models, ChromaDB, BM25 index, and chunk store ONCE, then returns a
    closure that runs the full pipeline for a single EvalCase.
    """
    import chromadb
    from sentence_transformers import SentenceTransformer

    from config import settings
    from generation.chain import generate
    from generation.llm import get_llm_client
    from retrieval.bm25_search import BM25Index
    from retrieval.reranker import load_reranker
    from retrieval.retriever import build_chunk_store, retrieve

    logger.info("Loading models and stores for live evaluation...")
    embed_model = SentenceTransformer(settings.embedding_model)
    rerank_model = load_reranker()
    chroma_client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = chroma_client.get_collection("filings_tech")
    bm25_index = BM25Index(tickers=tickers, fiscal_years=fiscal_years)
    chunk_store = build_chunk_store(tickers=tickers, fiscal_years=fiscal_years)
    llm_client = get_llm_client(settings)

    def _pipeline(case: EvalCase) -> RAGResponse:
        contexts = retrieve(
            case.question, collection, embed_model, bm25_index, rerank_model,
            chunk_store, filters=case.filters,
            top_k_stage1=settings.retrieval_top_k_first,
            top_k_final=settings.retrieval_top_k_final,
        )
        return generate(case.question, contexts, llm_client=llm_client, settings=settings)

    return _pipeline


def main() -> None:
    from config import settings

    cases = load_dataset(Path(__file__).parent / "eval_dataset.json")
    pipeline_fn = build_live_pipeline(tickers=["AAPL"], fiscal_years=[2020, 2021, 2022, 2023, 2024])
    judge_client = get_llm_client_for_judge(settings)

    report = run_evaluation(cases, pipeline_fn, judge_client=judge_client)
    path = save_report(report)
    print(f"Report written to {path}")
    print(json.dumps(report["aggregate"], indent=2))


def get_llm_client_for_judge(settings) -> LLMClient:
    """The judge reuses the same provider (DeepSeek) as generation."""
    from generation.llm import get_llm_client
    return get_llm_client(settings)


if __name__ == "__main__":
    main()
