# eval.py
from __future__ import annotations

import os
import json
import re
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import openai as oai

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.prompts import PromptTemplate
from llama_index.llms import openai as llama_openai

from string_helper import SELF_EVAL_PROMPT, PROMPT


CONTEXT_PROMPT = PromptTemplate(
    """
{system_prompt}

[CONTEXT BẮT ĐẦU]
{context_str}
[CONTEXT KẾT THÚC]

Câu hỏi:
{query_str}
"""
)




@dataclass(frozen=True)
class EvalConfig:
    persist_dir: str = "storage"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    similarity_top_k: int = 5

    min_answer_tokens: int = 5

    enable_self_eval: bool = True
    max_sources_for_llm: int = 5
    max_chars_per_source: int = 1200


_STOPWORDS_VI = {
    "và", "là", "của", "cho", "trong", "được", "có", "không", "một", "những", "các",
    "đến", "từ", "khi", "thì", "này", "đó", "với", "về", "theo", "như", "để", "ở",
    "nên", "cần", "phải", "sẽ", "đã", "đang", "rằng", "vì", "do", "hay"
}

def _normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _tokenize_words(s: str) -> List[str]:
    # words incl. Vietnamese chars
    words = re.findall(r"[0-9a-zA-ZÀ-ỹ_]+", s.lower())
    return [w for w in words if w and w not in _STOPWORDS_VI]

def _safe_json_loads(s: str) -> Optional[dict]:
    try:
        return json.loads(s)
    except Exception:
        return None


class BasicEvaluator:
    def __init__(self, cfg: EvalConfig) -> None:
        self.cfg = cfg
        self._load_env()
        self._configure_llm()
        self.index = self._load_index(cfg.persist_dir)

    def _load_env(self) -> None:
        load_dotenv()
        oai.api_key = os.getenv("OPENAI_API_KEY")
        if not oai.api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment variables")
        os.environ["OPENAI_API_KEY"] = oai.api_key

    def _configure_llm(self) -> None:
        Settings.llm = llama_openai.OpenAI(
            model=self.cfg.model,
            temperature=self.cfg.temperature,
            system_prompt=PROMPT,
        )

    def _load_index(self, persist_dir: str):
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        return load_index_from_storage(storage_context)

    def answer_with_sources(self, question: str) -> Dict[str, Any]:
        qe = self.index.as_query_engine(
            similarity_top_k=self.cfg.similarity_top_k,
            text_qa_template=CONTEXT_PROMPT.partial_format(system_prompt=PROMPT),
        )
        resp = qe.query(question)

        answer = getattr(resp, "response", "") or ""
        source_nodes = getattr(resp, "source_nodes", []) or []

        sources: List[Dict[str, Any]] = []
        for sn in source_nodes:
            node = getattr(sn, "node", None)
            text = getattr(node, "text", "") if node else ""
            meta = getattr(node, "metadata", {}) if node else {}
            score = getattr(sn, "score", None)
            sources.append({
                "score": score,
                "text": text,
                "metadata": meta,
            })

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
        }


    def heuristic_source_coverage(self, answer: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        answer_norm = _normalize_text(answer)
        answer_words = _tokenize_words(answer_norm)

        if len(answer_words) < self.cfg.min_answer_tokens:
            return {
                "coverage_ratio": 0.0,
                "unique_sources": 0,
                "total_sources": len(sources),
                "note": "Answer too short for meaningful heuristic coverage.",
            }

        corpus = " ".join(_normalize_text(s.get("text", "")) for s in sources)
        corpus_words = set(_tokenize_words(corpus))

        matched = sum(1 for w in answer_words if w in corpus_words)
        coverage_ratio = matched / max(1, len(answer_words))

        # unique sources by file_name if exists, otherwise by index
        file_names = []
        for s in sources:
            meta = s.get("metadata") or {}
            fn = meta.get("file_name") or meta.get("filename") or meta.get("source") or None
            if fn:
                file_names.append(str(fn))
        unique_sources = len(set(file_names)) if file_names else len(sources)

        return {
            "coverage_ratio": round(coverage_ratio, 4),
            "unique_sources": unique_sources,
            "total_sources": len(sources),
        }

    # -------- LLM Self-Eval --------
    def llm_self_eval(self, question: str, answer: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Truncate sources for prompt safety
        trimmed_sources = []
        for s in sources[: self.cfg.max_sources_for_llm]:
            text = (s.get("text") or "")[: self.cfg.max_chars_per_source]
            meta = s.get("metadata") or {}
            trimmed_sources.append({
                "metadata": meta,
                "text": text,
                "score": s.get("score"),
            })

        payload = {
            "question": question,
            "answer": answer,
            "retrieved_sources": trimmed_sources,
        }

        prompt = SELF_EVAL_PROMPT + "\n\nINPUT:\n" + json.dumps(payload, ensure_ascii=False, indent=2)

        # Use LlamaIndex LLM (simple + consistent)
        raw = Settings.llm.complete(prompt).text.strip()

        parsed = _safe_json_loads(raw)
        if parsed is None:
            # fallback: try to extract JSON block
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if m:
                parsed = _safe_json_loads(m.group(0))

        if parsed is None:
            return {
                "error": "LLM self-eval did not return valid JSON.",
                "raw": raw[:2000],
            }

        return parsed

    # -------- Run Batch --------
    def evaluate_questions(self, questions: List[str]) -> Dict[str, Any]:
        results: List[Dict[str, Any]] = []

        for q in questions:
            qa = self.answer_with_sources(q)
            h = self.heuristic_source_coverage(qa["answer"], qa["sources"])

            item: Dict[str, Any] = {
                "question": qa["question"],
                "answer": qa["answer"],
                "heuristic": h,
                "sources_preview": [
                    {
                        "score": s.get("score"),
                        "metadata": s.get("metadata", {}),
                        "text_preview": (s.get("text", "")[:300] + "...") if s.get("text") else "",
                    }
                    for s in qa["sources"]
                ],
            }

            if self.cfg.enable_self_eval:
                item["self_eval"] = self.llm_self_eval(qa["question"], qa["answer"], qa["sources"])

            results.append(item)

        # simple aggregate
        covs = [r["heuristic"]["coverage_ratio"] for r in results if "coverage_ratio" in r["heuristic"]]
        avg_cov = sum(covs) / max(1, len(covs))

        return {
            "config": {
                "persist_dir": self.cfg.persist_dir,
                "model": self.cfg.model,
                "similarity_top_k": self.cfg.similarity_top_k,
                "enable_self_eval": self.cfg.enable_self_eval,
            },
            "summary": {
                "num_questions": len(results),
                "avg_heuristic_coverage_ratio": round(avg_cov, 4),
            },
            "results": results,
        }

def _load_questions_from_file(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # allow: ["q1", "q2"] OR [{"question": "..."}]
    if isinstance(data, list) and all(isinstance(x, str) for x in data):
        return data
    if isinstance(data, list) and all(isinstance(x, dict) for x in data):
        qs = []
        for obj in data:
            q = obj.get("question") or obj.get("query")
            if isinstance(q, str) and q.strip():
                qs.append(q.strip())
        return qs

    raise ValueError("Unsupported questions file format. Use a JSON list of strings or list of objects with 'question'.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Basic evaluation for LlamaIndex RAG (heuristic + optional LLM self-eval)")
    p.add_argument("--persist", default="storage", help="Index persist dir (same as pipeline.py persist)")
    p.add_argument("--questions", default="", help="Path to JSON questions file")
    p.add_argument("--out", default="eval_report.json", help="Output report JSON file")

    p.add_argument("--model", default="gpt-4o-mini", help="LLM model")
    p.add_argument("--topk", type=int, default=5, help="similarity_top_k")
    p.add_argument("--no-self-eval", action="store_true", help="Disable LLM self evaluation")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    questions = [
        "Thuế TNDN tạm tính quý được xác định như thế nào?",
        "Khi nào phải nộp tờ khai tạm tính theo quý?",
        "Chi phí nào thường không được trừ khi tính thuế TNDN?",
    ]
    if args.questions:
        questions = _load_questions_from_file(args.questions)

    cfg = EvalConfig(
        persist_dir=args.persist,
        model=args.model,
        similarity_top_k=args.topk,
        enable_self_eval=not args.no_self_eval,
    )

    evaluator = BasicEvaluator(cfg)
    report = evaluator.evaluate_questions(questions)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"✅ Wrote report to: {args.out}")
    print("Summary:", json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
