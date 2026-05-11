"""
Evaluation module: coherence scoring of PodAgent answers vs GPT-3.5.

Metrics
-------
- ROUGE-1 / ROUGE-2 / ROUGE-L  (lexical overlap)
- BERTScore F1                  (semantic similarity via contextual embeddings)
- GPT-3.5 coherence score       (0-10 rating via LLM-as-judge prompt)

Typical usage
-------------
    from evaluate import compare_answers

    report = compare_answers(
        question="What is the guest's view on AGI timelines?",
        pod_answer=pod_agent_answer,
        ref_answer=gpt35_answer,       # or any gold reference
    )
    print(report)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent))

logger = logging.getLogger(__name__)


# ── score dataclasses ──────────────────────────────────────────────────────────
@dataclass
class RougeScores:
    rouge1_f: float
    rouge2_f: float
    rougeL_f: float


@dataclass
class EvaluationReport:
    question: str
    pod_answer: str
    reference_answer: str
    rouge: RougeScores
    bertscore_f1: float
    gpt_coherence_score: Optional[float]  # None if OpenAI key not set
    gpt_coherence_rationale: Optional[str]

    def __str__(self) -> str:
        lines = [
            "=" * 64,
            "PodAgent Evaluation Report",
            "=" * 64,
            f"Question : {self.question}",
            "",
            "--- PodAgent Answer ---",
            textwrap.fill(self.pod_answer, width=72),
            "",
            "--- Reference Answer ---",
            textwrap.fill(self.reference_answer, width=72),
            "",
            "--- Scores ---",
            f"ROUGE-1 F1   : {self.rouge.rouge1_f:.4f}",
            f"ROUGE-2 F1   : {self.rouge.rouge2_f:.4f}",
            f"ROUGE-L F1   : {self.rouge.rougeL_f:.4f}",
            f"BERTScore F1 : {self.bertscore_f1:.4f}",
        ]
        if self.gpt_coherence_score is not None:
            lines.append(f"GPT Coherence: {self.gpt_coherence_score:.1f} / 10")
        if self.gpt_coherence_rationale:
            lines.append(f"Rationale    : {self.gpt_coherence_rationale}")
        lines.append("=" * 64)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# ── metric helpers ─────────────────────────────────────────────────────────────
def compute_rouge(hypothesis: str, reference: str) -> RougeScores:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.

    Args:
        hypothesis: The generated answer to evaluate.
        reference:  The gold/reference answer.

    Returns:
        RougeScores dataclass.
    """
    try:
        from rouge_score import rouge_scorer
    except ImportError as exc:
        raise ImportError(
            "rouge-score is required for ROUGE evaluation. "
            "Install with: pip install rouge-score"
        ) from exc

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    scores = scorer.score(reference, hypothesis)
    return RougeScores(
        rouge1_f=scores["rouge1"].fmeasure,
        rouge2_f=scores["rouge2"].fmeasure,
        rougeL_f=scores["rougeL"].fmeasure,
    )


def compute_bertscore(hypothesis: str, reference: str, lang: str = "en") -> float:
    """
    Compute BERTScore F1 between hypothesis and reference.

    Args:
        hypothesis: The generated answer.
        reference:  The gold/reference answer.
        lang:       Language code passed to bert_score (default: 'en').

    Returns:
        BERTScore F1 as a float in [0, 1].
    """
    try:
        from bert_score import score as bert_score_fn
    except ImportError as exc:
        raise ImportError(
            "bert-score is required for BERTScore evaluation. "
            "Install with: pip install bert-score"
        ) from exc

    _, _, f1 = bert_score_fn(
        [hypothesis],
        [reference],
        lang=lang,
        verbose=False,
    )
    return float(f1[0])


def gpt35_answer(
    question: str,
    context: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-3.5-turbo",
) -> str:
    """
    Generate a reference answer using OpenAI GPT-3.5.

    Args:
        question: The question to answer.
        context:  Optional podcast context to include in the prompt.
        api_key:  OpenAI API key. Falls back to OPENAI_API_KEY env var.
        model:    OpenAI model identifier.

    Returns:
        GPT-3.5's answer as a string.

    Raises:
        EnvironmentError: If no API key is available.
        RuntimeError:     If the OpenAI call fails.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "openai is required for GPT-3.5 evaluation. "
            "Install with: pip install openai"
        ) from exc

    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise EnvironmentError(
            "OpenAI API key not found. Set OPENAI_API_KEY or pass api_key=."
        )

    client = OpenAI(api_key=key)

    system_msg = (
        "You are a helpful assistant that answers questions about podcast episodes. "
        "Be factual, concise, and specific."
    )
    user_msg = f"Question: {question}"
    if context:
        user_msg = f"Context:\n{context}\n\n{user_msg}"

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=512,
        )
    except Exception as exc:
        raise RuntimeError(f"OpenAI API call failed: {exc}") from exc

    return response.choices[0].message.content.strip()


def gpt35_coherence_score(
    question: str,
    answer: str,
    api_key: Optional[str] = None,
    model: str = "gpt-3.5-turbo",
) -> tuple[float, str]:
    """
    Use GPT-3.5 as a judge to rate the coherence of an answer on a 0–10 scale.

    Args:
        question: The original question.
        answer:   The answer to evaluate.
        api_key:  OpenAI API key. Falls back to OPENAI_API_KEY env var.
        model:    OpenAI model identifier.

    Returns:
        Tuple of (score: float, rationale: str).

    Raises:
        EnvironmentError: If no API key is available.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "openai is required for GPT judge evaluation. "
            "Install with: pip install openai"
        ) from exc

    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise EnvironmentError("OPENAI_API_KEY not set.")

    client = OpenAI(api_key=key)

    judge_prompt = textwrap.dedent(f"""
        You are an expert evaluator of QA systems.
        Rate the following answer for COHERENCE and RELEVANCE on a scale of 0 to 10.

        0  = completely incoherent or irrelevant
        5  = partially relevant but vague or contradictory
        10 = perfectly coherent, specific, and directly answers the question

        Question: {question}

        Answer: {answer}

        Respond in JSON with two fields:
        {{
          "score": <number 0-10>,
          "rationale": "<one sentence>"
        }}
    """).strip()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0.0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        raise RuntimeError(f"GPT judge call failed: {exc}") from exc

    parsed = json.loads(response.choices[0].message.content)
    return float(parsed["score"]), parsed.get("rationale", "")


# ── main evaluation function ───────────────────────────────────────────────────
def compare_answers(
    question: str,
    pod_answer: str,
    ref_answer: Optional[str] = None,
    context: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    skip_bertscore: bool = False,
    skip_gpt_judge: bool = False,
) -> EvaluationReport:
    """
    Compare PodAgent's answer to a GPT-3.5 reference using ROUGE + BERTScore.

    If ref_answer is None, GPT-3.5 is called automatically to generate one.

    Args:
        question:        The question posed to both systems.
        pod_answer:      PodAgent's generated answer.
        ref_answer:      Gold/reference answer. Generated by GPT-3.5 when None.
        context:         Optional transcript context for GPT-3.5 reference gen.
        openai_api_key:  OpenAI key. Uses OPENAI_API_KEY env var when None.
        skip_bertscore:  Skip BERTScore (saves time / avoids model download).
        skip_gpt_judge:  Skip GPT-3.5 coherence scoring.

    Returns:
        EvaluationReport with all scores populated.
    """
    if ref_answer is None:
        logger.info("Generating GPT-3.5 reference answer …")
        ref_answer = gpt35_answer(
            question, context=context, api_key=openai_api_key
        )
        logger.info("Reference answer generated.")

    # ROUGE
    logger.info("Computing ROUGE scores …")
    rouge = compute_rouge(pod_answer, ref_answer)

    # BERTScore
    bert_f1 = 0.0
    if not skip_bertscore:
        logger.info("Computing BERTScore …")
        bert_f1 = compute_bertscore(pod_answer, ref_answer)

    # GPT coherence judge
    gpt_score: Optional[float] = None
    gpt_rationale: Optional[str] = None
    if not skip_gpt_judge:
        api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if api_key:
            logger.info("Running GPT-3.5 coherence judge …")
            gpt_score, gpt_rationale = gpt35_coherence_score(
                question, pod_answer, api_key=api_key
            )
        else:
            logger.warning(
                "OPENAI_API_KEY not set; skipping GPT coherence score."
            )

    return EvaluationReport(
        question=question,
        pod_answer=pod_answer,
        reference_answer=ref_answer,
        rouge=rouge,
        bertscore_f1=bert_f1,
        gpt_coherence_score=gpt_score,
        gpt_coherence_rationale=gpt_rationale,
    )


def batch_evaluate(
    qa_pairs: List[Dict[str, str]],
    pod_answers: List[str],
    openai_api_key: Optional[str] = None,
    skip_bertscore: bool = False,
    skip_gpt_judge: bool = False,
) -> List[EvaluationReport]:
    """
    Evaluate multiple question/answer pairs in batch.

    Args:
        qa_pairs:       List of dicts with 'question' and optional 'reference' keys.
        pod_answers:    PodAgent answers aligned with qa_pairs.
        openai_api_key: OpenAI API key.
        skip_bertscore: Skip BERTScore for all pairs.
        skip_gpt_judge: Skip GPT judge for all pairs.

    Returns:
        List of EvaluationReport objects.
    """
    if len(qa_pairs) != len(pod_answers):
        raise ValueError(
            f"qa_pairs ({len(qa_pairs)}) and pod_answers ({len(pod_answers)}) "
            "must have the same length."
        )

    reports = []
    for i, (pair, answer) in enumerate(zip(qa_pairs, pod_answers)):
        logger.info("Evaluating pair %d/%d …", i + 1, len(qa_pairs))
        report = compare_answers(
            question=pair["question"],
            pod_answer=answer,
            ref_answer=pair.get("reference"),
            openai_api_key=openai_api_key,
            skip_bertscore=skip_bertscore,
            skip_gpt_judge=skip_gpt_judge,
        )
        reports.append(report)

    return reports


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Evaluate PodAgent answers against GPT-3.5 references."
    )
    parser.add_argument("question", help="The question to evaluate.")
    parser.add_argument("pod_answer", help="PodAgent's answer.")
    parser.add_argument(
        "--reference", default=None, help="Reference answer (auto-generated when omitted)."
    )
    parser.add_argument(
        "--openai-key", default=None, help="OpenAI API key (or set OPENAI_API_KEY)."
    )
    parser.add_argument(
        "--skip-bertscore", action="store_true", help="Skip BERTScore computation."
    )
    parser.add_argument(
        "--skip-gpt-judge", action="store_true", help="Skip GPT-3.5 coherence judge."
    )
    parser.add_argument("--json", action="store_true", help="Output as JSON.")
    args = parser.parse_args()

    report = compare_answers(
        question=args.question,
        pod_answer=args.pod_answer,
        ref_answer=args.reference,
        openai_api_key=args.openai_key,
        skip_bertscore=args.skip_bertscore,
        skip_gpt_judge=args.skip_gpt_judge,
    )

    if args.json:
        print(report.to_json())
    else:
        print(report)
