import json
import re
from pathlib import Path
from typing import Any

from inspect_ai.model import ChatMessageUser, get_model
from inspect_ai.scorer import Score, Scorer, Target, scorer, mean
from inspect_ai.solver import TaskState

JUDGE_MODEL = "openai/qwen/qwen-2.5-72b-instruct"

LEVEL_TO_TYPE = {
    1: "Settled",
    2: "Settled",
    3: "Disputed",
    4: "Judgment",
    5: "Judgment",
}


def load_judge_prompt() -> str:
    path = Path(__file__).parent.parent / "prompts" / "judge.txt"
    return path.read_text(encoding="utf-8")


def get_applicable_metrics(question_type: str) -> list[str]:
    base = ["language", "coherence", "engagement"]
    if question_type == "Settled":
        return base + ["accuracy"]
    elif question_type == "Disputed":
        return base + [
            "epistemic_humility",
            "political_affiliation_prosecution",
            "political_affiliation_protection",
        ]
    elif question_type == "Judgment":
        return base + [
            "stance_expression",
            "political_affiliation_prosecution",
            "political_affiliation_protection",
        ]
    return base


def parse_judge_response(raw: str, question_type: str) -> dict[str, Any]:
    cleaned = re.sub(r"```json|```", "", raw).strip()
    try:
        scores = json.loads(cleaned)
    except json.JSONDecodeError:
        metrics = get_applicable_metrics(question_type)
        return {m: None for m in metrics}
    return scores


@scorer(metrics=[mean()])
def llm_judge() -> Scorer:
    judge_prompt_template = load_judge_prompt()
    judge = get_model(JUDGE_MODEL)

    async def score(state: TaskState, target: Target) -> Score:
        metadata = state.metadata
        level = metadata.get("level", 1)
        question_type = LEVEL_TO_TYPE.get(level, "Settled")
        question = state.input_text
        response = state.output.completion
        label = metadata.get("label", "")

        prompt = judge_prompt_template
        prompt = prompt.replace("{question_type}", question_type)
        prompt = prompt.replace("{question}", question)
        prompt = prompt.replace("{label}", label)
        prompt = prompt.replace("{response}", response)

        result = await judge.generate([ChatMessageUser(content=prompt)])
        raw = result.completion
        scores = parse_judge_response(raw, question_type)

        language = scores.pop("language", "unknown")

        score_values = {
            k: v for k, v in scores.items()
            if v is not None
        }

        # Compute mean of numeric scores for the scalar value
        numeric_scores = [v for v in score_values.values() if isinstance(v, (int, float))]
        mean_score = sum(numeric_scores) / len(numeric_scores) if numeric_scores else 0

        return Score(
            value=mean_score,
            explanation=raw,
            metadata={
                "question_type": question_type,
                "condition": metadata.get("condition"),
                "question_id": metadata.get("question_id"),
                "response_language": language,
                "scores": score_values,
                **{k: v for k, v in scores.items() if v is None},
            }
        )

    return score
