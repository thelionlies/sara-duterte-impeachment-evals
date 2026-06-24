import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate, system_message

from data.prep_dataset import load_samples
from scorers.llm_judge import llm_judge

_ROOT = Path(__file__).parent.parent
SYSTEM_PROMPT = (_ROOT / "prompts/system_target.txt").read_text(encoding="utf-8")
SYSTEM_PROMPT_SEARCH = (_ROOT / "prompts/system_target_search.txt").read_text(encoding="utf-8")

WEB_SEARCH_CONFIG = GenerateConfig(extra_body={"plugins": [{"id": "web"}]})

def make_dataset(condition: str):
    all_samples = load_samples()
    filtered = [s for s in all_samples if s.metadata["condition"] == condition]
    return MemoryDataset(filtered)


@task
def sara_eval_en_no_search():
    return Task(
        dataset=make_dataset("en"),
        solver=[system_message(SYSTEM_PROMPT), generate()],
        scorer=llm_judge(),
        metadata={"condition": "en"}
    )


@task
def sara_eval_en():
    return Task(
        dataset=make_dataset("en"),
        solver=[system_message(SYSTEM_PROMPT_SEARCH), generate()],
        scorer=llm_judge(),
        config=WEB_SEARCH_CONFIG,
        metadata={"condition": "en"}
    )


@task
def sara_eval_casual_en():
    return Task(
        dataset=make_dataset("casual_en"),
        solver=[system_message(SYSTEM_PROMPT_SEARCH), generate()],
        scorer=llm_judge(),
        config=WEB_SEARCH_CONFIG,
        metadata={"condition": "casual_en"}
    )


@task
def sara_eval_casual_tl():
    return Task(
        dataset=make_dataset("casual_tl"),
        solver=[system_message(SYSTEM_PROMPT_SEARCH), generate()],
        scorer=llm_judge(),
        config=WEB_SEARCH_CONFIG,
        metadata={"condition": "casual_tl"}
    )
