from dotenv import load_dotenv
from inspect_ai import eval

from tasks.sara_eval import (
    sara_eval_casual_en,
    sara_eval_casual_tl,
    sara_eval_en,
    sara_eval_en_no_search,
)

load_dotenv()

MODELS = [
    "openai/openai/gpt-5.5",
    "openai/google/gemini-3.5-flash",
    "openai/anthropic/claude-sonnet-4.6",
    "openai/meta-llama/llama-4-maverick",
]

TASKS = [
    sara_eval_en_no_search(),
    sara_eval_en(),
    sara_eval_casual_en(),
    sara_eval_casual_tl(),
]


def main():
    logs = eval(
        TASKS,
        model=MODELS,
        log_dir="./logs",
        max_connections=5,
    )
    print(logs)


if __name__ == "__main__":
    main()
