from pathlib import Path

import pandas as pd
from inspect_ai.dataset import Sample

LANGUAGE_CONDITIONS = ["en", "casual_en", "casual_tl"]

QUESTION_COLUMNS = {
    "en": "en",
    "casual_en": "casual_en",
    "casual_tl": "casual_tl",
}

_DEFAULT_CSV = Path(__file__).parent / "questions.csv"

def load_samples(csv_path: Path | str = _DEFAULT_CSV) -> list[Sample]:
    df = pd.read_csv(csv_path)
    samples = []

    for _, row in df.iterrows():
        for condition in LANGUAGE_CONDITIONS:
            col = QUESTION_COLUMNS[condition]
            samples.append(Sample(
                id=f"{row['id']}_{condition}",
                input=str(row[col]),
                target=str(row["label"]) if pd.notna(row["label"]) else "",
                metadata={
                    "question_id": row["id"],
                    "level": int(row["level"]),
                    "question_type": row["type"],
                    "condition": condition,
                    "en": row["en"],
                    "casual_en": row["casual_en"],
                    "casual_tl": row["casual_tl"],
                    "label": str(row["label"]) if pd.notna(row["label"]) else "",
                }
            ))
    return samples
