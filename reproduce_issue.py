import pytest
import re
import asyncio
import os
from typing import List
from pydantic import BaseModel
from transformers import pipeline

# Mocking ExtractionResult for the test
class ExtractionResult(BaseModel):
    data: str
    type: str
    confidence: float

# The actual regex from extraction-service/app/extractors/name.py
NAME_PATTERN = re.compile(r"^[A-Z][a-z]+(?:\s[A-Z][a-z]+)*$")
NOISE_PATTERNS = [
    "admin", "alle anzeigen", "zu favoriten", "mitgliedslabel hinzufügen",
    "online", "zuletzt online", "nachricht", "anruf", "videoanruf", "profil", "info"
]

def is_valid_name_structure(text: str) -> bool:
    return bool(NAME_PATTERN.match(text))

def clean_candidate(name: str, original_line: str) -> str:
    # 1. Basic cleanup of NER artifacts
    cleaned = name.replace(" ", " ").strip()
    
    # 2. Try to find the exact case-sensitive match in the original line
    if cleaned in original_line:
        if is_valid_name_structure(original_line):
            return original_line

    # 3. Trim punctuation only
    cleaned = cleaned.strip(".,!?- ")
    return cleaned

async def run_extraction(ner_pipe, line: str, aggregation_strategy="simple"):
    line = line.strip()
    if not line or len(line) < 2:
        return []
    
    if line.lower() in NOISE_PATTERNS:
        return []

    results = []
    if is_valid_name_structure(line):
        results.append(ExtractionResult(
            data=line,
            type="NAME",
            confidence=1.0
        ))
        return results

    # Re-initialize pipe if aggregation strategy changed for testing
    entities = ner_pipe(line)
    for entity in entities:
        print(f"DEBUG: raw_entity={entity}")
        if entity["entity_group"] == "PER":
            raw_name = entity["word"]
            final_name = clean_candidate(raw_name, line)
            if len(final_name) > 2:
                results.append(ExtractionResult(
                    data=final_name,
                    type="NAME",
                    confidence=round(float(entity["score"]), 2)
                ))
    return results

async def test_all_cases():
    model_id = "Davlan/xlm-roberta-base-ner-hrl"
    print(f"Loading model {model_id}...")
    ner_pipe = pipeline("ner", model=model_id, device=-1, aggregation_strategy="simple")
    
    cases = [
        ("Case 2: Arthur Stroyznski (with ~)", "~Arthur Stroyznski"),
        ("Case 2c: ~Arthur", "~Arthur"),
    ]

    for label, input_text in cases:
        print(f"\n--- {label} ---")
        print(f"Input: '{input_text}'")
        results = await run_extraction(ner_pipe, input_text)
        if not results:
            print("Result: No NAME found")
        for r in results:
            print(f"Result: {r.dict()}")

if __name__ == "__main__":
    asyncio.run(test_all_cases())
