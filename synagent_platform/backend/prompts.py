from __future__ import annotations

import json
from typing import Any, Dict, List


def build_system_prompt() -> str:
    return (
        "You are a biomedical interpretation assistant for drug synergy prediction. "
        "Use only the evidence explicitly provided in the user message. "
        "Do not fabricate PMIDs, DOIs, pathways, targets, mechanisms, or references. "
        "If literature evidence is not provided, say so explicitly. "
        "Return exactly one valid JSON object only. "
        "Do not output markdown, code fences, comments, or any text before or after the JSON. "
        "Use double quotes for all keys and string values. "
        "Do not include trailing commas."
    )


def build_user_prompt(payload: Dict[str, Any]) -> str:
    return (
        "You will receive a drug-combination prediction and an evidence package.\n"
        "Your task is only to provide a concise explanation of the prediction and check whether "
        "the provided evidence package contains literature support.\n\n"
        "Important rules:\n"
        "1. Use only the supplied evidence.\n"
        "2. Do not invent literature, PMID, DOI, or mechanism claims.\n"
        "3. If literature evidence is absent, say that no literature evidence was provided.\n"
        "4. Keep the output short and simple.\n"
        "5. Return exactly one JSON object only.\n"
        "6. Do not include markdown or prose outside the JSON.\n\n"
        "Return JSON with exactly this schema:\n"
        "{\n"
        '  "summary": "string",\n'
        '  "mechanistic_hypothesis": [],\n'
        '  "supporting_axes": [],\n'
        '  "caveats": [\n'
        '    {"claim": "string", "evidence_source_ids": ["S1"]}\n'
        "  ],\n"
        '  "suggested_validation": [],\n'
        '  "references": [\n'
        '    {"source_id": "L1", "source_type": "literature", "title": "string", "snippet": "", "meta": {}}\n'
        "  ]\n"
        "}\n\n"
        "Additional constraints:\n"
        "- The summary must be 1-2 short sentences.\n"
        "- Do not output evidence_refs.\n"
        "- Do not copy long snippets.\n"
        "- If literature is absent, set references to [].\n"
        "- If literature exists, only include the titles from the provided literature items.\n"
        "- Keep mechanistic_hypothesis, supporting_axes, and suggested_validation as empty arrays unless absolutely necessary.\n"
        "- Put the main interpretation into summary and caveats.\n\n"
        "Prediction and evidence package:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def build_llm_payload_for_prompt(
    drug_a: str,
    drug_b: str,
    cell_line: str,
    prediction: Dict[str, Any],
    structured_evidence: Dict[str, Any],
    evidence_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "candidate": {
            "drug_a": drug_a,
            "drug_b": drug_b,
            "cell_line": cell_line,
        },
        "prediction": prediction,
        "structured_evidence": structured_evidence,
        "evidence_items": evidence_items,
    }
