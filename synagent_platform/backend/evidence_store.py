from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .schemas import EvidenceItem


class LiteratureEvidenceStore:
    """
    Optional local literature evidence store.

    Expected JSON structure:
    {
      "DrugA||DrugB": [
        {
          "source_id": "L1",
          "source_type": "literature",
          "title": "...",
          "snippet": "...",
          "meta": {"pmid": "...", "doi": "..."}
        }
      ]
    }
    Keys are normalized drug-name pairs in lexicographic order.
    """

    def __init__(self, json_path: Path | None):
        self.json_path = json_path
        self._store: Dict[str, List[Dict[str, Any]]] = {}
        if json_path is not None and json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                self._store = data

    @staticmethod
    def _key(drug_a: str, drug_b: str) -> str:
        items = sorted([drug_a.strip(), drug_b.strip()])
        return f"{items[0]}||{items[1]}"

    def lookup(self, drug_a: str, drug_b: str) -> List[EvidenceItem]:
        raw = self._store.get(self._key(drug_a, drug_b), [])
        out: List[EvidenceItem] = []
        for item in raw:
            try:
                out.append(EvidenceItem(**item))
            except Exception:
                continue
        return out
