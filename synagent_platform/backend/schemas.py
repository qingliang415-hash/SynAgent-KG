from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    drug_a: str = Field(..., description="Drug A name as used in the training data")
    drug_b: str = Field(..., description="Drug B name as used in the training data")
    cell_line: str = Field(..., description="Cell line identifier as used in the training data")
    explain: bool = Field(default=True, description="Whether to also generate an LLM explanation")
    top_k_context: int = Field(default=5, description="Reserved for future ranking context expansion")


class PredictionCoreOutput(BaseModel):
    synergy_score: float
    synergy_label_score: float
    synergy_label: str
    has_structure: bool


class EvidenceItem(BaseModel):
    source_id: str
    source_type: str
    title: str
    snippet: str
    meta: Dict[str, Any] = Field(default_factory=dict)


class StructuredEvidence(BaseModel):
    drug_a_targets: List[str] = Field(default_factory=list)
    drug_b_targets: List[str] = Field(default_factory=list)
    drug_a_motifs: List[int] = Field(default_factory=list)
    drug_b_motifs: List[int] = Field(default_factory=list)
    cell_line_present: bool
    cell_line_name: str
    literature: List[EvidenceItem] = Field(default_factory=list)


class ExplanationClaim(BaseModel):
    claim: str
    evidence_source_ids: List[str] = Field(default_factory=list)
    evidence_refs: List[str] = Field(default_factory=list)


class ExplanationPayload(BaseModel):
    summary: str
    mechanistic_hypothesis: List[ExplanationClaim] = Field(default_factory=list)
    supporting_axes: List[ExplanationClaim] = Field(default_factory=list)
    caveats: List[ExplanationClaim] = Field(default_factory=list)
    suggested_validation: List[ExplanationClaim] = Field(default_factory=list)
    references: List[EvidenceItem] = Field(default_factory=list)
    raw_text: str = ""


class PredictionResponse(BaseModel):
    request: PredictionRequest
    prediction: PredictionCoreOutput
    structured_evidence: StructuredEvidence
    explanation: Optional[ExplanationPayload] = None


class MetaResponse(BaseModel):
    drugs: List[str]
    cell_lines: List[str]
    llm_enabled: bool
    llm_provider: str
    llm_model: str
