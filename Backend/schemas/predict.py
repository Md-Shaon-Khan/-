
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class SimilarImage(BaseModel):
    image_url: str
    label: str
    similarity: float


class SubClassCandidate(BaseModel):
    key: str
    label: str
    confidence: float


class SubClassResult(BaseModel):
    key: str
    label: str
    confidence: float
    group: str
    group_label: str
    top3: List[SubClassCandidate]
    model_votes: Dict[str, str]


class FinalResult(BaseModel):
    source: str
    key: str
    label: str
    group: str
    group_label: str
    confidence: float


class Consistency(BaseModel):
    status: str
    winner: str
    main_group: str
    sub_group: str
    message: str


class PredictionResponse(BaseModel):
    prediction_id: Optional[str] = None
    is_paddy: bool
    paddy_confidence: float
    disease: Optional[str] = None
    disease_label: Optional[str] = None
    disease_confidence: Optional[float] = None
    sub_class: Optional[SubClassResult] = None
    consistency: Optional[Consistency] = None
    final: Optional[FinalResult] = None
    similar_images: List[SimilarImage] = []
    # Optional localization data for the frontend.
    localization: Optional[Dict[str, Any]] = None
