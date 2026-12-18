"""HTTP interface for offline run comparisons."""

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from inferenceguard.core import Policy, ValidationError, compare_runs

app = FastAPI(title="InferenceGuard evaluation service", version="0.1.0")


class EvaluationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    logprob_abs_tolerance: float = Field(default=1e-3, ge=0, allow_inf_nan=False)
    require_token_identity: bool = True


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference: dict[str, Any]
    candidate: dict[str, Any]
    policy: EvaluationPolicy = Field(default_factory=EvaluationPolicy)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/evaluate")
def evaluate(request: EvaluationRequest) -> dict[str, Any]:
    try:
        policy = Policy(**request.policy.model_dump())
        return compare_runs(request.reference, request.candidate, policy)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
