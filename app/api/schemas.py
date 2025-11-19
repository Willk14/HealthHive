from __future__ import annotations

from typing import Any, Optional, Sequence
from pydantic import BaseModel, Field


# Workflow
class WorkflowRunCreate(BaseModel):
    workflow_name: str
    input: dict[str, Any] | None = None
    trace_id: str | None = None


class WorkflowRunRead(BaseModel):
    id: int
    workflow_name: str
    status: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    input: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    error: str | None = None
    trace_id: str | None = None

    model_config = dict(from_attributes=True)


class WorkflowStepCreate(BaseModel):
    run_id: int
    name: str
    agent_type: str
    order_index: int = 0
    input: dict[str, Any] | None = None


class WorkflowStepRead(BaseModel):
    id: int
    run_id: int
    name: str
    agent_type: str
    status: str
    order_index: int
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    input: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    error: str | None = None

    model_config = dict(from_attributes=True)


# Service call logging
class ServiceCallLogCreate(BaseModel):
    service_name: str
    operation: str
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    status_code: int | None = None
    error: str | None = None
    duration_ms: int | None = None
    run_id: int | None = None
    step_id: int | None = None


class ServiceCallLogRead(BaseModel):
    id: int
    service_name: str
    operation: str
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    status_code: int | None = None
    error: str | None = None
    duration_ms: int | None = None
    created_at: Optional[str] = None
    run_id: int | None = None
    step_id: int | None = None

    model_config = dict(from_attributes=True)


# RAG I/O
class DocumentChunkIn(BaseModel):
    document_id: str
    content: str
    embedding: Sequence[float] = Field(min_length=1)
    metadata: dict[str, Any] | None = None


class DocumentChunkOut(BaseModel):
    id: int
    document_id: str
    content: str
    metadata: dict[str, Any] | None = None

    model_config = dict(from_attributes=True)


class SimilarityQuery(BaseModel):
    query_embedding: Sequence[float] = Field(min_length=1)
    top_k: int = 5
    document_id: str | None = None


class SimilarityResult(BaseModel):
    id: int
    document_id: str
    content: str
    metadata: dict[str, Any] | None = None
    score: float
    distance: float
