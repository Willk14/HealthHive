from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Iterable, Optional, Sequence

from sqlalchemy import BigInteger, JSON, String, Text, text, Integer, DateTime, ForeignKey
from sqlalchemy.sql import func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from pgvector.sqlalchemy import Vector

from app.config import settings
from app.core.utils import get_logger
from app.core.exceptions import DatabaseError


logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


class WorkflowRun(Base):
    __tablename__ = "workflow_runs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    workflow_name: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="queued")
    started_at: Mapped[Any] = mapped_column(DateTime(timezone=True), server_default=func.now())
    completed_at: Mapped[Any | None] = mapped_column(DateTime(timezone=True), nullable=True)
    input: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    output: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    trace_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)


class WorkflowStep(Base):
    __tablename__ = "workflow_steps"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    agent_type: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="queued")
    order_index: Mapped[int] = mapped_column(Integer, default=0)
    started_at: Mapped[Any] = mapped_column(DateTime(timezone=True), server_default=func.now())
    completed_at: Mapped[Any | None] = mapped_column(DateTime(timezone=True), nullable=True)
    input: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    output: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class ServiceCallLog(Base):
    __tablename__ = "service_call_logs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("workflow_runs.id", ondelete="SET NULL"), nullable=True, index=True)
    step_id: Mapped[int | None] = mapped_column(ForeignKey("workflow_steps.id", ondelete="SET NULL"), nullable=True, index=True)
    service_name: Mapped[str] = mapped_column(String(64), index=True)
    operation: Mapped[str] = mapped_column(String(64))
    request: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    response: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[Any] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(String(128), index=True)
    content: Mapped[str] = mapped_column(Text)
    metadata: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(settings.embedding_dim), nullable=False)


_engine: AsyncEngine | None = None
_Session: async_sessionmaker[AsyncSession] | None = None


def _create_engine() -> AsyncEngine:
    try:
        engine = create_async_engine(
            settings.database_url,
            echo=settings.sql_echo,
            pool_pre_ping=True,
            pool_size=settings.pool_size,
        )
        return engine
    except Exception as e:
        raise DatabaseError(f"Failed to create engine: {e}") from e


def engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = _create_engine()
    return _engine


def session_factory() -> async_sessionmaker[AsyncSession]:
    global _Session
    if _Session is None:
        _Session = async_sessionmaker(engine(), expire_on_commit=False)
    return _Session


@asynccontextmanager
async def get_session() -> Iterable[AsyncSession]:
    Session = session_factory()
    async with Session() as sess:  # type: ignore[call-arg]
        try:
            yield sess
        except Exception:
            await sess.rollback()
            raise
        finally:
            await sess.close()


async def _ensure_extension(sess: AsyncSession) -> None:
    if not settings.pgvector_enabled:
        return
    await sess.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))


async def _create_schema_objects() -> None:
    async with engine().begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def _ensure_vector_index(sess: AsyncSession) -> None:
    if not settings.pgvector_enabled:
        return
    # Use IVF Flat index for scalable similarity search
    # Note: lists parameter can be tuned based on dataset size
    create_idx_sql = text(
        """
        CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding
        ON document_chunks
        USING ivfflat (embedding vector_l2_ops)
        WITH (lists = 100);
        """
    )
    await sess.execute(create_idx_sql)


async def init_db() -> None:
    logger.info("Initializing database and pgvector setup...")
    async with get_session() as sess:
        await _ensure_extension(sess)
        await sess.commit()
    await _create_schema_objects()
    async with get_session() as sess:
        await _ensure_vector_index(sess)
        await sess.commit()
    logger.info("Database initialized.")


async def upsert_chunks(
    *,
    chunks: Sequence[dict[str, Any]],
) -> int:
    """
    Upsert chunks into the store.
    Required keys per chunk: document_id:str, content:str, embedding: Sequence[float]
    Optional: metadata: dict
    Returns number of rows written.
    """
    if not chunks:
        return 0

    required = {"document_id", "content", "embedding"}
    rows: list[DocumentChunk] = []
    for ch in chunks:
        if not required.issubset(ch):
            missing = required - set(ch)
            raise DatabaseError(f"Chunk missing required fields: {missing}")
        emb = ch["embedding"]
        if not isinstance(emb, Sequence) or len(emb) != settings.embedding_dim:
            raise DatabaseError(
                f"Embedding length {len(emb) if isinstance(emb, Sequence) else 'N/A'} does not match configured dim {settings.embedding_dim}"
            )
        rows.append(
            DocumentChunk(
                document_id=str(ch["document_id"]),
                content=str(ch["content"]),
                metadata=ch.get("metadata"),
                embedding=list(map(float, emb)),
            )
        )

    async with get_session() as sess:
        sess.add_all(rows)
        await sess.commit()
    return len(rows)


async def create_workflow_run(*, workflow_name: str, input: dict[str, Any] | None = None, trace_id: str | None = None) -> dict[str, Any]:
    async with get_session() as sess:
        run = WorkflowRun(workflow_name=workflow_name, status="running", input=input, trace_id=trace_id)
        sess.add(run)
        await sess.flush()
        await sess.commit()
        return {"id": run.id, "workflow_name": run.workflow_name, "status": run.status, "trace_id": run.trace_id}


async def complete_workflow_run(*, run_id: int, status: str, output: dict[str, Any] | None = None, error: str | None = None) -> None:
    async with get_session() as sess:
        await sess.execute(
            text(
                "UPDATE workflow_runs SET status=:status, output=:output, error=:error, completed_at=NOW() WHERE id=:id"
            ),
            {"status": status, "output": output, "error": error, "id": run_id},
        )
        await sess.commit()


async def create_step(*, run_id: int, name: str, agent_type: str, order_index: int, input: dict[str, Any] | None = None) -> dict[str, Any]:
    async with get_session() as sess:
        step = WorkflowStep(
            run_id=run_id,
            name=name,
            agent_type=agent_type,
            order_index=order_index,
            status="running",
            input=input,
        )
        sess.add(step)
        await sess.flush()
        await sess.commit()
        return {"id": step.id, "run_id": step.run_id, "name": step.name, "status": step.status}


async def complete_step(*, step_id: int, status: str, output: dict[str, Any] | None = None, error: str | None = None) -> None:
    async with get_session() as sess:
        await sess.execute(
            text(
                "UPDATE workflow_steps SET status=:status, output=:output, error=:error, completed_at=NOW() WHERE id=:id"
            ),
            {"status": status, "output": output, "error": error, "id": step_id},
        )
        await sess.commit()


async def log_service_call(
    *,
    service_name: str,
    operation: str,
    request: dict[str, Any] | None = None,
    response: dict[str, Any] | None = None,
    status_code: int | None = None,
    error: str | None = None,
    duration_ms: int | None = None,
    run_id: int | None = None,
    step_id: int | None = None,
) -> int:
    async with get_session() as sess:
        rec = ServiceCallLog(
            run_id=run_id,
            step_id=step_id,
            service_name=service_name,
            operation=operation,
            request=request,
            response=response,
            status_code=status_code,
            error=error,
            duration_ms=duration_ms,
        )
        sess.add(rec)
        await sess.flush()
        await sess.commit()
        return int(rec.id)


async def similarity_search(
    *,
    query_embedding: Sequence[float],
    top_k: int = 5,
    document_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    if not isinstance(query_embedding, Sequence) or len(query_embedding) != settings.embedding_dim:
        raise DatabaseError(
            f"Query embedding length {len(query_embedding) if isinstance(query_embedding, Sequence) else 'N/A'} does not match dim {settings.embedding_dim}"
        )

    where_sql = "WHERE document_id = :doc_id" if document_id else ""
    sql = text(
        f"""
        SELECT id, document_id, content, metadata, embedding <-> :query_emb AS distance
        FROM document_chunks
        {where_sql}
        ORDER BY embedding <-> :query_emb
        LIMIT :k
        """
    )

    params: dict[str, Any] = {"query_emb": list(map(float, query_embedding)), "k": int(top_k)}
    if document_id:
        params["doc_id"] = document_id

    async with get_session() as sess:
        result = await sess.execute(sql, params)
        rows = result.mappings().all()

    return [
        {
            "id": r["id"],
            "document_id": r["document_id"],
            "content": r["content"],
            "metadata": r.get("metadata"),
            "score": float(1.0 / (1.0 + float(r["distance"]))),  # convert distance to a bounded score
            "distance": float(r["distance"]),
        }
        for r in rows
    ]
