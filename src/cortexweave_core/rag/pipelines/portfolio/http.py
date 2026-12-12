"""HTTP access to full portfolio tables.

The agent tool sends a trimmed table to the chat (a few rows, nested lists cut
short) so the model's context stays small, and marks it incomplete with a
``query_ref``. A chat front end can load the full table through this route: it
re-runs the same question through the deterministic query engine with every row
and complete nested lists, then returns one page of it. No model call is made.

The route always answers for the agent's own configured knowledge base and
family (RAG_KNOWLEDGE_BASE_NAME / RAG_FAMILY_ID); the caller only sends the
question text and the table id.

Usage in an agent app's ``main.py``::

    from cortexweave_core.rag.pipelines.portfolio.http import register_portfolio_routes
    register_portfolio_routes(app)
"""

from typing import Any

from cortexweave_core.rag.pipelines.portfolio.query_engine import answer_portfolio_query

MAX_QUESTION_CHARS = 2048
DEFAULT_PAGE_SIZE = 25
MAX_PAGE_SIZE = 100


class TableNotFoundError(LookupError):
    """The question does not produce a table with the requested id."""


def _list_fields(table: dict[str, Any]) -> list[str]:
    return [
        str(column.get("key"))
        for column in table.get("columns") or []
        if isinstance(column, dict) and column.get("type") == "list" and column.get("key")
    ]


def _matches_row_key(row: dict[str, Any], row_key: dict[str, Any]) -> bool:
    return all(row.get(key) == value for key, value in row_key.items())


async def portfolio_table_page(
    question: str,
    table_id: str,
    offset: int = 0,
    limit: int = DEFAULT_PAGE_SIZE,
    row_key: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one page of the full table ``table_id`` produced by ``question``.

    With ``row_key`` the page holds only the matching row(s). Nested list columns
    are always complete. Raises ``TableNotFoundError`` if the question does not
    produce that table.
    """
    result = await answer_portfolio_query(question, include_all_table_rows=True)
    table = next(
        (
            candidate
            for candidate in result.get("tables") or []
            if isinstance(candidate, dict) and candidate.get("id") == table_id
        ),
        None,
    )
    if table is None:
        raise TableNotFoundError(f"Table '{table_id}' is not available for this question.")

    all_rows = [row for row in table.get("rows") or [] if isinstance(row, dict)]
    if row_key:
        page_rows = [row for row in all_rows if _matches_row_key(row, row_key)]
        offset = 0
        has_more = False
    else:
        page_rows = all_rows[offset : offset + limit]
        has_more = offset + len(page_rows) < len(all_rows)

    declared = table.get("nested_fields") or {}
    page_table = dict(table)
    page_table["rows"] = page_rows
    page_table["rows_complete"] = not has_more
    page_table["total_rows"] = len(all_rows)
    page_table["nested_fields"] = {
        field: {**(declared.get(field) or {}), "complete": True}
        for field in _list_fields(table)
    }
    page_table["query_ref"] = None
    return {
        "table": page_table,
        "offset": offset,
        "limit": limit,
        "total_rows": len(all_rows),
        "has_more": has_more,
    }


def register_portfolio_routes(app: Any, prefix: str = "/portfolio") -> None:
    """Add ``POST {prefix}/table`` to a FastAPI app."""
    from fastapi import APIRouter, HTTPException
    from pydantic import BaseModel, Field

    class TablePageRequest(BaseModel):
        text: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
        table_id: str = Field(min_length=1, max_length=100)
        offset: int = Field(default=0, ge=0)
        limit: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE)
        row_key: dict[str, Any] | None = None

    router = APIRouter(prefix=prefix, tags=["portfolio"])

    @router.post("/table")
    async def table_page(request: TablePageRequest) -> dict[str, Any]:
        try:
            return await portfolio_table_page(
                request.text,
                request.table_id,
                offset=request.offset,
                limit=request.limit,
                row_key=request.row_key,
            )
        except TableNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    app.include_router(router)
