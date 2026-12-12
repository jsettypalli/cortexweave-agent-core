import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cortexweave_core.rag.pipelines.portfolio import http as portfolio_http
from cortexweave_core.rag.pipelines.portfolio.query_engine import _enrichment_answer

OVERLAP_QUESTION = "Show me equity overlap in my equity mutual funds"


def _overlap_context(fund_count: int = 6, stock_count: int = 15) -> dict:
    rows = []
    for fund_idx in range(fund_count):
        for stock_idx in range(stock_count):
            rows.append({
                "stock_name": f"Stock {stock_idx:02d}",
                "sector": "Financial",
                "nature": "EQUITY",
                "matched_name": f"Equity Fund {fund_idx}",
                "fund_category": "Equity",
                "portfolio_weighted_pct": 100 - stock_idx - fund_idx,
                "weighted_market_value": 1000 - stock_idx - fund_idx,
                "pct_of_fund_assets": 5,
            })
    return {
        "fund_resolution_status": {"rows": []},
        "fund_stock_holdings": {"rows": rows},
        "holder_returns": {"rows": []},
    }


def _overlap_table(include_all_table_rows: bool) -> dict:
    result = _enrichment_answer(
        "Show me overlapping stock holdings between my mutual funds as a fund overlap matrix",
        _overlap_context(),
        knowledge_base_name="kb",
        family_id="family",
        include_all_table_rows=include_all_table_rows,
    )
    assert result["intent"] == "fund_overlap_matrix"
    return result["tables"][0]


def test_fund_overlap_default_mode_is_trimmed_and_loadable():
    table = _overlap_table(include_all_table_rows=False)

    assert table["total_rows"] == 15  # 6 funds -> 15 pairs
    assert len(table["rows"]) == 10
    assert table["rows_complete"] is False
    assert table["query_ref"] == {"text": table["query_ref"]["text"], "knowledge_base_name": "kb", "family_id": "family"}
    assert all(len(row["stocks"]) <= 10 for row in table["rows"])
    assert any("open table" in warning for warning in table["warnings"])


def test_fund_overlap_full_mode_returns_all_pairs_with_complete_stocks():
    table = _overlap_table(include_all_table_rows=True)

    assert table["total_rows"] == 15
    assert len(table["rows"]) == 15
    assert table["rows_complete"] is True
    assert table["query_ref"] is None
    assert all(len(row["stocks"]) == 15 for row in table["rows"])
    assert not any("capped" in warning for warning in table["warnings"])


def test_security_exposure_full_mode_returns_all_rows():
    question = "Show me overlapping stock holdings across my mutual funds"
    context = _overlap_context(fund_count=3, stock_count=40)

    trimmed = _enrichment_answer(question, context, knowledge_base_name="kb", family_id="family")["tables"][0]
    full = _enrichment_answer(
        question, context, knowledge_base_name="kb", family_id="family", include_all_table_rows=True
    )["tables"][0]

    assert len(trimmed["rows"]) == 10
    assert trimmed["rows_complete"] is False
    assert len(full["rows"]) == 40
    assert full["rows_complete"] is True


@pytest.fixture
def full_table(monkeypatch):
    table = _overlap_table(include_all_table_rows=True)
    calls = []

    async def fake_answer(question, include_all_table_rows=False):
        calls.append((question, include_all_table_rows))
        return {"tables": [dict(table, rows=[dict(row) for row in table["rows"]])]}

    monkeypatch.setattr(portfolio_http, "answer_portfolio_query", fake_answer)
    return table, calls


def test_table_page_slices_and_marks_nested_complete(full_table):
    _, calls = full_table

    page = asyncio.run(portfolio_http.portfolio_table_page(OVERLAP_QUESTION, "fund_overlap_matrix", offset=0, limit=4))

    assert calls == [(OVERLAP_QUESTION, True)]
    assert page["total_rows"] == 15
    assert page["has_more"] is True
    assert len(page["table"]["rows"]) == 4
    assert page["table"]["rows_complete"] is False
    assert page["table"]["nested_fields"]["stocks"]["complete"] is True
    assert page["table"]["query_ref"] is None

    last = asyncio.run(portfolio_http.portfolio_table_page(OVERLAP_QUESTION, "fund_overlap_matrix", offset=12, limit=4))
    assert len(last["table"]["rows"]) == 3
    assert last["has_more"] is False
    assert last["table"]["rows_complete"] is True


def test_table_page_row_key_returns_single_row(full_table):
    table, _ = full_table
    target = table["rows"][7]

    page = asyncio.run(portfolio_http.portfolio_table_page(
        OVERLAP_QUESTION,
        "fund_overlap_matrix",
        row_key={"fund_a": target["fund_a"], "fund_b": target["fund_b"]},
    ))

    assert page["table"]["rows"] == [target]
    assert page["has_more"] is False


def test_table_page_unknown_table_raises(full_table):
    with pytest.raises(portfolio_http.TableNotFoundError):
        asyncio.run(portfolio_http.portfolio_table_page(OVERLAP_QUESTION, "no_such_table"))


def test_registered_route(full_table):
    app = FastAPI()
    portfolio_http.register_portfolio_routes(app)
    client = TestClient(app)

    ok = client.post("/portfolio/table", json={"text": OVERLAP_QUESTION, "table_id": "fund_overlap_matrix", "limit": 5})
    assert ok.status_code == 200
    assert len(ok.json()["table"]["rows"]) == 5
    assert ok.json()["has_more"] is True

    missing = client.post("/portfolio/table", json={"text": OVERLAP_QUESTION, "table_id": "nope"})
    assert missing.status_code == 404

    too_big = client.post("/portfolio/table", json={"text": OVERLAP_QUESTION, "table_id": "fund_overlap_matrix", "limit": 500})
    assert too_big.status_code == 422
