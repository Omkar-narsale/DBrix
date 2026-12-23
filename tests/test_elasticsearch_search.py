"""Tests for Phase 4 Elasticsearch integration, fuzzy matching, and schema retrieval.

Tests run cleanly without requiring a live Elasticsearch server by using an
in-memory fake ES client backed by the real `dbrix_demo` schema and entities.
A separate live MySQL test verifies PII-free approved entity extraction, and a
live Elasticsearch test runs when ES is reachable (otherwise explicitly skipped).
"""

from pathlib import Path
import sys
from unittest.mock import MagicMock

from dotenv import load_dotenv
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai import load_schema_json
from database import (
    analyze_and_validate_sql,
    create_db_engine,
    load_db_config,
    test_connection as check_db_connection,
    validate_sql_against_schema,
)
from search import (
    ElasticsearchConfig,
    build_schema_documents,
    check_elasticsearch_health,
    compute_similarity,
    create_elasticsearch_client,
    extract_approved_entity_documents,
    load_elasticsearch_config,
    normalize_question_entities,
    retrieve_relevant_schema,
    sanitize_es_error,
)
from search.index_manager import _is_pii_column, _make_doc_id


# Real entity values present in `dbrix_demo`
DBRIX_DEMO_ENTITIES = [
    ("products", "product_name", "Laptop"),
    ("products", "product_name", "Mobile"),
    ("products", "product_name", "Headphones"),
    ("products", "product_name", "Keyboard"),
    ("products", "product_name", "Monitor"),
    ("products", "category", "Electronics"),
    ("products", "category", "Accessories"),
    ("customers", "city", "Mumbai"),
    ("customers", "city", "Navi Mumbai"),
    ("customers", "city", "Pune"),
    ("customers", "city", "Thane"),
    ("orders", "order_status", "Delivered"),
    ("orders", "order_status", "Pending"),
    ("orders", "order_status", "Cancelled"),
]


class FakeElasticsearchClient:
    """In-memory stand-in simulating ES fuzzy entity & schema search responses."""

    def __init__(self, schema_data, extra_entities=None):
        self.docs = [d["_source"] for d in build_schema_documents(schema_data)]
        entities = extra_entities if extra_entities is not None else DBRIX_DEMO_ENTITIES
        for tbl, col, val in entities:
            self.docs.append(
                {
                    "doc_type": "entity",
                    "database_name": schema_data["database_name"],
                    "table_name": tbl,
                    "column_name": col,
                    "value": val,
                    "value_lower": val.lower(),
                    "value_text": val,
                    "description": f"{val} in {tbl}.{col}",
                }
            )

    def search(self, index, body):
        filters = body["query"]["bool"]["filter"]
        doc_types = set()
        for flt in filters:
            if "term" in flt and "doc_type" in flt["term"]:
                doc_types.add(flt["term"]["doc_type"])
            elif "terms" in flt and "doc_type" in flt["terms"]:
                doc_types.update(flt["terms"]["doc_type"])

        # Extract search text from the query body.
        query_text = ""
        for clause in body["query"]["bool"].get("should", []):
            if "match" in clause:
                val = next(iter(clause["match"].values()))
                query_text = val.get("query", "") if isinstance(val, dict) else str(val)
                break

        hits = []
        q_tokens = [t.lower() for t in query_text.replace(".", " ").split() if len(t) >= 2]
        for doc in self.docs:
            if doc["doc_type"] not in doc_types:
                continue

            if doc["doc_type"] == "entity":
                sim = compute_similarity(query_text, doc["value"])
                # Simulate ES AUTO fuzziness allowing reasonable edit similarity.
                if sim >= 0.55:
                    hits.append({"_score": sim * 10, "_source": doc})
            else:
                text_tokens = (
                    doc["value_text"].lower() + " " + doc["description"].lower()
                ).split()
                best = 0.0
                for qt in q_tokens:
                    for tt in text_tokens:
                        best = max(best, compute_similarity(qt, tt))
                if best >= 0.72:
                    hits.append({"_score": best * 5, "_source": doc})

        hits.sort(key=lambda h: h["_score"], reverse=True)
        size = body.get("size", 5)
        return {"hits": {"hits": hits[:size]}}


@pytest.fixture
def demo_schema():
    schema_file = PROJECT_ROOT / "output" / "schema.json"
    if schema_file.exists():
        return load_schema_json(schema_file)
    pytest.skip("output/schema.json not present.")


@pytest.fixture
def es_config():
    return ElasticsearchConfig(
        url="http://localhost:9200",
        index_name="dbrix_metadata_test",
        high_confidence=0.80,
        medium_confidence=0.60,
    )


# --- 1–5: Correct spelling, single typo, city typo, unknown brand, multi-typo ---


def test_correct_spelling_exact_match(demo_schema, es_config):
    fake_es = FakeElasticsearchClient(demo_schema)
    norm = normalize_question_entities(fake_es, es_config, "Show all Laptop sales.", demo_schema)
    assert norm.normalized_question == "Show all Laptop sales."
    assert "products" in norm.matched_tables
    assert any(c.confidence == "exact" and c.matched_value == "Laptop" for c in norm.corrections)


def test_product_typo_auto_normalized(demo_schema, es_config):
    fake_es = FakeElasticsearchClient(demo_schema)
    norm = normalize_question_entities(fake_es, es_config, "Show all lapop sales.", demo_schema)
    assert "Laptop" in norm.normalized_question
    assert norm.original_question == "Show all lapop sales."
    assert "products" in norm.matched_tables
    assert any(c.original_term == "lapop" and c.matched_value == "Laptop" and c.applied for c in norm.corrections)


def test_city_typo_auto_normalized(demo_schema, es_config):
    fake_es = FakeElasticsearchClient(demo_schema)
    norm = normalize_question_entities(fake_es, es_config, "Find customers from Mumbay.", demo_schema)
    assert "Mumbai" in norm.normalized_question
    assert "customers" in norm.matched_tables


def test_brand_not_in_db_is_not_invented(demo_schema, es_config):
    """Samsung is NOT in dbrix_demo, so DBrix must NOT invent 'Samsung'."""
    fake_es = FakeElasticsearchClient(demo_schema)
    norm = normalize_question_entities(fake_es, es_config, "Show sales of Samsng.", demo_schema)
    assert "Samsung" not in norm.normalized_question
    assert "Samsng" in norm.normalized_question
    assert "Samsng" in norm.unmatched_terms


def test_multiple_typos_in_one_question(demo_schema, es_config):
    fake_es = FakeElasticsearchClient(demo_schema)
    norm = normalize_question_entities(
        fake_es,
        es_config,
        "Show sales of lapop in Mumbay for delivred orders.",
        demo_schema,
    )
    assert "Laptop" in norm.normalized_question
    assert "Mumbai" in norm.normalized_question
    assert "Delivered" in norm.normalized_question
    assert {"products", "customers", "orders"}.issubset(norm.matched_tables)


# --- 6–8: Unknown entity, ambiguous match, normal question ---


def test_unknown_alphanumeric_entity_left_untouched(demo_schema, es_config):
    fake_es = FakeElasticsearchClient(demo_schema)
    norm = normalize_question_entities(fake_es, es_config, "Show sales of XYZ123.", demo_schema)
    assert norm.normalized_question == "Show sales of XYZ123."
    assert norm.corrections == []


def test_ambiguous_entity_triggers_disambiguation(demo_schema, es_config):
    extra = DBRIX_DEMO_ENTITIES + [
        ("products", "product_name", "SmartPhone"),
        ("products", "product_name", "SmartWatch"),
    ]
    fake_es = FakeElasticsearchClient(demo_schema, extra_entities=extra)
    chosen_called = []

    def choose_cb(amb):
        chosen_called.append(amb)
        return amb.candidates[0]

    # "Smart" / "SmartPat" sits close to both SmartPhone and SmartWatch -> ambiguous.
    norm = normalize_question_entities(
        fake_es,
        es_config,
        "Show sales of SmartX",
        demo_schema,
        choose_callback=choose_cb,
    )
    assert len(chosen_called) == 1
    assert len(chosen_called[0].candidates) >= 2
    assert norm.corrections[0].confidence == "ambiguous"
    assert norm.corrections[0].applied is True


def test_medium_confidence_requires_user_confirmation(demo_schema, es_config):
    fake_es = FakeElasticsearchClient(demo_schema)
    # "lptpz" vs "Laptop" similarity = ~0.73 (between 0.60 and 0.80 -> medium).
    assert 0.60 <= compute_similarity("lptpz", "Laptop") < 0.80
    norm_declined = normalize_question_entities(
        fake_es,
        es_config,
        "Show sales of lptpz.",
        demo_schema,
        confirm_callback=lambda _s: False,
    )
    assert "lptpz" in norm_declined.normalized_question
    assert len(norm_declined.pending_confirmations) == 1

    norm_accepted = normalize_question_entities(
        fake_es,
        es_config,
        "Show sales of lptpz.",
        demo_schema,
        confirm_callback=lambda _s: True,
    )
    assert "Laptop" in norm_accepted.normalized_question
    assert norm_accepted.corrections[0].applied is True


def test_normal_question_without_entities_unchanged(demo_schema, es_config):
    fake_es = FakeElasticsearchClient(demo_schema)
    q = "Find the total spending of each customer."
    norm = normalize_question_entities(fake_es, es_config, q, demo_schema)
    assert norm.normalized_question == q
    assert norm.corrections == []
    assert norm.unmatched_terms == []


# --- Intelligent schema retrieval & FK bridge expansion ---


def test_schema_retrieval_includes_bridge_tables_and_stays_grounded(demo_schema, es_config):
    fake_es = FakeElasticsearchClient(demo_schema)
    # Add a fake hallucinated table doc to ES to prove schema.json remains truth.
    fake_es.docs.append(
        {
            "doc_type": "table",
            "table_name": "hacked_secret_table",
            "column_name": "",
            "value": "hacked_secret_table",
            "value_lower": "hacked_secret_table",
            "value_text": "laptop sales hacked",
            "description": "laptop sales hacked_secret_table",
        }
    )
    subset = retrieve_relevant_schema(
        fake_es,
        es_config,
        question="Find total sales for Laptop",
        schema_data=demo_schema,
        matched_tables={"products"},
    )
    table_names = set(subset["tables"].keys())
    assert "products" in table_names
    assert "order_items" in table_names
    assert "orders" in table_names  # bridge table added automatically
    assert "hacked_secret_table" not in table_names  # strictly grounded in schema.json


# --- Security & indexing hygiene ---


def test_pii_columns_blocked_and_doc_ids_deterministic():
    assert _is_pii_column("email") is True
    assert _is_pii_column("customer_name") is True
    assert _is_pii_column("password_hash") is True
    assert _is_pii_column("product_name") is False
    assert _is_pii_column("city") is False

    id1 = _make_doc_id("entity", "products", "product_name", "Laptop")
    id2 = _make_doc_id("entity", "products", "product_name", "laptop")
    assert id1 == id2


def test_sanitize_es_error_redacts_secrets():
    cfg = ElasticsearchConfig(
        url="http://localhost:9200",
        index_name="dbrix_metadata",
        api_key="my_es_secret_key",
        password="my_es_password",
    )
    msg = sanitize_es_error(Exception("auth failed key=my_es_secret_key pw=my_es_password"), cfg)
    assert "my_es_secret_key" not in msg
    assert "my_es_password" not in msg


# --- 9: Elasticsearch unavailable graceful handling ---


def test_unavailable_elasticsearch_handled_gracefully():
    cfg = ElasticsearchConfig(
        url="http://127.0.0.1:19299",  # closed port
        index_name="dbrix_metadata",
        request_timeout=1.0,
    )
    client = create_elasticsearch_client(cfg)
    try:
        ok, msg = check_elasticsearch_health(client, cfg)
        assert ok is False
        assert "refused" in msg.lower() or "timed out" in msg.lower() or "connect" in msg.lower()
    finally:
        client.close()


def test_connected_elasticsearch_health_reports_version_and_cluster():
    cfg = ElasticsearchConfig(url="http://localhost:9200", index_name="dbrix_metadata")
    mock_client = MagicMock()
    mock_client.info.return_value = {
        "cluster_name": "docker-cluster",
        "version": {"number": "8.17.4"},
    }
    ok, msg = check_elasticsearch_health(mock_client, cfg)
    assert ok is True
    assert "8.17.4" in msg
    assert "docker-cluster" in msg


# --- 10 & 11: Existing Phase 3 SELECT & unsafe SQL still enforced ---


def test_phase3_validation_still_enforced_after_normalization(demo_schema, es_config):
    fake_es = FakeElasticsearchClient(demo_schema)
    norm = normalize_question_entities(fake_es, es_config, "Show all lapop sales.", demo_schema)
    assert "Laptop" in norm.normalized_question

    valid_sql = "SELECT product_name, price FROM products WHERE product_name = 'Laptop';"
    res = analyze_and_validate_sql(valid_sql)
    assert res.is_valid
    assert validate_sql_against_schema(res.parsed_ast, demo_schema).is_valid

    unsafe_sql = "DELETE FROM products WHERE product_name = 'Laptop';"
    assert not analyze_and_validate_sql(unsafe_sql).is_valid


# --- Live MySQL test: approved non-PII entity extraction ---


def test_live_dbrix_demo_entity_extraction_excludes_pii(demo_schema):
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        pytest.skip(".env not present.")
    load_dotenv(env_file)
    db_config = load_db_config()
    engine = create_db_engine(db_config)
    try:
        ok, info = check_db_connection(engine, db_config)
        if not ok:
            pytest.skip(f"MySQL unavailable: {info}")

        docs, skipped = extract_approved_entity_documents(engine, demo_schema, db_config)
        indexed_cols = {(d["_source"]["table_name"], d["_source"]["column_name"]) for d in docs}
        indexed_values = {d["_source"]["value"] for d in docs}

        assert ("products", "product_name") in indexed_cols
        assert ("customers", "city") in indexed_cols
        assert ("customers", "email") not in indexed_cols
        assert ("customers", "customer_name") not in indexed_cols
        assert "Laptop" in indexed_values
        assert "Mumbai" in indexed_values
        assert "Rahul Sharma" not in indexed_values
        assert any("customers.email" in s for s in skipped)
        assert any("customers.customer_name" in s for s in skipped)
    finally:
        engine.dispose()


# --- Live Elasticsearch test (skipped if ES server is not running) ---


def test_live_elasticsearch_server_sync_and_fuzzy():
    env_file = PROJECT_ROOT / ".env"
    schema_file = PROJECT_ROOT / "output" / "schema.json"
    if env_file.exists():
        load_dotenv(env_file)
    es_cfg = load_elasticsearch_config()
    client = create_elasticsearch_client(es_cfg)
    try:
        ok, msg = check_elasticsearch_health(client, es_cfg)
        if not ok:
            pytest.skip(f"Live Elasticsearch server not running: {msg}")
        if not schema_file.exists():
            pytest.skip("output/schema.json not present.")
        from search import sync_metadata_and_entities

        schema_data = load_schema_json(schema_file)
        db_cfg = load_db_config()
        engine = create_db_engine(db_cfg)
        try:
            report = sync_metadata_and_entities(client, es_cfg, engine, schema_data, db_cfg)
            assert report.success, report.error
            norm = normalize_question_entities(client, es_cfg, "Show all lapop sales.", schema_data)
            assert "Laptop" in norm.normalized_question
        finally:
            engine.dispose()
    finally:
        client.close()
