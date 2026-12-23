"""Elasticsearch fuzzy entity search and intelligent schema retrieval.

Important security guarantee:
- `output/schema.json` remains the single source of truth.
- Schema retrieval ONLY selects subsets of tables/columns that already exist
  in `schema.json`. It can never grant access to unknown tables or columns.
"""

from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set

from elasticsearch import Elasticsearch

from search.elasticsearch_client import ElasticsearchConfig


@dataclass(frozen=True)
class EntityMatch:
    """Candidate database entity returned from Elasticsearch fuzzy search."""

    value: str
    table_name: str
    column_name: str
    es_score: float
    similarity: float


def compute_similarity(query_term: str, candidate: str) -> float:
    """Return a deterministic case-insensitive similarity score in [0.0, 1.0].

    Combining `SequenceMatcher` with Elasticsearch's fuzzy retrieval makes
    confidence thresholds stable regardless of index size.
    """
    a = query_term.strip().lower()
    b = candidate.strip().lower()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def search_fuzzy_entities(
    client: Elasticsearch,
    config: ElasticsearchConfig,
    term: str,
    max_results: int = 5,
) -> List[EntityMatch]:
    """Search Elasticsearch for indexed categorical entities similar to `term`."""
    cleaned = (term or "").strip()
    if len(cleaned) < 2:
        return []

    query = {
        "size": max_results,
        "query": {
            "bool": {
                "filter": [{"term": {"doc_type": "entity"}}],
                "should": [
                    {"term": {"value_lower": {"value": cleaned.lower(), "boost": 5.0}}},
                    {
                        "match": {
                            "value_text": {
                                "query": cleaned,
                                "fuzziness": "AUTO",
                                "prefix_length": 0,
                                "boost": 2.0,
                            }
                        }
                    },
                    {
                        "fuzzy": {
                            "value_lower": {
                                "value": cleaned.lower(),
                                "fuzziness": "AUTO",
                                "prefix_length": 0,
                            }
                        }
                    },
                ],
                "minimum_should_match": 1,
            }
        },
    }

    response = client.search(index=config.index_name, body=query)
    hits = response.get("hits", {}).get("hits", [])

    matches: List[EntityMatch] = []
    seen: Set[tuple[str, str, str]] = set()
    for hit in hits:
        source = hit.get("_source") or {}
        val = str(source.get("value", "")).strip()
        tbl = str(source.get("table_name", "")).strip()
        col = str(source.get("column_name", "")).strip()
        if not val or not tbl or not col:
            continue

        dedup_key = (val.lower(), tbl.lower(), col.lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        es_score = float(hit.get("_score") or 0.0)
        sim = compute_similarity(cleaned, val)
        matches.append(
            EntityMatch(
                value=val,
                table_name=tbl,
                column_name=col,
                es_score=es_score,
                similarity=sim,
            )
        )

    matches.sort(key=lambda m: (m.similarity, m.es_score), reverse=True)
    return matches


def _build_fk_adjacency(schema_data: Dict[str, Any]) -> Dict[str, Set[str]]:
    """Build an undirected graph of table connections from schema.json FKs."""
    tables = list(schema_data.get("tables", {}).keys())
    graph: Dict[str, Set[str]] = {t: set() for t in tables}

    for rel in schema_data.get("relationships", []):
        src = rel.get("from_table")
        dst = rel.get("to_table")
        if src in graph and dst in graph:
            graph[src].add(dst)
            graph[dst].add(src)
    return graph


def _find_shortest_path(
    graph: Dict[str, Set[str]],
    start: str,
    goal: str,
) -> List[str]:
    """BFS shortest path between two tables so bridge tables (e.g. orders) are included."""
    if start == goal:
        return [start]
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        for neighbor in graph.get(node, set()):
            if neighbor in visited:
                continue
            new_path = path + [neighbor]
            if neighbor == goal:
                return new_path
            visited.add(neighbor)
            queue.append(new_path)
    return []


def _expand_with_bridge_tables(
    selected_tables: Set[str],
    schema_data: Dict[str, Any],
) -> Set[str]:
    """Ensure selected tables can be JOINed by adding required bridge FK tables."""
    if len(selected_tables) <= 1:
        return set(selected_tables)

    graph = _build_fk_adjacency(schema_data)
    expanded = set(selected_tables)
    ordered = sorted(selected_tables)
    anchor = ordered[0]
    for target in ordered[1:]:
        path = _find_shortest_path(graph, anchor, target)
        expanded.update(path)
    return expanded


def _filter_schema_subset(
    schema_data: Dict[str, Any],
    selected_tables: Set[str],
) -> Dict[str, Any]:
    """Build a schema dict containing only `selected_tables` and valid FK links."""
    all_tables = schema_data.get("tables", {})
    valid_tables = {t: all_tables[t] for t in all_tables if t in selected_tables}

    if not valid_tables:
        return schema_data

    valid_rels = [
        rel
        for rel in schema_data.get("relationships", [])
        if rel.get("from_table") in valid_tables and rel.get("to_table") in valid_tables
    ]

    return {
        "database_name": schema_data.get("database_name"),
        "generated_at": schema_data.get("generated_at"),
        "table_count": len(valid_tables),
        "tables": valid_tables,
        "relationships": valid_rels,
    }


def retrieve_relevant_schema(
    client: Elasticsearch,
    config: ElasticsearchConfig,
    question: str,
    schema_data: Dict[str, Any],
    matched_tables: Optional[Set[str]] = None,
    max_hits: int = 12,
) -> Dict[str, Any]:
    """Retrieve the relevant subset of `schema.json` using Elasticsearch + FK graph.

    Falls back to the full `schema_data` if no relevant metadata matches.
    """
    all_table_names = set(schema_data.get("tables", {}).keys())
    selected: Set[str] = {t for t in (matched_tables or set()) if t in all_table_names}

    query = {
        "size": max_hits,
        "query": {
            "bool": {
                "filter": [{"terms": {"doc_type": ["table", "column"]}}],
                "should": [
                    {
                        "match": {
                            "value_text": {
                                "query": question,
                                "fuzziness": "AUTO",
                                "boost": 3.0,
                            }
                        }
                    },
                    {
                        "match": {
                            "description": {
                                "query": question,
                                "fuzziness": "AUTO",
                            }
                        }
                    },
                ],
                "minimum_should_match": 1,
            }
        },
    }

    response = client.search(index=config.index_name, body=query)
    hits = response.get("hits", {}).get("hits", [])

    for hit in hits:
        source = hit.get("_source") or {}
        tbl = str(source.get("table_name", "")).strip()
        # Ground strictly against authoritative schema.json.
        if tbl in all_table_names:
            selected.add(tbl)

    # Helpful domain hint: sales/spending/revenue questions need order_items + orders.
    q_lower = question.lower()
    if any(word in q_lower for word in ("sale", "sales", "spend", "spending", "revenue", "sold", "quantity")):
        for tbl in ("order_items", "orders"):
            if tbl in all_table_names:
                selected.add(tbl)

    if not selected:
        return schema_data

    expanded = _expand_with_bridge_tables(selected, schema_data)
    return _filter_schema_subset(schema_data, expanded)
