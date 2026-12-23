"""Elasticsearch search & intelligent schema retrieval package for DBrix."""

from search.elasticsearch_client import (
    ElasticsearchConfig,
    check_elasticsearch_health,
    create_elasticsearch_client,
    diagnose_elasticsearch,
    load_elasticsearch_config,
    sanitize_es_error,
)
from search.entity_normalizer import (
    AmbiguousMatch,
    EntityCorrection,
    NormalizedQuestion,
    extract_candidate_terms,
    normalize_question_entities,
)
from search.fuzzy_search import (
    EntityMatch,
    compute_similarity,
    retrieve_relevant_schema,
    search_fuzzy_entities,
)
from search.index_manager import (
    IndexSyncReport,
    build_schema_documents,
    ensure_index_exists,
    extract_approved_entity_documents,
    sync_metadata_and_entities,
)

__all__ = [
    "ElasticsearchConfig",
    "load_elasticsearch_config",
    "create_elasticsearch_client",
    "check_elasticsearch_health",
    "diagnose_elasticsearch",
    "sanitize_es_error",
    "IndexSyncReport",
    "ensure_index_exists",
    "build_schema_documents",
    "extract_approved_entity_documents",
    "sync_metadata_and_entities",
    "EntityMatch",
    "compute_similarity",
    "search_fuzzy_entities",
    "retrieve_relevant_schema",
    "EntityCorrection",
    "AmbiguousMatch",
    "NormalizedQuestion",
    "extract_candidate_terms",
    "normalize_question_entities",
]
