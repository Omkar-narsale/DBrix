"""Elasticsearch client configuration and safe connectivity helpers for DBrix.

All connection details are read from environment variables. Credentials and
API keys are never hardcoded or printed in logs/error messages.
"""

from dataclasses import dataclass
import os
from typing import Optional, Tuple

from elasticsearch import Elasticsearch
from elasticsearch.exceptions import ApiError, AuthenticationException, ConnectionError as ESConnectionError


DEFAULT_ES_URL = "http://localhost:9200"
DEFAULT_ES_INDEX = "dbrix_metadata"
DEFAULT_HIGH_CONFIDENCE = 0.80
DEFAULT_MEDIUM_CONFIDENCE = 0.60


@dataclass(frozen=True)
class ElasticsearchConfig:
    """Stores Elasticsearch settings loaded from environment variables."""

    url: str
    index_name: str
    api_key: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    verify_certs: bool = False
    high_confidence: float = DEFAULT_HIGH_CONFIDENCE
    medium_confidence: float = DEFAULT_MEDIUM_CONFIDENCE
    request_timeout: float = 5.0

    def __repr__(self) -> str:
        auth_mode = (
            "api_key"
            if self.api_key
            else ("basic" if self.username else "none")
        )
        return (
            f"ElasticsearchConfig(url={self.url!r}, index_name={self.index_name!r}, "
            f"auth={auth_mode!r}, high_confidence={self.high_confidence}, "
            f"medium_confidence={self.medium_confidence})"
        )


def _parse_bool(raw: str, default: bool = False) -> bool:
    value = (raw or "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_threshold(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(0.0, min(1.0, value))


def load_elasticsearch_config() -> ElasticsearchConfig:
    """Load Elasticsearch configuration from environment variables."""
    url = os.getenv("ES_URL", DEFAULT_ES_URL).strip() or DEFAULT_ES_URL
    index_name = os.getenv("ES_INDEX_NAME", DEFAULT_ES_INDEX).strip() or DEFAULT_ES_INDEX
    api_key = os.getenv("ES_API_KEY", "").strip() or None
    username = os.getenv("ES_USERNAME", "").strip() or None
    password = os.getenv("ES_PASSWORD", "").strip() or None
    verify_certs = _parse_bool(os.getenv("ES_VERIFY_CERTS", "false"), default=False)
    high = _parse_threshold("ES_HIGH_CONFIDENCE", DEFAULT_HIGH_CONFIDENCE)
    medium = _parse_threshold("ES_MEDIUM_CONFIDENCE", DEFAULT_MEDIUM_CONFIDENCE)

    if medium > high:
        medium = min(high, DEFAULT_MEDIUM_CONFIDENCE)

    return ElasticsearchConfig(
        url=url,
        index_name=index_name.lower(),
        api_key=api_key,
        username=username,
        password=password,
        verify_certs=verify_certs,
        high_confidence=high,
        medium_confidence=medium,
    )


def sanitize_es_error(error: Exception, config: Optional[ElasticsearchConfig] = None) -> str:
    """Redact credentials/API keys from Elasticsearch error messages."""
    message = str(error)
    if config:
        if config.password:
            message = message.replace(config.password, "***")
        if config.api_key:
            message = message.replace(config.api_key, "***")
    return message.splitlines()[0].strip() if message else "Elasticsearch error."


def create_elasticsearch_client(config: ElasticsearchConfig) -> Elasticsearch:
    """Create an Elasticsearch client instance without making a network call yet."""
    kwargs = {
        "hosts": [config.url],
        "verify_certs": config.verify_certs,
        "request_timeout": config.request_timeout,
        "max_retries": 1,
        "retry_on_timeout": False,
    }

    if config.api_key:
        kwargs["api_key"] = config.api_key
    elif config.username and config.password:
        kwargs["basic_auth"] = (config.username, config.password)

    return Elasticsearch(**kwargs)


def check_elasticsearch_health(
    client: Elasticsearch,
    config: Optional[ElasticsearchConfig] = None,
) -> Tuple[bool, str]:
    """Query Elasticsearch `info()` to verify connectivity and diagnose failures.

    Unlike `client.ping()`, which swallows connection errors and returns False,
    `client.info()` raises the real underlying exception (connection refused,
    timeout, authentication error, TLS error, etc.).
    """
    target = config.url if config else "configured host"
    try:
        info = client.info()
        version = (info.get("version") or {}).get("number", "unknown")
        cluster = info.get("cluster_name", "unknown")
        return True, f"Connected to Elasticsearch {version} at {target} (cluster: {cluster})."
    except AuthenticationException as exc:
        return (
            False,
            f"Elasticsearch authentication failed at {target}: {sanitize_es_error(exc, config)}. "
            "Check ES_API_KEY / ES_USERNAME / ES_PASSWORD in .env.",
        )
    except ESConnectionError as exc:
        raw = sanitize_es_error(exc, config)
        lower = raw.lower()
        if "10061" in raw or "refused" in lower:
            return (
                False,
                f"Connection refused at {target} — no Elasticsearch server is listening there.",
            )
        if "timeout" in lower or "timed out" in lower:
            return (
                False,
                f"Connection timed out waiting for Elasticsearch at {target}.",
            )
        if "ssl" in lower or "tls" in lower or "certificate" in lower:
            return (
                False,
                f"TLS/SSL error connecting to Elasticsearch at {target}: {raw}. "
                "Check http:// vs https:// and ES_VERIFY_CERTS in .env.",
            )
        return False, f"Could not connect to Elasticsearch at {target}: {raw}"
    except ApiError as exc:
        return False, f"Elasticsearch API error at {target}: {sanitize_es_error(exc, config)}"
    except Exception as exc:
        return False, f"Elasticsearch unavailable at {target}: {sanitize_es_error(exc, config)}"


def diagnose_elasticsearch(
    client: Elasticsearch,
    config: ElasticsearchConfig,
) -> dict:
    """Return structured diagnostics for `--check-search` and troubleshooting."""
    ok, message = check_elasticsearch_health(client, config)
    auth_mode = (
        "api_key"
        if config.api_key
        else ("basic" if config.username else "none")
    )
    diag = {
        "url": config.url,
        "index_name": config.index_name,
        "auth_mode": auth_mode,
        "verify_certs": config.verify_certs,
        "connected": ok,
        "message": message,
        "index_exists": False,
        "doc_count": None,
    }
    if not ok:
        return diag

    try:
        exists = bool(client.indices.exists(index=config.index_name))
        diag["index_exists"] = exists
        if exists:
            count_resp = client.count(index=config.index_name)
            diag["doc_count"] = int(count_resp.get("count", 0))
    except Exception as exc:
        diag["message"] += f" (Index inspection failed: {sanitize_es_error(exc, config)})"
    return diag
