"""Safe MySQL connection management using SQLAlchemy and PyMySQL."""

from dataclasses import dataclass
import os
from typing import Tuple

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError, SQLAlchemyError


PLACEHOLDER_VALUES = {
    "your_password_here",
    "your_database_name",
}


@dataclass(frozen=True)
class DatabaseConfig:
    """Holds MySQL connection settings loaded from environment variables.

    `repr=False` on password prevents it from accidentally appearing in
    logs, tracebacks, or debug output.
    """

    host: str
    port: int
    user: str
    password: str
    database: str

    def __repr__(self) -> str:
        return (
            f"DatabaseConfig(host={self.host!r}, port={self.port!r}, "
            f"user={self.user!r}, password='***', database={self.database!r})"
        )


def _get_required_env(name: str) -> str:
    """Read a required environment variable and reject missing or empty values."""
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(
            f"Missing required environment variable '{name}'. "
            "Check your .env file (use .env.example as a template)."
        )
    if value in PLACEHOLDER_VALUES:
        raise ValueError(
            f"Environment variable '{name}' still contains a placeholder value. "
            "Update your .env file with your real MySQL settings."
        )
    return value


def load_db_config() -> DatabaseConfig:
    """Load and validate MySQL settings from environment variables."""
    host = _get_required_env("DB_HOST")
    user = _get_required_env("DB_USER")
    password = _get_required_env("DB_PASSWORD")
    database = _get_required_env("DB_NAME")

    port_raw = os.getenv("DB_PORT", "3306").strip()
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(
            f"DB_PORT must be a valid integer, got '{port_raw}'."
        ) from exc

    if not (1 <= port <= 65535):
        raise ValueError(f"DB_PORT must be between 1 and 65535, got {port}.")

    return DatabaseConfig(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
    )


def create_db_engine(config: DatabaseConfig) -> Engine:
    """Create a SQLAlchemy Engine for MySQL using the PyMySQL driver.

    Using URL.create() safely encodes special characters in passwords
    (such as @, #, :, or /) and avoids unsafe manual string formatting.
    """
    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=config.user,
        password=config.password,
        host=config.host,
        port=config.port,
        database=config.database,
        query={"charset": "utf8mb4"},
    )

    return create_engine(
        connection_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 10},
    )


def _sanitize_error_message(error: Exception, config: DatabaseConfig) -> str:
    """Remove the password from any error text before displaying it."""
    message = str(error)
    if config.password:
        message = message.replace(config.password, "***")
    return message


def test_connection(engine: Engine, config: DatabaseConfig) -> Tuple[bool, str]:
    """Run a read-only check against MySQL to confirm connectivity.

    Returns:
        (True, active_database_name) on success
        (False, safe_error_message) on failure
    """
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
            active_db = connection.execute(text("SELECT DATABASE()")).scalar()
            if not active_db:
                return False, "Connected, but no active database is selected."
            return True, str(active_db)
    except OperationalError as exc:
        safe_msg = _sanitize_error_message(exc.orig or exc, config)
        return False, f"MySQL operational error: {safe_msg}"
    except SQLAlchemyError as exc:
        safe_msg = _sanitize_error_message(exc, config)
        return False, f"Database error: {safe_msg}"
