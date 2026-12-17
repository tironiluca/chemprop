from dataclasses import dataclass, field
import os
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings, read once from environment variables."""

    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("CHEMPROP_UI_DATA_DIR", "./chemprop-ui-data"))
    )
    # When set, every API call needs this token (cookie set by /api/auth/login, or a Bearer header).
    token: str | None = field(default_factory=lambda: os.environ.get("CHEMPROP_UI_TOKEN") or None)
    # How many chemprop processes may run at the same time.
    max_concurrent_jobs: int = field(
        default_factory=lambda: max(1, _env_int("CHEMPROP_UI_MAX_JOBS", 1))
    )
    max_upload_mb: int = field(default_factory=lambda: _env_int("CHEMPROP_UI_MAX_UPLOAD_MB", 200))
    # Built Angular app; served at / when the folder exists.
    static_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "CHEMPROP_UI_STATIC_DIR",
                Path(__file__).resolve().parents[2] / "frontend" / "dist" / "frontend" / "browser",
            )
        )
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "chemprop-ui.sqlite3"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.datasets_dir, self.models_dir, self.jobs_dir):
            d.mkdir(parents=True, exist_ok=True)
