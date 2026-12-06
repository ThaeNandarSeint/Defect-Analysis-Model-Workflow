import os
from pathlib import Path

import pytest

# Configure before app import: SQLite + tmp storage so tests need no Postgres.
_TMP = Path(os.environ.get("CVF_TEST_DIR", "/tmp/cvf-tests"))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CVF_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("CVF_STORAGE_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("CVF_LOG_JSON", "false")
    from app.core import config, db
    from app import storage

    config.get_settings.cache_clear()
    storage.get_storage.cache_clear()
    engine = db.init_engine()
    from app.models import Base

    Base.metadata.create_all(engine)
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c
