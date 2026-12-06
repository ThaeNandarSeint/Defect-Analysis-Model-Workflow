from functools import lru_cache

from app.core.config import get_settings
from app.storage.base import Keys, StorageBackend
from app.storage.local import LocalStorage


@lru_cache
def get_storage() -> StorageBackend:
    s = get_settings()
    if s.storage_backend == "local":
        return LocalStorage(s.storage_root)
    # Production object storage (S3/MinIO) plugs in here behind the same interface.
    raise ValueError(f"unsupported storage backend: {s.storage_backend}")


__all__ = ["Keys", "StorageBackend", "get_storage"]
