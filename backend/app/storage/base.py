from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO


class StorageBackend(ABC):
    """Keys are POSIX-style relative paths, e.g. projects/<id>/raw/images/<img>.jpg"""

    @abstractmethod
    def put_file(self, key: str, src: Path, move: bool = False) -> None: ...

    @abstractmethod
    def put_bytes(self, key: str, data: bytes) -> None: ...

    @abstractmethod
    def open(self, key: str) -> BinaryIO: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def delete_prefix(self, prefix: str) -> None: ...

    @abstractmethod
    def local_path(self, key: str) -> Path:
        """Path usable by OpenCV/FFmpeg/trainers. Remote backends download to a cache."""

    @abstractmethod
    def staging_dir(self) -> Path: ...


def project_prefix(project_id) -> str:
    return f"projects/{project_id}"


class Keys:
    """Single place that defines the on-disk layout."""

    @staticmethod
    def raw_image(project_id, image_id, ext: str) -> str:
        return f"{project_prefix(project_id)}/raw/images/{image_id}{ext}"

    @staticmethod
    def raw_video(project_id, video_id, ext: str) -> str:
        return f"{project_prefix(project_id)}/raw/videos/{video_id}{ext}"

    @staticmethod
    def frame(project_id, video_id, image_id) -> str:
        return f"{project_prefix(project_id)}/frames/{video_id}/{image_id}.jpg"

    @staticmethod
    def thumbnail(project_id, obj_id) -> str:
        return f"{project_prefix(project_id)}/thumbnails/{obj_id}.jpg"

    SUBDIRS = ("raw/images", "raw/videos", "frames", "thumbnails", "annotations", "datasets", "checkpoints", "exports")
