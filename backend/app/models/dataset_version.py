"""Phase 3: immutable dataset versions."""
import enum
import uuid

from sqlalchemy import ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, JSONType, Timestamps, UUIDPk
from app.models.entities import _enum


class DatasetVersionStatus(str, enum.Enum):
    BUILDING = "building"  # manifest frozen, exports being written
    READY = "ready"
    FAILED = "failed"


class DatasetVersion(UUIDPk, Timestamps, Base):
    """A frozen snapshot: which images, which approved boxes, which split. The manifest (in storage) is the
    source of truth for exports; the DB row keeps the hash, the config used, and the report."""
    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("project_id", "version", name="uq_dataset_versions_project_version"),
        # Same content twice is the same version: rebuilding is idempotent.
        UniqueConstraint("project_id", "manifest_hash", name="uq_dataset_versions_project_hash"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"), index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[DatasetVersionStatus] = mapped_column(
        _enum(DatasetVersionStatus, "dataset_version_status"), default=DatasetVersionStatus.BUILDING, nullable=False)
    manifest_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    config: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    class_snapshot: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    counts: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    report: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    exports: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)  # format -> {files, bytes, path}
    error: Mapped[str | None] = mapped_column(Text)
