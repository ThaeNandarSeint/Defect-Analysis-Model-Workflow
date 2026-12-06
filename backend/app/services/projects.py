import uuid

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.models import Dataset, DatasetImage, Job, JobStatus, Project, ProjectClass, User, Video
from app.schemas.api import ClassCreate, ClassUpdate, ProjectCreate, ProjectOut, ProjectSummary, ProjectUpdate
from app.services.errors import Conflict, Invalid, NotFound
from app.storage import Keys, StorageBackend
from app.storage.base import project_prefix

PALETTE = ["#4dabf7", "#ff8787", "#69db7c", "#ffd43b", "#da77f2", "#ffa94d", "#3bc9db", "#f783ac", "#a9e34b", "#9775fa"]
DEFAULT_DATASET = "main"


def get_project(db: Session, owner: User, project_id: uuid.UUID) -> Project:
    p = db.execute(
        select(Project).options(selectinload(Project.classes), selectinload(Project.datasets))
        .where(Project.id == project_id, Project.owner_id == owner.id)
    ).scalar_one_or_none()
    if p is None:
        raise NotFound("project not found")
    return p


def default_dataset(db: Session, project: Project) -> Dataset:
    ds = db.execute(select(Dataset).where(Dataset.project_id == project.id, Dataset.name == DEFAULT_DATASET)).scalar_one_or_none()
    if ds is None:
        ds = Dataset(project_id=project.id, name=DEFAULT_DATASET, description="Default raw image pool")
        db.add(ds)
        db.flush()
    return ds


def _counts(db: Session, ids: list[uuid.UUID]) -> dict[uuid.UUID, tuple[int, int, int]]:
    if not ids:
        return {}
    imgs = dict(db.execute(select(DatasetImage.project_id, func.count()).where(DatasetImage.project_id.in_(ids)).group_by(DatasetImage.project_id)).all())
    vids = dict(db.execute(select(Video.project_id, func.count()).where(Video.project_id.in_(ids)).group_by(Video.project_id)).all())
    cls = dict(db.execute(select(ProjectClass.project_id, func.count()).where(ProjectClass.project_id.in_(ids)).group_by(ProjectClass.project_id)).all())
    return {i: (cls.get(i, 0), imgs.get(i, 0), vids.get(i, 0)) for i in ids}


def to_summary(p: Project, counts: tuple[int, int, int]) -> ProjectSummary:
    s = ProjectSummary.model_validate(p)
    s.class_count, s.image_count, s.video_count = counts
    return s


def to_out(db: Session, p: Project) -> ProjectOut:
    counts = _counts(db, [p.id])[p.id]
    ds = next((d for d in p.datasets if d.name == DEFAULT_DATASET), None)
    out = ProjectOut.model_validate(p)
    out.class_count, out.image_count, out.video_count = counts
    out.default_dataset_id = ds.id if ds else None
    return out


def list_projects(db: Session, owner: User, include_archived: bool = False) -> list[ProjectSummary]:
    q = select(Project).where(Project.owner_id == owner.id).order_by(Project.updated_at.desc())
    if not include_archived:
        q = q.where(Project.archived.is_(False))
    projects = db.execute(q).scalars().all()
    counts = _counts(db, [p.id for p in projects])
    return [to_summary(p, counts[p.id]) for p in projects]


def create_project(db: Session, owner: User, data: ProjectCreate, storage: StorageBackend) -> Project:
    p = Project(
        owner_id=owner.id, name=data.name, description=data.description, model_type=data.model_type,
        dataset_config=data.dataset_config.model_dump(), training_config=data.training_config.model_dump(),
        extraction_config=data.extraction_config.model_dump(),
    )
    db.add(p)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise Conflict(f"a project named {data.name!r} already exists") from None
    for i, c in enumerate(data.classes):
        db.add(_class_row(p.id, i, c))
    default_dataset(db, p)
    db.commit()
    for sub in Keys.SUBDIRS:
        storage.local_path(f"{project_prefix(p.id)}/{sub}").mkdir(parents=True, exist_ok=True)
    return get_project(db, owner, p.id)


def update_project(db: Session, owner: User, project_id: uuid.UUID, data: ProjectUpdate) -> Project:
    p = get_project(db, owner, project_id)
    fields = data.model_dump(exclude_unset=True)
    for k, v in fields.items():
        if v is None and k not in {"description"}:
            continue
        setattr(p, k, v)  # nested configs are already plain dicts after model_dump
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise Conflict("a project with that name already exists") from None
    return get_project(db, owner, project_id)


def delete_project(db: Session, owner: User, project_id: uuid.UUID, storage: StorageBackend) -> None:
    p = get_project(db, owner, project_id)
    running = db.execute(
        select(func.count()).select_from(Job).where(Job.project_id == p.id, Job.status.in_([JobStatus.RUNNING, JobStatus.QUEUED]))
    ).scalar_one()
    if running:
        raise Conflict("project has queued or running jobs; cancel them first")
    db.delete(p)
    db.commit()
    storage.delete_prefix(project_prefix(project_id))


# ---- classes -------------------------------------------------------------
def _class_row(project_id: uuid.UUID, index: int, c: ClassCreate) -> ProjectClass:
    return ProjectClass(
        project_id=project_id, index=index, name=c.name, description=c.description,
        prompt_aliases=c.prompt_aliases, color=c.color or PALETTE[index % len(PALETTE)],
    )


def add_class(db: Session, project: Project, data: ClassCreate) -> ProjectClass:
    if any(c.name.lower() == data.name.lower() for c in project.classes):
        raise Conflict(f"class {data.name!r} already exists")
    next_index = max((c.index for c in project.classes), default=-1) + 1
    row = _class_row(project.id, next_index, data)
    db.add(row)
    db.commit()
    return row


def update_class(db: Session, project: Project, class_id: uuid.UUID, data: ClassUpdate) -> ProjectClass:
    row = next((c for c in project.classes if c.id == class_id), None)
    if row is None:
        raise NotFound("class not found")
    fields = data.model_dump(exclude_unset=True)
    if (name := fields.get("name")) and any(c.id != class_id and c.name.lower() == name.lower() for c in project.classes):
        raise Conflict(f"class {name!r} already exists")
    for k, v in fields.items():
        if v is None:
            continue
        if k == "prompt_aliases":
            v = [a.strip() for a in v if a.strip()]
        setattr(row, k, v)
    db.commit()
    return row


def delete_class(db: Session, project: Project, class_id: uuid.UUID) -> None:
    row = next((c for c in project.classes if c.id == class_id), None)
    if row is None:
        raise NotFound("class not found")
    from app.services.annotation import class_has_annotations  # noqa: PLC0415 - avoid import cycle

    if n := class_has_annotations(db, class_id):
        raise Conflict(f"class {row.name!r} has {n} annotation(s); relabel or reject them before deleting the class")
    db.delete(row)
    db.commit()


def ensure_classes_configured(project: Project) -> None:
    if not project.classes:
        raise Invalid("configure at least one object class first")
