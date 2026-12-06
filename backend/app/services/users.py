from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import User

LOCAL_USERNAME = "local"


def get_or_create_local_user(db: Session) -> User:
    """Single-user local mode. Auth (Phase 5+/prod) replaces this dependency."""
    user = db.execute(select(User).where(User.username == LOCAL_USERNAME)).scalar_one_or_none()
    if user is None:
        user = User(username=LOCAL_USERNAME, display_name="Local user")
        db.add(user)
        db.commit()
    return user
