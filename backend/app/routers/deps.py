from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from app.core.db import get_db
from app.models import User
from app.services.users import get_or_create_local_user
from app.storage import StorageBackend, get_storage


def current_user(db: Annotated[Session, Depends(get_db)]) -> User:
    return get_or_create_local_user(db)


DB = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(current_user)]
Storage = Annotated[StorageBackend, Depends(get_storage)]
