from datetime import datetime

from pydantic import BaseModel, Field, ConfigDict

class CMMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    title: str
    summary: str | None = None
    institution: str | None = None
    creator_name: str | None = None
    creator_email: str | None = None
    source: str | None = None
    references: list[str] = Field(default_factory=list)
    history: list[str] = Field(default_factory=list)
    comment: str | None = None
    conventions: str = "PyGOM-1.0"
    created: datetime | None = None
    modified: datetime | None = None