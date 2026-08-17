from enum import Enum

from pydantic import BaseModel, Field

class TransitionType(str, Enum):
    BETWEEN_STATES = "between_states"
    BIRTH = "birth"
    DEATH = "death"
    EXTERNAL = "external"

class TransitionDefinition(BaseModel):
    """
    Direct representation of pygom.model.Transition
    """

    id: str | None = None
    name: str | None = None
    transition_type: TransitionType
    origin: str | None = None
    destination: str | None = None
    magnitude: float = 1.0
    equation: str | None = None

class EventDefinition(BaseModel):
    """
    Direct representation of pygom.model.Event
    """
    name: str | None = None
    rate: str

    transitions: list[TransitionDefinition] = Field(
        min_length=1
    )

    description: str | None = None
