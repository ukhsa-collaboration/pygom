from typing import Any
from enum import Enum

from pydantic import BaseModel, Field

from .metadata import CMMetadata
from .epidemiology import EpiMetadata
from .states_and_parameters import StateDefinition, ParameterDefinition
from .event import EventDefinition

SCHEMA_VERSION = "1.0.0"

class ModelKind(str, Enum):
    DETERMINISTIC_ODE = "deterministic_ode"
    STOCHASTIC = "stochastic"
    HYBRID = "hybrid"

class CompartmentalModel(BaseModel):
    schema_version: str = SCHEMA_VERSION
    model_kind: ModelKind = ModelKind.DETERMINISTIC_ODE
    metadata: CMMetadata
    epidemiology: EpiMetadata
    states: list[StateDefinition]
    parameters: list[ParameterDefinition]
    derived_parameters: list[ParameterDefinition]
    events: list[EventDefinition]
    extensions: dict[str, Any] = Field(default_factory=dict)

__all__ = [
    SCHEMA_VERSION,
    CompartmentalModel
]