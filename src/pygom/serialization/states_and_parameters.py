from pydantic import BaseModel, Field

class ScientificVariable(BaseModel):
    name: str
    standard_name: str | None = None
    long_name: str | None = None
    description: str | None = None
    units: str | None = None
    symbol: str | None = None


class StateDefinition(ScientificVariable):
    initial_value: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None


class ParameterDefinition(ScientificVariable):
    value: float | None = None
    expression: str | None = None
    distribution: str | None = None
    citation: str | None = None

