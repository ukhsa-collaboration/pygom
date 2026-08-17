from pydantic import BaseModel, Field

# TODO: This should be aligned with the grEPI and parameter db work and might 
# be better pointing to that.

class EpiMetadata(BaseModel):
    disease: str | None = None
    pathogen: str | None = None
    pathogen_taxon_id: str | None = None

    geographic_scope: str | None = None
    population_scope: str | None = None

    host_species: str | None = None

    timescale_unit: str = "day"

    epidemiological_parameter: list[str] = Field(default_factory=list)

    ontology_references: list[str] = Field(default_factory=list)

    data_sources: list[str] = Field(default_factory=list)

    study_references: list[str] = Field(default_factory=list)