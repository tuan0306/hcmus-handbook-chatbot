from pydantic import BaseModel, ConfigDict, Field

class AnswerGeneratorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    model: str = Field(min_length=1)
    clarification_template: str = Field(min_length=1)
    fallback_answer: str = Field(min_length=1)
    no_info_answer: str = Field(min_length=1)
