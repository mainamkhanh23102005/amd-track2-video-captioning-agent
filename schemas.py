from pydantic import BaseModel, Field


FORMAL_GUIDANCE = "Professional, objective, factual tone. No jokes, no slang, no exclamation marks."
SARCASTIC_GUIDANCE = "Dry, ironic, lightly mocking tone. Understated wit and deadpan delivery - clever, not cruel."
HUMOROUS_TECH_GUIDANCE = (
    "Funny caption with a technology, programming, hardware, or software reference or joke tied to what's actually on screen."
)
HUMOROUS_NON_TECH_GUIDANCE = (
    "Funny, everyday humour with zero technical jargon - silly, relatable, the kind of joke anyone would get."
)


class StyledCaptions(BaseModel):
    formal: str = Field(description=FORMAL_GUIDANCE)
    sarcastic: str = Field(description=SARCASTIC_GUIDANCE)
    humorous_tech: str = Field(description=HUMOROUS_TECH_GUIDANCE)
    humorous_non_tech: str = Field(description=HUMOROUS_NON_TECH_GUIDANCE)


class CaptionResult(BaseModel):
    task_id: str
    captions: StyledCaptions


class StyleScore(BaseModel):
    accuracy: float = Field(ge=0.0, le=1.0, description="How faithfully the caption reflects the video content, 0-1.")
    style_match: float = Field(ge=0.0, le=1.0, description="How well the caption matches the requested tone, 0-1.")


class CaptionScores(BaseModel):
    formal: StyleScore
    sarcastic: StyleScore
    humorous_tech: StyleScore
    humorous_non_tech: StyleScore
