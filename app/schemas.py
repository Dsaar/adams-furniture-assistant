"""Pydantic schemas for the assistant's structured output."""

from pydantic import BaseModel, Field


class GroundedAnswer(BaseModel):
    """An answer to a customer question, based only on the store's documents."""

    answer: str = Field(
        description="One or two complete sentences answering the question, with the relevant details from the context."
    )
    sources: list[str] = Field(description="Headings of the context sections the answer uses, copied exactly.")
    answered: bool = Field(
        description="true if the context answers the question (a clear 'no' counts); false if it does not."
    )