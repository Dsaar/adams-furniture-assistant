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



class OrderItem(BaseModel):
    sku: str = Field(description="Product SKU, e.g. SOF-001.")
    qty: int = Field(gt=0, le=20, description="Number of units.")

class DraftItem(BaseModel):
    product: str = Field(description="The product's SKU (e.g. CHR-001) or its name (e.g. Jaffa Dining Chair).")
    qty: int = Field(description="The number of units the customer asked for, even if it looks like too many.")


class OrderDraft(BaseModel):
    """The products and quantities the customer wants. Checking a draft orders nothing."""

    items: list[DraftItem] = Field(min_length=1, description="The products and quantities to check.")    


class OrderRequest(BaseModel):
    """A customer's order. Every field must come from the customer; never make one up."""

    customer_name: str = Field(min_length=2, description="The customer's full name.")
    phone: str = Field(pattern=r"^\+?[0-9][0-9 -]{7,18}$", description="The customer's phone number.")
    address: str = Field(min_length=5, description="Full delivery address, including the city.")
    items: list[OrderItem] = Field(min_length=1, description="The products and quantities to order.")



class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100, description="Conversation ID; the bot uses the Telegram chat ID.")
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    reply: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)