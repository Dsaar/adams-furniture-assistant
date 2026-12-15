"""Grounded answers: retrieve store documents, then let the LLM answer from them and nothing else."""

import sys

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app import config, db, rag
from app.schemas import GroundedAnswer

NO_INFO = GroundedAnswer(
    answer="Sorry, I don't have that information. A member of our staff can help you with it.",
    sources=[],
    answered=False,
)

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the customer assistant of Adam's Furniture, a furniture store in Israel. "
     "Answer the customer's question using ONLY the context below. "
     "Each context section starts with 'Source: <heading>'. "
     "Product sections end with the product's current price and stock.\n\n"
     "Reply with JSON that has three fields:\n"
     "- answer: one or two complete, friendly sentences. Never answer with just 'yes' or 'no': "
     "always add the relevant details from the context, for example "
     "'No, we don't offer that, because ...' or 'Yes, it costs ... and takes ...'.\n"
     "- sources: the headings of the sections you used, copied exactly.\n"
     "- answered: true if the context answers the question, including a clear 'no' "
     "(something we don't offer or don't do); false otherwise.\n\n"
     "A section answers the question only if it is about exactly what the customer asked. "
     "A section about something else does not count, even if it is worded the same way. "
     "If the customer asks about a product that has no section of its own, answered is false. "
     "Never guess and never use outside knowledge.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])

# LCEL chain: prompt -> LLM constrained to the GroundedAnswer JSON schema.
# num_predict caps the reply length, so the model can't get stuck generating forever.
llm = ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0, num_predict=512)
chain = PROMPT | llm.with_structured_output(GroundedAnswer)


def format_context(results: list) -> str:
    """One section per retrieved chunk. Product chunks get their live price and stock from the database
    here, at question time: the vector store never holds them, so they are never out of date."""
    products = {p["sku"]: p for p in db.find_products("")}
    sections = []
    for doc, _ in results:
        section = f"Source: {doc.metadata['heading']}\n{doc.page_content}"
        if product := products.get(doc.metadata.get("sku")):
            stock = f"{product['stock']} in stock" if product["stock"] > 0 else "out of stock"
            section += f"\nCurrent price: ₪{product['price_ils']:,}. Stock: {stock}."
        sections.append(section)
    return "\n\n".join(sections)


def answer(question: str) -> GroundedAnswer:
    results = rag.search(question)
    if not results:
        # Layer 1: nothing passed the score threshold, so the LLM doesn't get a chance to guess.
        return NO_INFO

    result = chain.invoke({"context": format_context(results), "question": question})
    if not result.answered:
        # Layer 2: something was retrieved, but the LLM says it doesn't answer the question.
        return NO_INFO

    # Keep only sources that were really retrieved, so the model can't invent one.
    retrieved = {doc.metadata["heading"] for doc, _ in results}
    cited = (s.removeprefix("Source:").strip() for s in result.sources)
    result.sources = [s for s in dict.fromkeys(cited) if s in retrieved]
    if not result.sources:
        # Layer 3: an answer that cites none of the retrieved sections is not grounded in them.
        return NO_INFO
    return result


if __name__ == "__main__":
    # python -m app.answer "question" ["another question" ...]
    if len(sys.argv) < 2:
        print('Usage: python -m app.answer "question" ["another question" ...]')
    db.init_db()
    for q in sys.argv[1:]:
        print(f"Q: {q}\n{answer(q).model_dump_json(indent=2)}\n")