from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List

# Define output structure
class Proposition(BaseModel):
    claim: str = Field(description="Independent factual claim")

class NewsClaims(BaseModel):
    propositions: List[Proposition]

# Initialize Ollama
llm = ChatOllama(
    model="granite4.1:8b ",
    temperature=0
)

# Structured output
structured_llm = llm.with_structured_output(NewsClaims)

# News article
article = """
ISRO successfully launched a communication satellite
on November 20, 2026, from Sriharikota.
The satellite will provide internet connectivity
to remote villages across India. The satellite has weight of 500kg and height of 50m.
"""

# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Extract all independently verifiable factual
    propositions from the news article.

    Exclude opinions and subjective statements.
    Do not assume claims are true.
    Preserve important details.
    """),
    ("human", "{article}")
])

# Execute
chain = prompt | structured_llm

result = chain.invoke({"article": article})

# Display propositions
for i, proposition in enumerate(result.propositions, 1):
    print(f"P{i}: {proposition.claim}")