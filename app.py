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
    model="granite4.1:8b",
    temperature=0
)

# Structured output
structured_llm = llm.with_structured_output(NewsClaims)

# News article
article = """The Donald Trump administration in the United States (US) on Wednesday proposed imposing tariffs of up to 25 per cent on Indian goods, alleging structural excess capacity, but offered to lower the rate to 17 per cent if New Delhi and Washington conclude a trade deal.

The preliminary findings of the latest Section 301 investigation into excess industrial capacity put fresh pressure on India to conclude the first tranche of its bilateral trade agreement with the US. A 25 per cent tariff would leave India facing the second-highest proposed rate among the countries/blocs covered by the investigation, behind only Vietnam at 35 per cent. A reduced rate of 17 per cent, however, could give Indian exporters a modest competitive edge over regional rivals such as Indonesia, Malaysia, Cambodia and Thailand, which face proposed rates of 18 per cent, as well as Vietnam and China at 20 per cent.

The US currently imposes a 10 per cent tariff on Indian goods, in addition to regular Customs duties. However, the proposed levy is not intended to be added on top of this existing tariff. The office of the US Trade Representative (USTR) has proposed calculating the rate “net of existing Section 301 duties” and said Washington would consider adjustments to account for other Section 301 and Section 232 tariffs. Several Indian exports, including steel, aluminium, automobiles, patented pharmaceutical articles and semiconductors, are already subject to Section 232 duties.

"""

# article = """
# ISRO successfully launched a communication satellite
# on November 20, 2026, from Sriharikota.
# The satellite will provide internet connectivity
# to remote villages across India. The satellite has weight of 500kg and height of 50m.
# """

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