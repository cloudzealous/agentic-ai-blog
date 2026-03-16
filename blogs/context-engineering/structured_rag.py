# pip3 install langchain langchain-ollama langchain-chroma
# See bwf_player_ranking.py in the repo for the full fetch/parse implementation

import warnings
warnings.filterwarnings("ignore")

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from badminton_assistant.bwf_player_ranking import (
    fetch_html, parse_rankings, build_url, CATEGORIES, RYEAR, WEEK
)

# --- 1. Fetch and Parse Real BWF Rankings ---
url = build_url(CATEGORIES["men_singles"]["cat_id"], page_no=1)
parsed_rows = parse_rankings(fetch_html(url))  # List[Tuple[rank, name, country, points]]

# Show ground truth — same as Stage 1 for direct comparison
print("\n" + "=" * 60)
print(f"ACTUAL BWF Men's Singles — World Tour Finals Rankings — Week {WEEK}, {RYEAR}")
print("=" * 60)
print(f"{'Rank':<6} {'Player':<25} {'Country':<10} {'Points':>8}")
print("-" * 60)
for rank, name, country, points in parsed_rows:
    print(f"{rank:<6} {name:<25} {str(country):<10} {str(points):>8}")
print("=" * 60 + "\n")

# --- 2. Build Structured Documents ---
# Each player row becomes one clean, self-contained document.
# No chunking — the unit of retrieval is the player record itself.
documents = []
for rank, name, country, points in parsed_rows:
    page_content = (
        f"Rank {rank}: {name} ({country}) — {points} points. "
        f"Category: World Tour Finals — Men's Singles, Week {WEEK}, {RYEAR}."
    )
    documents.append(Document(
        page_content=page_content,
        metadata={"rank": rank, "player": name, "country": country,
                  "points": points, "week": WEEK, "year": RYEAR}
    ))

# --- 3. Embed and Store ---
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=OllamaEmbeddings(model="nomic-embed-text"),
)
retriever = vectorstore.as_retriever()

# --- 4. Build RAG Chain ---
llm = ChatOllama(model="llama3.2")
prompt = ChatPromptTemplate.from_template("""
Answer the user's question based only on the following context:

<context>
{context}
</context>

Question: {input}
""")

document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# --- 5. Invoke and Observe ---
question = f"Who are the top 3 Men's Singles players in week {WEEK} of {RYEAR}?"
response = retrieval_chain.invoke({"input": question})

# Show what documents the retriever passed to the LLM
print("=" * 60)
print("DOCUMENTS RETRIEVED BY VECTOR SEARCH (what the LLM received)")
print("=" * 60)
for i, doc in enumerate(response["context"], 1):
    print(f"\n--- Document {i} ---")
    print(doc.page_content)

print("\n" + "=" * 60)
print(f"Question: {response['input']}")
print("=" * 60)
print(f"Final Answer: {response['answer']}")
