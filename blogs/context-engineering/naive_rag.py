# pip3 install langchain langchain-ollama langchain-chroma langchain_text_splitters beautifulsoup4
# See bwf_player_ranking.py in the repo for the full fetch/parse implementation

import warnings
warnings.filterwarnings("ignore")

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from bs4 import BeautifulSoup
from badminton_assistant.bwf_player_ranking import fetch_html, parse_rankings, build_url, CATEGORIES, RYEAR, WEEK

# --- 1. Fetch Real BWF Rankings HTML ---
url = build_url(CATEGORIES["men_singles"]["cat_id"], page_no=1)
raw_html = fetch_html(url)

# Show what the website actually has — the ground truth
parsed_rows = parse_rankings(raw_html)
print("\n" + "=" * 60)
print(f"ACTUAL BWF Men's Singles — World Tour Finals Rankings — Week {WEEK}, {RYEAR}")
print("=" * 60)
print(f"{'Rank':<6} {'Player':<25} {'Country':<10} {'Points':>8}")
print("-" * 60)
for rank, name, country, points in parsed_rows:
    print(f"{rank:<6} {name:<25} {str(country):<10} {str(points):>8}")
print("=" * 60 + "\n")

# --- 2. Scrape and Chunk ---
soup = BeautifulSoup(raw_html, 'html.parser')
raw_text = soup.get_text()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = text_splitter.split_text(raw_text)

# --- 3. Embed and Store ---
vectorstore = Chroma.from_texts(
    texts=chunks,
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
question = "List the top 5 Men's Singles players in order with their rankings."
response = retrieval_chain.invoke({"input": question})


# Show what chunks the retriever actually passed to the LLM
print("=" * 60)
print("CHUNKS RETRIEVED BY VECTOR SEARCH (what the LLM received)")
print("=" * 60)
for i, doc in enumerate(response["context"], 1):
    print(f"\n--- Chunk {i} ---")
    print(doc.page_content)

print("\n" + "=" * 60)
print(f"Question: {response['input']}")
print("=" * 60)
print(f"Final Answer: {response['answer']}")