# pip3 install langchain langchain-ollama pydantic
# See bwf_player_ranking.py in the repo for the full fetch/parse implementation

import warnings
warnings.filterwarnings("ignore")

import sqlite3
from typing import Literal, Optional
from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from badminton_assistant.bwf_player_ranking import (
    fetch_html, parse_rankings, build_url, CATEGORIES, RYEAR, WEEK
)

# --- 1. Database Setup ---
# Load real BWF data for all categories into SQLite.
# Each row is a precise, queryable fact — rank, player, country, points, week, year, category.
def setup_database():
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE rankings (
        rank INTEGER, player TEXT, country TEXT, points INTEGER,
        year INTEGER, week INTEGER, category TEXT
    )
    """)
    for cat_key, cfg in CATEGORIES.items():
        url = build_url(cfg["cat_id"], page_no=1)
        for rank, name, country, points in parse_rankings(fetch_html(url)):
            cursor.execute(
                "INSERT INTO rankings VALUES (?, ?, ?, ?, ?, ?, ?)",
                (rank, name, country, points, RYEAR, WEEK, cfg["label"])
            )
    conn.commit()
    return conn

# --- 2. Intent Parsing ---
class RankingIntent(BaseModel):
    category: str = Field(description="The ranking category, e.g., Men's Singles")
    year: int = Field(description="The ranking year")
    week: int = Field(description="The ranking week number")
    query_type: Literal["top_n", "player_lookup"] = Field(description="The type of query")
    n: Optional[int] = Field(default=5, description="Number of results for top_n queries")

def parse_intent(query: str) -> dict:
    parser = JsonOutputParser(pydantic_object=RankingIntent)
    prompt = ChatPromptTemplate.from_template("""
    You are an expert at parsing user queries into structured JSON objects.
    Extract the user's intent from the query according to the provided format.

    {format_instructions}

    Query: {query}
    """)
    chain = prompt | ChatOllama(model="llama3.2", temperature=0) | parser
    return chain.invoke({"query": query, "format_instructions": parser.get_format_instructions()})

# --- 3. Structured Query ---
def query_database(conn: sqlite3.Connection, intent: dict) -> list:
    cursor = conn.cursor()
    cursor.execute("""
        SELECT rank, player, country, points FROM rankings
        WHERE category = ? AND year = ? AND week = ?
        ORDER BY rank LIMIT ?
    """, (intent["category"], intent["year"], intent["week"], intent["n"]))
    return cursor.fetchall()

# --- 4. Context Builder ---
def build_context_packet(intent: dict, results: list) -> str:
    header = (
        f"BWF World Tour Finals Rankings — {intent['category']} "
        f"— Week {intent['week']} ({intent['year']})\n"
    )
    rows = [f"Rank {row[0]}: {row[1]} ({row[2]}) — {row[3]} points" for row in results]
    return header + "\n".join(rows)

# --- 5. LLM for Communication ---
def communicate_answer(context: str, query: str) -> str:
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful badminton statistics assistant.
    Answer the user's question based ONLY on the provided context.

    Context:
    {context}

    Question: {query}
    """)
    chain = prompt | ChatOllama(model="llama3.2")
    return chain.invoke({"context": context, "query": query}).content

# --- Main Execution ---
if __name__ == "__main__":
    db_connection = setup_database()
    user_query = f"Who are the top 3 Men's Singles players in week {WEEK} of {RYEAR}?"

    # Step 1: Parse intent from natural language
    parsed_intent = parse_intent(user_query)
    print("\n" + "=" * 60)
    print("PARSED INTENT (what the system understood)")
    print("=" * 60)
    for key, value in parsed_intent.items():
        print(f"  {key}: {value}")

    # Step 2: Deterministic database query — no similarity search
    db_results = query_database(db_connection, parsed_intent)

    # Step 3: Build the context packet
    context_packet = build_context_packet(parsed_intent, db_results)
    print("\n" + "=" * 60)
    print("CONTEXT PACKET (what the LLM received)")
    print("=" * 60)
    print(context_packet)

    # Step 4: LLM presents the answer
    final_answer = communicate_answer(context_packet, user_query)
    print("\n" + "=" * 60)
    print(f"Question: {user_query}")
    print("=" * 60)
    print(f"Final Answer: {final_answer}")

    db_connection.close()
