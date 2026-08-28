"""
Blog: Building a Badminton Ontology — From Players and Rankings to a
       Knowledge Graph

Architecture:
    badminton.owl (ontology + real instance data) -> RDFLib graph -> SPARQL

No LLM anywhere in this file as this blog is about the
graph itself: an ontology (OWL classes/properties) populated with real,
sourced badminton facts, queried with SPARQL. The LLM connects to this graph
in the next article in the series.

Four queries, in increasing order of relational complexity — the same
progression the article walks through:
  1. Simple structured lookup       — a player's current ranking
  2. Relationship traversal         — tournaments a player played in a season
  3. Match -> Opponent -> Ranking   — top-10 opponents a player has defeated
  4. Multi-hop + aggregation        — top-10 opponents a player has lost to most

Run:
    python blogs/badminton-ontology-owl/build_graph.py
"""

import os

from rdflib import Graph, Namespace

SEPARATOR = "=" * 64
NS = Namespace("http://cloudzealous.dev/badminton#")

_OWL_PATH = os.path.join(os.path.dirname(__file__), "badminton.owl")


def load_graph() -> Graph:
    g = Graph()
    g.parse(_OWL_PATH, format="turtle")
    g.bind("", NS)
    return g


def run_query(g: Graph, title: str, sparql: str) -> None:
    print(f"\n{SEPARATOR}")
    print(title)
    print(SEPARATOR)
    print(sparql.strip())
    print("-" * 64)
    results = list(g.query(sparql))
    if not results:
        print("(no results)")
    for row in results:
        print("  " + "  ".join(str(v) for v in row))
    print(f"[{len(results)} row(s)]")


# ── Query 1: Simple structured lookup ───────────────────────────────────────

QUERY_1 = """
PREFIX : <http://cloudzealous.dev/badminton#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?rank ?points
WHERE {
    :LakshyaSen :hasRanking ?r .
    ?r :rank ?rank ; :points ?points .
}
"""

# ── Query 2: Relationship traversal ─────────────────────────────────────────

QUERY_2 = """
PREFIX : <http://cloudzealous.dev/badminton#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT ?tournamentLabel
WHERE {
    ?match :player :LakshyaSen ;
           :partOf ?tournament .
    ?tournament :partOf :Season2024 ;
                rdfs:label ?tournamentLabel .
}
"""

# ── Query 3: Match -> Opponent -> Ranking, filtered by rank ─────────────────

QUERY_3 = """
PREFIX : <http://cloudzealous.dev/badminton#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?opponentLabel ?rank
WHERE {
    ?match :player :LakshyaSen ;
           :winner :LakshyaSen ;
           :opponent ?opponent .
    ?opponent :hasRanking ?ranking .
    ?ranking :rank ?rank .
    ?opponent rdfs:label ?opponentLabel .
    FILTER (?rank <= 10)
}
"""

# ── Query 4: Multi-hop + aggregation ────────────────────────────────────────

QUERY_4 = """
PREFIX : <http://cloudzealous.dev/badminton#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT ?opponentLabel (COUNT(?match) AS ?losses)
WHERE {
    ?match :player :LakshyaSen ;
           :opponent ?opponent ;
           :winner ?opponent .
    ?opponent :hasRanking ?ranking .
    ?ranking :rank ?rank .
    ?opponent rdfs:label ?opponentLabel .
    FILTER (?rank <= 10)
}
GROUP BY ?opponentLabel
ORDER BY DESC(?losses)
"""


if __name__ == "__main__":
    graph = load_graph()
    print(f"Loaded {len(graph)} triples from badminton.owl")

    run_query(graph, "Query 1 — What is Lakshya Sen's current ranking?", QUERY_1)
    run_query(graph, "Query 2 — Which tournaments did Lakshya Sen play in the 2024 season?", QUERY_2)
    run_query(graph, "Query 3 — Which top-10 players has Lakshya Sen defeated?", QUERY_3)
    run_query(graph, "Query 4 — Which top-10 opponents has Lakshya Sen historically struggled against?", QUERY_4)
