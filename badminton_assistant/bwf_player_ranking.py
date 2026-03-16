import os
import re
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import requests
from bs4 import BeautifulSoup

# ---------- Config ----------
os.environ.setdefault("USER_AGENT", "badminton-rag-assistant/1.0")

HEADERS = {
    "User-Agent": os.environ["USER_AGENT"],
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://bwfworldtour.bwfbadminton.com/",
}

BASE = "https://bwfworldtour.bwfbadminton.com/rankings/"
RYEAR = 2026
WEEK = 6
PAGE_SIZE = 25
PAGES = [1, 2, 3]

CATEGORIES = {
    "men_singles":   {"cat_id": 57, "label": "Men's Singles"},
    "women_singles": {"cat_id": 58, "label": "Women's Singles"},
    "men_doubles":   {"cat_id": 59, "label": "Men's Doubles"},
    "women_doubles": {"cat_id": 60, "label": "Women's Doubles"},
}

@dataclass
class RankingRow:
    category: str
    category_label: str
    year: int
    week: int
    rank: int
    name: str
    country: Optional[str]
    points: Optional[int]
    source_url: str

def build_url(cat_id: int, page_no: int) -> str:
    return (
        f"{BASE}?id=9&cat_id={cat_id}"
        f"&ryear={RYEAR}&week={WEEK}"
        f"&page_size={PAGE_SIZE}&page_no={page_no}"
    )

def fetch_with_requests(url: str, timeout: int = 30) -> str:
    s = requests.Session()
    r = s.get(url, headers=HEADERS, timeout=timeout)
    if r.status_code == 403:
        raise PermissionError(f"403 Forbidden for {url}")
    r.raise_for_status()
    return r.text

def fetch_with_playwright(url: str) -> str:
    """
    Robust browser fetch:
    - avoids wait_until="networkidle" (often never happens)
    - waits for DOM + a likely rankings selector
    - blocks images/fonts to speed up
    - retries once
    """
    import os
    from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout

    user_agent = os.environ.get("USER_AGENT", "badminton-rag-assistant/1.0")

    def _run_once() -> str:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                ],
            )
            ctx = browser.new_context(
                user_agent=user_agent,
                viewport={"width": 1280, "height": 720},
                locale="en-US",
            )

            # Block heavy resources to speed up and reduce noise
            page = ctx.new_page()
            page.route(
                "**/*",
                lambda route: route.abort()
                if route.request.resource_type in ("image", "font", "media")
                else route.continue_()
            )

            # Go: use domcontentloaded, not networkidle
            page.goto(url, wait_until="domcontentloaded", timeout=90000)

            # Wait for something that looks like the rankings area.
            # Try a few common patterns.
            selectors_to_try = [
                "table",                 # many rankings pages render a table
                ".rankings",             # common CSS class naming
                ".ranking",              # variation
                "text=Rank",             # table headers
            ]

            found = False
            for sel in selectors_to_try:
                try:
                    page.wait_for_selector(sel, timeout=15000)
                    found = True
                    break
                except PWTimeout:
                    pass

            if not found:
                # still return HTML for debugging/parser tuning
                html = page.content()
                browser.close()
                return html

            # Give the page a moment to finish populating (JS tables)
            page.wait_for_timeout(1500)

            html = page.content()
            browser.close()
            return html

    try:
        return _run_once()
    except Exception:
        # one retry (transient failures happen)
        return _run_once()
        
def parse_rankings(html: str) -> List[Tuple[int, str, Optional[str], Optional[int]]]:
    """
    Defensive parser:
    - finds a table
    - extracts rows containing rank + player + points
    You may need to adjust selectors once you inspect the live HTML locally.
    """
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table")
    if not table:
        return []

    out = []
    for tr in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) < 3:
            continue

        # rank: first numeric cell
        rank = None
        for c in cells[:3]:
            if re.fullmatch(r"\d+", c):
                rank = int(c)
                break
        if rank is None:
            continue

        # points: last numeric-ish cell
        points = None
        for c in reversed(cells):
            cc = re.sub(r"[,\s]", "", c)
            if cc.isdigit():
                points = int(cc)
                break

        # country: common 3-letter code
        country = next((c for c in cells if re.fullmatch(r"[A-Z]{3}", c)), None)

        # name: longest non-numeric, non-header cell
        candidates = [c for c in cells if not re.fullmatch(r"[\d,]+", c)]
        candidates = [c for c in candidates if c.lower() not in {"rank", "player", "points", "country"}]
        name = max(candidates, key=len) if candidates else "Unknown"

        out.append((rank, name, country, points))

    return out

def fetch_html(url: str) -> str:
    try:
        return fetch_with_requests(url)
    except PermissionError:
        # fallback to browser fetch
        return fetch_with_playwright(url)

def scrape_top_pages() -> List[RankingRow]:
    rows: List[RankingRow] = []

    for cat_key, cfg in CATEGORIES.items():
        for page_no in PAGES:
            url = build_url(cfg["cat_id"], page_no)
            print(f"Fetching {cfg['label']} page {page_no} ...")

            html = fetch_html(url)
            parsed = parse_rankings(html)

            if not parsed:
                print(f"⚠️ Parsed 0 rows from {url}. You likely need to tweak parse_rankings().")
                continue

            for rank, name, country, points in parsed:
                rows.append(RankingRow(
                    category=cat_key,
                    category_label=cfg["label"],
                    year=RYEAR,
                    week=WEEK,
                    rank=rank,
                    name=name,
                    country=country,
                    points=points,
                    source_url=url,
                ))

            time.sleep(0.8)

    rows.sort(key=lambda r: (r.category, r.rank))
    return rows

def ranking_rows_to_docs(rows):
    docs = []
    for r in rows:
        text = (
            f"BWF World Tour Rankings — {r.category_label} — Week {r.week} ({r.year}). "
            f"Rank {r.rank}: {r.name}"
        )
        if r.country:
            text += f" ({r.country})"
        if r.points is not None:
            text += f" — {r.points} points"
        docs.append(Document(
            page_content=text,
            metadata={
                "source": "bwfworldtour",
                "url": r.source_url,
                "category": r.category,
                "week": r.week,
                "year": r.year,
                "rank": r.rank,
            }
        ))
    return docs

if __name__ == "__main__":
    data = scrape_top_pages()
    print(f"\nTotal rows: {len(data)}")
    print(*data[:5], sep="\n")