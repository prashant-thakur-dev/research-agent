"""The agent's tools. A tool is a normal Python function: the model reads the
name, type hints and docstring to decide when and how to call it."""
import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura
from ddgs import DDGS

REPORTS = Path(__file__).parent / "reports"
MAX_CHARS = 6000  # long pages cost tokens, so cut them


def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and short snippets."""
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:  # tell the model what failed so it can adapt
        return f"Search failed: {e}"
    return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results) or "No results."


def is_public_url(url: str) -> bool:
    """Block private addresses, so a web page can't trick the agent into
    reading things on your own computer or network."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parts.hostname, None)
    except OSError:
        return False
    return all(ipaddress.ip_address(i[4][0]).is_global for i in infos)


def read_page(url: str) -> str:
    """Read the main text of a web page. Use it on URLs found by web_search."""
    try:
        for _ in range(4):  # follow a few redirects, checking each one
            if not is_public_url(url):
                return "Blocked: not a public web address."
            r = httpx.get(url, timeout=15, headers={"User-Agent": "research-agent/1.0"})
            if not r.is_redirect:
                break
            url = urljoin(url, r.headers["location"])
        else:
            return "Too many redirects."
        r.raise_for_status()
    except httpx.HTTPError as e:
        return f"Could not read page: {e}"
    return (trafilatura.extract(r.text) or "No readable text found.")[:MAX_CHARS]


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    try:
        geo = httpx.get("https://geocoding-api.open-meteo.com/v1/search",
                        params={"name": city, "count": 1}, timeout=15).raise_for_status().json()
        if not geo.get("results"):
            return f"City not found: {city}"
        place = geo["results"][0]
        now = httpx.get("https://api.open-meteo.com/v1/forecast", timeout=15, params={
            "latitude": place["latitude"], "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        }).raise_for_status().json()["current"]
    except httpx.HTTPError as e:
        return f"Weather lookup failed: {e}"
    return (f"{place['name']}, {place.get('country', '')}: {now['temperature_2m']}°C, "
            f"humidity {now['relative_humidity_2m']}%, wind {now['wind_speed_10m']} km/h")


def save_report(title: str, markdown: str) -> str:
    """Save a finished report as a Markdown file. The user must approve this."""
    name = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "report"
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{name}.md"
    path.write_text(markdown, encoding="utf-8")
    return f"Saved to reports/{path.name}"
