"""Direct client for FanGraphs' modern JSON leaderboard API.

Background
----------
``pybaseball`` (through at least 2.2.7, the latest release) fetches season
leaderboards by scraping FanGraphs' legacy page at ``/leaders-legacy.aspx``.
FanGraphs has retired that page, so ``pb.batting_stats`` / ``pb.pitching_stats``
now fail (HTTP errors / empty parses). That is what left the app showing
"No stats available" for every player and season.

This module talks to the JSON endpoint the live FanGraphs site itself uses
(``/api/leaders/major-league/data``) and returns DataFrames shaped like
pybaseball's output (same column names, e.g. ``IDfg``, ``wOBA``, ``K%``) so the
rest of the app keeps working unchanged. We reuse pybaseball's own column-id
enums to build the ``type`` query parameter, which guarantees we request the
same set of columns pybaseball historically returned.
"""

from __future__ import annotations

import re

import pandas as pd
import requests
from pybaseball.enums.fangraphs import (  # type: ignore[import-untyped]
    FangraphsBattingStats,
    FangraphsPitchingStats,
    stat_list_to_str,
)

_API_URL = "https://www.fangraphs.com/api/leaders/major-league/data"
_TIMEOUT = 45

# A browser-like User-Agent; the FanGraphs API rejects some default clients.
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.fangraphs.com/leaders/major-league",
}

# FanGraphs JSON keys -> pybaseball-compatible column names.
_COLUMN_RENAMES = {"playerid": "IDfg", "xMLBAMID": "key_mlbam"}

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _build_type_param(category: str) -> str:
    """Return the comma-separated column-id string FanGraphs expects."""
    if category == "bat":
        return stat_list_to_str(FangraphsBattingStats.ALL())
    return stat_list_to_str(FangraphsPitchingStats.ALL())


def _request_rows(category: str, season: int, qual: int | None) -> list[dict]:
    params = {
        "age": "",
        "pos": "all",
        "stats": category,
        "lg": "all",
        "qual": "y" if qual is None else str(int(qual)),
        "season": str(int(season)),
        "season1": str(int(season)),
        "startdate": "",
        "enddate": "",
        "month": "0",
        "hand": "",
        "team": "0",
        "pageitems": "2000000",
        "pagenum": "1",
        "ind": "0",
        "rost": "0",
        "players": "0",
        "type": _build_type_param(category),
        "postseason": "",
        "sortdir": "default",
        "sortstat": "WAR",
    }
    resp = requests.get(_API_URL, params=params, headers=_HEADERS, timeout=_TIMEOUT)
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, dict):
        rows = payload.get("data")
    else:
        rows = payload
    if not isinstance(rows, list):
        raise ValueError("Unexpected FanGraphs API response shape (no row list).")
    return rows


def _clean_name(value: object) -> object:
    """FanGraphs occasionally wraps Name in an <a> tag; return plain text."""
    if isinstance(value, str) and "<" in value:
        return _HTML_TAG_RE.sub("", value).strip()
    return value


def _rows_to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.rename(columns=_COLUMN_RENAMES)

    if "Name" in df.columns:
        df["Name"] = df["Name"].map(_clean_name)

    # Numeric id columns can arrive as strings; coerce for downstream merges.
    if "IDfg" in df.columns:
        df["IDfg"] = pd.to_numeric(df["IDfg"], errors="coerce")
    if "key_mlbam" in df.columns:
        df["key_mlbam"] = pd.to_numeric(df["key_mlbam"], errors="coerce").astype(
            "Int64"
        )

    return df


def fetch_batting_stats(season: int, qual: int | None = None) -> pd.DataFrame:
    """Return season batting leaderboard data from the FanGraphs JSON API.

    Mirrors the columns of ``pybaseball.batting_stats`` (``IDfg``, ``Name``,
    ``Team``, ``PA``, ``wOBA``, ``xwOBA``, ``K%``, ``BB%``, ``HardHit%``,
    ``Barrel%``, ``AVG``/``OBP``/``SLG``/``OPS``, ``wRC+``, ...). Raises on
    network/HTTP/parse failures so callers can fall back.
    """
    return _rows_to_frame(_request_rows("bat", season, qual))


def fetch_pitching_stats(season: int, qual: int | None = None) -> pd.DataFrame:
    """Return season pitching leaderboard data from the FanGraphs JSON API.

    Mirrors the columns of ``pybaseball.pitching_stats``. Raises on
    network/HTTP/parse failures so callers can fall back.
    """
    return _rows_to_frame(_request_rows("pit", season, qual))
