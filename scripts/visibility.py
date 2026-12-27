# /// script
# requires-python = ">=3.10"
# ///
"""Visibility dashboard: who is reading the blog, from GoatCounter's counts.

    uv run scripts/visibility.py              # the last 30 days
    uv run scripts/visibility.py --days 7     # or 90

Reads page visits (counted by _includes/head.html), Listen presses (_includes/listen.html) and
referrers, writes _visibility.html and opens it. Every published post is listed, including the
ones nobody opened. Neither that page nor the token is ever published: both are git-ignored.

Once: in GoatCounter, open your email address in the top menu, then API, and make a token that can
only read statistics. Save it on one line in .goatcounter-token, in the root of this repo.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
import webbrowser
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "_visibility.html"
TOKEN = ROOT / ".goatcounter-token"

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Visibility · Learning curve</title>
<script>if (matchMedia('(prefers-color-scheme: dark)').matches) document.documentElement.dataset.theme = 'dark';</script>
<link rel="stylesheet" href="public/css/main.css">
<style>
  .container {{ padding-top: 3rem; padding-bottom: 4rem; }}
  .total {{ margin: 0; font-size: 3.5rem; font-weight: 600; line-height: 1.1; }}
  .note {{ color: var(--text-muted); font-size: var(--fs-small); }}
  .days {{ display: flex; gap: 2px; height: 11rem; margin-top: 2rem; border-bottom: 1px solid var(--border); }}
  .day {{ flex: 1; min-width: 0; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; }}
  .day i {{ width: 100%; max-width: 24px; border-radius: 4px 4px 0 0; background: var(--text-subtle); }}
  .day:hover i {{ background: var(--text); }}
  .day.peak i {{ background: var(--accent); }}
  .day b {{ font-size: var(--fs-small); line-height: 1.6; }}
  .ends {{ display: flex; justify-content: space-between; }}
  th:not(:first-child), td:not(:first-child) {{ text-align: right; }}
  td {{ overflow-wrap: anywhere; }}
  .bar {{ display: block; height: 4px; margin-top: 0.3rem; border-radius: 0 4px 4px 0; background: var(--text-subtle); }}
</style>
</head>
<body>
<main class="container">
<h1>Visibility</h1>
<p class="total">{total}</p>
<p>visits in the last {days} days, against {before} in the {days} days before. Listen was pressed {listens}.</p>

<div class="days" role="img" aria-label="Visits per day, {start} to {end}. The table below has every number.">{columns}</div>
<div class="ends note"><span>{start}</span><span>{end}, so far</span></div>
<details class="note"><summary>Visits per day as a table</summary>
<table><tr><th>Day</th><th>Visits</th></tr>{day_rows}</table></details>

<h2>Posts</h2>
<table><tr><th>Post</th><th>Visits</th><th>{days} days before</th><th>Listens</th></tr>{post_rows}</table>

<h2>Other pages</h2>
<table><tr><th>Page</th><th>Visits</th><th>{days} days before</th></tr>{other_rows}</table>

<h2>Where readers came from</h2>
<table><tr><th>Source</th><th>Visits</th></tr>{ref_rows}</table>
<p class="note">Many apps don't say where a click came from, so it lands in "Direct or unknown". Share links with
<code>?ref=linkedin</code> on the end and those visits are named here.</p>

<p class="note">Left out: {drafts} visits to review copies, and {own} moves from one page of the blog to another
in the sources. One reader opening two posts is two visits, and your own visits count too. Made {made}.</p>
</main>
</body>
</html>
"""


def published() -> dict[str, str]:
    """Path -> title of every post, with the path as GoatCounter stores it (no slash at the end)."""
    posts = {}
    for file in sorted((ROOT / "_posts").glob("*.md"), reverse=True):
        title = re.search(r'^title:\s*"?(.*?)"?\s*$', file.read_text(encoding="utf-8"), re.M)
        posts["/" + file.stem.replace("-", "/", 3)] = title[1] if title else file.stem
    return posts


def times(n: int) -> str:
    return "once" if n == 1 else f"{n:,} times"


def build(hits: list[dict], refs: list[dict], posts: dict[str, str], host: str, today: date, days: int) -> str:
    # Paths, titles and referrers come from whoever sends a count, so everything is escaped.
    span = [str(today - timedelta(days=i)) for i in reversed(range(days))]
    earlier = [str(today - timedelta(days=i)) for i in range(days, 2 * days)]
    now, before, listens, per_day = Counter(), Counter(), Counter(), Counter()
    drafts = 0
    for hit in hits:
        daily = {s["day"]: s["daily"] for s in hit["stats"]}
        count = sum(daily.get(d, 0) for d in span)
        path = "/" + hit["path"].strip("/")
        if path.startswith("/listen/"):
            listens[path.removeprefix("/listen")] += count
        elif path.startswith("/review/"):
            drafts += count
        else:
            now[path] += count
            before[path] += sum(daily.get(d, 0) for d in earlier)
            for d in span:
                per_day[d] += daily.get(d, 0)

    peak = max(span, key=lambda d: per_day[d])
    top = per_day[peak] or 1
    columns = "".join(
        f'<div class="day{" peak" if d == peak and per_day[d] else ""}" title="{d}: {per_day[d]}">'
        + (f"<b>{per_day[d]}</b>" if d == peak and per_day[d] else "")
        + f'<i style="height:{per_day[d] / top * 85:.1f}%"></i></div>'
        for d in span
    )
    most = max((now[p] for p in posts), default=0) or 1
    post_rows = "".join(
        f'<tr><td><a href="https://{host}{escape(p)}/">{escape(posts[p])}</a>'
        f'<span class="bar" style="width:{now[p] / most * 100:.1f}%"></span></td>'
        f"<td>{now[p]:,}</td><td>{before[p]:,}</td><td>{listens[p]:,}</td></tr>"
        for p in sorted(posts, key=lambda p: -now[p])
    )
    other_rows = "".join(
        f"<tr><td>{'Home' if p == '/' else escape(p)}</td><td>{n:,}</td><td>{before[p]:,}</td></tr>"
        for p, n in now.most_common()
        if p not in posts and (n or before[p])
    )
    own = [r for r in refs if r["name"].startswith(host)]
    ref_rows = "".join(
        f"<tr><td>{escape(r['name']) or 'Direct or unknown'}</td><td>{r['count']:,}</td></tr>"
        for r in refs
        if r not in own
    )
    return PAGE.format(
        total=f"{now.total():,}", before=f"{before.total():,}", days=days, start=span[0], end=span[-1],
        listens=times(sum(listens[p] for p in posts)), columns=columns,
        day_rows="".join(f"<tr><td>{d}</td><td>{per_day[d]}</td></tr>" for d in reversed(span)),
        post_rows=post_rows, other_rows=other_rows, ref_rows=ref_rows,
        drafts=drafts, own=sum(r["count"] for r in own), made=f"{datetime.now():%Y-%m-%d %H:%M}",
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="Visibility dashboard for the blog.")
    parser.add_argument("--days", type=int, choices=(7, 30, 90), default=30)
    days = parser.parse_args().days

    if not TOKEN.exists():
        raise SystemExit(f"No token yet. Make one in GoatCounter (your email > API, 'Read statistics') and save it in {TOKEN}")
    config = (ROOT / "_config.yml").read_text(encoding="utf-8")
    code = re.search(r"^goatcounter_code:\s*(\S+)", config, re.M)[1]
    host = re.search(r"^url:\s*https://(\S+)", config, re.M)[1]

    # The file may hold the token alone or a NAME=token line.
    token = TOKEN.read_text(encoding="utf-8-sig").strip().rpartition("=")[2].strip("\"' ")

    def get(page: str, start: str) -> dict:
        request = urllib.request.Request(
            f"https://{code}.goatcounter.com/api/v0/stats/{page}?limit=100&start={start}&end={end}",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise SystemExit(f"GoatCounter said {error.code}: {error.read().decode(errors='replace')[:300]}")

    today = date.today()
    end = f"{today + timedelta(days=1)}T00:00:00Z"
    # A day extra at the start: the API takes UTC and answers in days of the site's own time zone.
    hits = get("hits", f"{today - timedelta(days=2 * days)}T00:00:00Z")
    first = datetime.combine(today - timedelta(days=days - 1), time()).astimezone(timezone.utc)
    refs = get("toprefs", f"{first:%Y-%m-%dT%H}:00:00Z")
    # shortcut: the 100 busiest pages and sources, page through with exclude_paths when this prints
    if hits["more"] or refs["more"]:
        print("More than 100 pages or sources: the quietest ones are missing from the totals.")

    OUT.write_text(build(hits["hits"] or [], refs["stats"] or [], published(), host, today, days), encoding="utf-8")
    print(f"wrote {OUT}")
    webbrowser.open(OUT.as_uri())


if __name__ == "__main__":
    main()
