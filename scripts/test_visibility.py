# /// script
# requires-python = ">=3.10"
# ///
"""Checks the counting in visibility.py on made-up numbers.

    uv run scripts/test_visibility.py
"""

from datetime import date

from visibility import build, published

POSTS = {"/2026/01/02/new": "New post", "/2026/01/01/old": "Old post"}


def hit(path: str, **days: int) -> dict:
    return {"path": path, "stats": [{"day": f"2026-01-{d[1:]}", "daily": n} for d, n in days.items()]}


page = build(
    hits=[
        hit("/2026/01/01/old", d01=9, d02=1, d08=1, d09=5, d15=4),  # weeks: 2 to 8, 9 to 15
        hit("/", d15=1),
        hit("listen/2026/01/01/old/", d15=3),  # stored with a slash at the end, unlike the page
        hit("/review/new", d15=50),
        hit("/<script>", d15=1),
    ],
    refs=[
        {"name": "", "count": 6},
        {"name": "blog.example/about", "count": 7},
        {"name": "<b>spam</b>", "count": 1},
    ],
    posts=POSTS,
    host="blog.example",
    today=date(2026, 1, 15),
    days=7,
)

assert '<p class="total">11</p>' in page  # 5 + 4 + 1 + 1: no review copies, no Listen presses
assert "against 2 in the 7 days before. Listen was pressed 3 times." in page
assert "<td>9</td><td>2</td><td>3</td>" in page  # the old post: visits, the week before, listens
assert "New post</a>" in page  # listed although nobody opened it
assert page.count('class="day') == 1 + 7 and 'class="day peak" title="2026-01-15: 6"' in page
assert "50 visits to review copies, and 7 moves" in page
assert "<td>Direct or unknown</td><td>6</td>" in page and "blog.example/about" not in page
assert "<td>/&lt;script&gt;</td>" in page and "&lt;b&gt;spam" in page

assert '<p class="total">0</p>' in build([], [], POSTS, "blog.example", date(2026, 1, 15), 7)
assert published()["/2026/11/25/fair-fight"] == "I gave AI the same data as a bank's model. It caught up."
print("ok")
