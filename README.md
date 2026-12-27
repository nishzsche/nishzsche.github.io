# Learning Curve

> *Testing what I think I know.*

A personal ML learning blog by [Nishanth Rajamani](https://nishzsche.github.io/about).

Short posts about things that confused me and how I eventually resolved them. Occasionally longer posts walking through experiments and implementations. The approach is Feynman-ish: if I can't explain it clearly, I probably don't understand it yet.

**Live site:** [nishzsche.github.io](https://nishzsche.github.io)

---

## Technical setup

- **Generator:** [Jekyll](https://jekyllrb.com) via [GitHub Pages](https://pages.github.com)
- **Branch structure:** `dev` → working branch (all changes go here) · `main`/`gh-pages` → deployed by GitHub Pages
- **Theme:** Custom - no third-party theme dependency. Layouts in `_layouts/`, styles in `public/css/main.css`

## Running locally

```bash
# From the repo root (dev branch)
bundle install
bundle exec jekyll serve --drafts
# → http://localhost:4000
```

## Publishing workflow

### Short insight posts (phone-first)

1. Feel a confusion → open a **GitHub Issue** with label `confusion`
2. Fill in the three-move structure in the issue body (see `WRITING.md`)
3. Iterate in the issue; change label to `drafting`, then `ready`
4. When ready: copy to `_posts/YYYY-MM-DD-slug.md` → push to `dev` → close issue

### Longer experiment posts

1. Run the experiment in its own project repo (code, data, results and the write-up live there)
2. Optionally publish an unlisted review copy in `review/` (`noindex: true`) for feedback
3. Copy the finished post to `_posts/YYYY-MM-DD-slug.md`, with its charts in `public/images/<slug>/` (each `<name>.png` with a `<name>-dark.png` beside it). Put each chart in with `{% include chart.html src="/public/images/<slug>/<name>.png" alt="One sentence: what it shows." words="The numbers in words." %}` (add `eager=true` for a chart near the top), then run `uv run scripts/chart_sizes.py` so the page keeps the charts' space while they load. Usage notes are at the top of `_includes/chart.html`
4. Set `description`, `image` and `image_alt` for link previews, `toc: true` for a contents list, and `math: true` if the post has equations (MathJax only loads there)
5. Listening: every post gets a Listen button that reads it aloud with the reader's device voice. Set `audio: /public/audio/<slug>.mp3` to offer a narrated recording instead, or `listen: false` to hide it

### Drawings

My sketchbook (Inktober 2026, plus `home.jpg`, the park sketch held up in the park) shows up as cards, each a page pasted on slightly askew:
- **Beside each post's title:** a drawing chosen for that post, with a line tying it to the post. In the post's front matter: `icon: /public/drawings/<id>.jpg` and `icon_caption: "Inktober #N, Prompt: ..."`. The same drawing goes with the post on the home page.
- **At the top of About:** the park sketch (`drawing:` in its front matter; any `layout: page` page can set one).
- **On the 404 page:** The Scream.
- **In the slideshow at the end of About:** every Inktober drawing.

Alt text for every card comes from the drawing's entry in `_data/drawings.yml`. New drawings (phone photos) go in `_drawings/`, which is git-ignored because the originals are large and carry location data. Then run:

```bash
uv run scripts/drawings.py
```

It crops each new drawing to a square (`public/drawings/`, 1024 px, plus a 400 px thumbnail in `thumbs/`, metadata stripped) and lists the posts that don't have a drawing yet. Add a description for a new drawing in `_data/drawings.yml`. If a crop catches the cutting mat, add the drawing to `CROPS` in the script and rerun with `--redo <id>`.

The default link-preview card (`public/site-card.png`, for pages without their own `image:`) is made by `uv run scripts/site_card.py`.

There's no notebook pipeline any more: `notebooks/` keeps two old notebooks for reference and isn't published.

### Visibility

`uv run scripts/visibility.py` makes a private page of who is reading: visits per day, visits and Listen presses for every post, and where readers came from. It covers the last 30 days; add `--days 7` or `--days 90` for another range. The numbers come from GoatCounter, so it needs a token once: see the top of the script. The page (`_visibility.html`) and the token are git-ignored. `uv run scripts/test_visibility.py` checks the counting.

### The home page

`index.html` is the portfolio page:
- **The dots** (`public/js/dots.js`) are my sketch of The Scream in dots. They fall into a heap as the page scrolls
  past and climb back on the way up. With reduced motion on, the drawing stays still.
- **The order:** experiments, the film crew, work, what I want to test next, the sketchbook. The latest role under the
  headline is the first entry in `_data/work.yml`.
- **Experiments** are grouped by series, in reading order, with the first part large and the others in rows beside it.
  Each part shows its drawing, the `question:` from its front matter and its title. The drawings are tinted
  purple, and the cursor opens a round window onto their real colours (`public/js/reveal.js`).
- **The running score** counts the outcomes in every post's "My guess / What happened" table. An experiment with
  `guess:` and `guess_result:` in its front matter shows that guess crossed out in the large card; the rows say "my guess was wrong" (see WRITING.md).
- **What I want to test next** comes from `_data/next.yml`. Delete a question when its post is published.
- **The film crew** (`#film`) is the AI pipeline that made the 60-second cut of Kural 972. The film is in `public/video/` as a 720 x 1280 copy with its cover picture,
  beside the boat picture the AI passed and its repaint.
  It is made in the private `kural` repo. The video only loads when someone presses play. The workflow under it follows
  `docs/PIPELINE.md` there: keep the two the same.
- **Work** comes from `_data/work.yml`.

### Writing guide

See [`WRITING.md`](WRITING.md) for:
- The three-move post structure with annotated examples
- The level test ("write to yourself 6 months ago")
- OMSCS-specific guidance
- Tag taxonomy
- Full draft workflow

---

## Repo structure

```
├── _layouts/          # default, post, page layouts
├── _includes/         # head.html (meta, OG tags, CSS), series.html, charts, comments
├── _data/             # work.yml and next.yml (home page), series.yml (post series), charts.yml, drawings.yml
├── _posts/            # published posts
├── _drafts/           # drafts and templates; short posts live in GitHub Issues
│   ├── _template.md   # three-move post template
│   └── INBOX.md       # local confusion capture
├── notebooks/         # old Jupyter notebooks, kept for reference (not published)
├── review/            # unlisted review copies (noindex)
├── public/css/        # main.css (custom), syntax.css (Rouge highlighting)
├── WRITING.md         # writing guide and draft workflow
└── _config.yml        # Jekyll configuration
```

---

MIT License
