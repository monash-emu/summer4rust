"""Self-contained HTML provenance report: `provenance.py render --format report`.

Reads the graph nodes, the session summaries they point to, and commit times and subjects from
git. Writes one page with:
- a summary;
- a per-phase table;
- an SVG timeline of every agent, with commit marks;
- the hierarchy as per-phase tables of cards;
- the session summaries, rendered from Markdown.

The page has no scripts. It loads fonts from Google Fonts, with system fallbacks.
Standard library only.
"""
from __future__ import annotations

import html
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

UNPHASED = "Unphased"


# ---------------------------------------------------------------- small helpers

def esc(s) -> str:
    return html.escape("" if s is None else str(s), quote=True)


def parse_time(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t.astimezone(timezone.utc) if t.tzinfo else t.replace(tzinfo=timezone.utc)


def hm(t: datetime | None) -> str:
    return t.strftime("%H:%M") if t else "–"


def duration(seconds: float) -> str:
    m = int(round(seconds / 60))
    if m < 60:
        return f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def compact(n: float) -> str:
    n = float(n)
    for div, suf in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= div:
            v = n / div
            return f"{v:.1f}{suf}" if v < 100 else f"{v:.0f}{suf}"
    return f"{n:.0f}"


def model_family(model: str | None) -> str:
    m = (model or "").lower()
    for fam in ("opus", "sonnet", "haiku", "fable"):
        if fam in m:
            return fam
    return "other"


def model_name(model: str | None) -> str:
    """`claude-opus-5-5` -> `Opus 5.5`; anything else is shown as given."""
    m = re.match(r"^claude-([a-z]+)-(\d+(?:-\d+)*)", model or "")
    if not m:
        return model or "unknown"
    return f"{m.group(1).capitalize()} {m.group(2).replace('-', '.')}"


def github_base(repo: str) -> str | None:
    try:
        url = subprocess.run(["git", "-C", repo, "remote", "get-url", "origin"], capture_output=True,
                             text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    m = re.match(r"^(?:git@github\.com:|https://github\.com/)([^/]+/[^/]+?)(?:\.git)?/?$", url)
    return f"https://github.com/{m.group(1)}" if m else None


def commit_times(repo: str) -> dict[str, datetime]:
    try:
        out = subprocess.run(["git", "-C", repo, "log", "--all", "--format=%H %cI"], capture_output=True,
                             text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}
    times = {}
    for line in out.splitlines():
        sha, _, t = line.partition(" ")
        pt = parse_time(t)
        if pt:
            times[sha] = pt
    return times


def head_sha(repo: str) -> str:
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def peak_concurrency(spans: list[tuple[datetime, datetime]]) -> int:
    events = sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans], key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in events:
        cur += d
        best = max(best, cur)
    return best


# ---------------------------------------------------------------- markdown (the subset the summaries use)

LIST_RE = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")
HEAD_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def inline(text: str) -> str:
    parts = re.split(r"(`[^`]+`)", text)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            out.append(f"<code>{esc(p[1:-1])}</code>")
            continue
        p = esc(p)
        p = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", p)
        p = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', p)
        p = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r"\1", p)  # relative links: keep the text
        out.append(p)
    return "".join(out)


def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def md_blocks(lines: list[str], head_shift: int = 0) -> str:
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        h = HEAD_RE.match(line)
        if h:
            level = min(6, len(h.group(1)) + head_shift)
            out.append(f"<h{level}>{inline(h.group(2))}</h{level}>")
            i += 1
            continue
        m = LIST_RE.match(line)
        if m:
            base = indent_of(line)
            ordered = m.group(2)[0].isdigit()
            items: list[list[str]] = []
            while i < len(lines):
                ln = lines[i]
                mm = LIST_RE.match(ln)
                if mm and indent_of(ln) == base and mm.group(2)[0].isdigit() == ordered:
                    col = len(mm.group(1)) + len(mm.group(2)) + 1
                    items.append([mm.group(3)])
                    i += 1
                    while i < len(lines):
                        nxt = lines[i]
                        if nxt.strip() and indent_of(nxt) <= base:
                            break
                        items[-1].append(nxt[min(col, indent_of(nxt)):] if nxt.strip() else "")
                        i += 1
                    continue
                break
            tag = "ol" if ordered else "ul"
            lis = []
            for body in items:
                while body and not body[-1].strip():
                    body.pop()
                inner = md_blocks(body, head_shift)
                if inner.startswith("<p>") and inner.count("<p>") == 1 and inner.endswith("</p>"):
                    inner = inner[3:-4]
                lis.append(f"<li>{inner}</li>")
            out.append(f"<{tag}>{''.join(lis)}</{tag}>")
            continue
        para = []
        while i < len(lines) and lines[i].strip() and not HEAD_RE.match(lines[i]) and not LIST_RE.match(lines[i]):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline(' '.join(para))}</p>")
    return "".join(out)


def md_to_html(text: str, head_shift: int = 0) -> tuple[dict[str, str], str]:
    """Return (frontmatter, html). Frontmatter is a flat `key: value` block between `---` lines."""
    meta: dict[str, str] = {}
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for j in range(1, len(lines)):
            if lines[j].strip() == "---":
                for ln in lines[1:j]:
                    k, _, v = ln.partition(":")
                    meta[k.strip()] = v.strip().strip('"')
                lines = lines[j + 1:]
                break
    return meta, md_blocks(lines, head_shift)


# ---------------------------------------------------------------- report

def order_tree(nodes: dict[str, dict]) -> list[tuple[str, int]]:
    """Depth-first order of node ids with depth, children by start time."""
    kids: dict[str | None, list[str]] = {}
    for nid, n in nodes.items():
        p = n.get("parent")
        kids.setdefault(p if p in nodes else None, []).append(nid)
    for k in kids:
        kids[k].sort(key=lambda i: (nodes[i].get("started") or "~", i))
    out: list[tuple[str, int]] = []

    def walk(p, d):
        for c in kids.get(p, []):
            out.append((c, d))
            walk(c, d + 1)

    walk(None, 0)
    return out


def render_report(nodes: dict[str, dict], subjects: dict[str, str], repo: str) -> str:
    gh = github_base(repo)
    ctimes = commit_times(repo)
    tree = order_tree(nodes)
    sessions = [nid for nid, _ in tree if nodes[nid]["kind"] == "session"]
    agents = [nid for nid, _ in tree if nodes[nid]["kind"] != "session"]
    depth = dict(tree)

    def span(nid):
        n = nodes[nid]
        return parse_time(n.get("started")), parse_time(n.get("ended"))

    def secs(nid):
        s, e = span(nid)
        return (e - s).total_seconds() if s and e else 0.0

    def out_tokens(nid):
        return (nodes[nid].get("tokens") or {}).get("output", 0) or 0

    # commits a subagent claims; the session row shows only the rest
    claimed = {sha for a in agents for sha in nodes[a].get("commits", [])}
    all_commits = {sha for n in nodes.values() for sha in n.get("commits", [])}

    # phases, ordered by first start
    phases: dict[str, list[str]] = {}
    for a in sorted(agents, key=lambda i: (nodes[i].get("started") or "~", i)):
        phases.setdefault(nodes[a].get("phase") or UNPHASED, []).append(a)

    times = [t for nid in nodes for t in span(nid) if t]
    t0, t1 = (min(times), max(times)) if times else (None, None)
    agent_spans = [span(a) for a in agents if all(span(a))]

    def commit_link(sha):
        subj = subjects.get(sha, "")
        label = f'<code>{esc(sha[:7])}</code> {esc(subj)}'
        return f'<a href="{esc(gh)}/commit/{esc(sha)}">{label}</a>' if gh else label

    def model_chip(nid):
        n = nodes[nid]
        fam = model_family(n.get("model"))
        return f'<span class="chip m-{fam}">{esc(model_name(n.get("model")))}</span>'

    # ---- summary strip
    fam_counts: dict[str, int] = {}
    for a in agents:
        fam_counts[model_name(nodes[a].get("model"))] = fam_counts.get(model_name(nodes[a].get("model")), 0) + 1
    fam_text = " · ".join(f"{v} {esc(k)}" for k, v in sorted(fam_counts.items(), key=lambda kv: -kv[1]))
    total_out = sum(out_tokens(n) for n in nodes)
    total_cache = sum((nodes[n].get("tokens") or {}).get("cache_read", 0) or 0 for n in nodes)
    agent_time = sum(secs(a) for a in agents)
    stats = [
        ("Sessions", str(len(sessions)), ""),
        ("Agents", str(len(agents)), fam_text),
        ("Commits", str(len(all_commits)), "linked by Provenance trailers"),
        ("Elapsed", duration((t1 - t0).total_seconds()) if t0 else "–",
         f"{t0:%d %b %H:%M}–{t1:%H:%M} UTC" if t0 else ""),
        ("Agent time", duration(agent_time), f"peak {peak_concurrency(agent_spans)} at once"),
        ("Output tokens", compact(total_out), f"{compact(total_cache)} cache reads"),
    ]
    stats_html = "".join(
        f'<div class="stat"><dt>{esc(k)}</dt><dd>{esc(v)}</dd><dd class="sub">{s}</dd></div>' for k, v, s in stats)

    # ---- phase table
    prow = []
    for ph, ids in phases.items():
        sp = [span(a) for a in ids if all(span(a))]
        ps, pe = (min(s for s, _ in sp), max(e for _, e in sp)) if sp else (None, None)
        fams: dict[str, int] = {}
        for a in ids:
            fams[model_name(nodes[a].get("model"))] = fams.get(model_name(nodes[a].get("model")), 0) + 1
        commits = {sha for a in ids for sha in nodes[a].get("commits", [])}
        prow.append(
            f'<tr><th scope="row"><a href="#{esc(slug(ph))}">{esc(ph)}</a></th>'
            f'<td class="num">{len(ids)}</td>'
            f'<td>{" · ".join(f"{v} {esc(k)}" for k, v in sorted(fams.items(), key=lambda kv: -kv[1]))}</td>'
            f'<td class="num">{hm(ps)}–{hm(pe)}</td>'
            f'<td class="num">{duration((pe - ps).total_seconds()) if ps else "–"}</td>'
            f'<td class="num">{duration(sum(secs(a) for a in ids))}</td>'
            f'<td class="num">{peak_concurrency(sp)}</td>'
            f'<td class="num">{compact(sum(out_tokens(a) for a in ids))}</td>'
            f'<td class="num">{len(commits)}</td></tr>')
    phase_table = (
        '<div class="scroll"><table class="phases"><thead><tr><th scope="col">Phase</th>'
        '<th scope="col" class="num">Agents</th><th scope="col">Models</th>'
        '<th scope="col" class="num">Window (UTC)</th><th scope="col" class="num">Elapsed</th>'
        '<th scope="col" class="num">Agent time</th><th scope="col" class="num">Peak</th>'
        '<th scope="col" class="num">Output tokens</th><th scope="col" class="num">Commits</th></tr></thead>'
        f'<tbody>{"".join(prow)}</tbody></table></div>')

    timeline = render_timeline(nodes, sessions, phases, span, claimed, ctimes, subjects, t0, t1)

    # ---- hierarchy tables
    sections = []
    for ph, ids in phases.items():
        rows = []
        for a in ids:
            n = nodes[a]
            s, e = span(a)
            pg = n.get("parallel_group")
            group_size = sum(1 for x in ids if nodes[x].get("parallel_group") == pg) if pg else 0
            launch = (f'<span class="par" title="launched together: {esc(pg)}">‖ {group_size}</span>'
                      if pg else '<span class="solo">single</span>')
            indent = "↳ " * max(0, depth.get(a, 1) - 1)
            commits = n.get("commits", [])
            clist = "".join(f"<li>{commit_link(c)}</li>" for c in commits) or '<li class="none">none</li>'
            rows.append(
                f'<tr><td class="who"><span class="id">{esc(a)}</span>'
                f'<span class="title">{esc(indent)}{esc(n.get("title"))}</span></td>'
                f'<td>{model_chip(a)}<span class="mode">{esc(n.get("mode") or "")}</span></td>'
                f'<td>{launch}</td>'
                f'<td class="num">{hm(s)}–{hm(e)}</td><td class="num">{duration(secs(a))}</td>'
                f'<td class="num">{compact(out_tokens(a))}</td>'
                f'<td><ul class="commits">{clist}</ul></td></tr>')
        sections.append(
            f'<section class="phase" id="{esc(slug(ph))}"><h3>{esc(ph)}</h3>'
            '<div class="scroll"><table class="cards"><thead><tr><th scope="col">Agent</th>'
            '<th scope="col">Model · mode</th><th scope="col">Launch</th>'
            '<th scope="col" class="num">UTC</th><th scope="col" class="num">Time</th>'
            '<th scope="col" class="num">Out</th><th scope="col">Commits</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></section>')

    # ---- sessions: own commits and summaries
    sess_html = []
    for sid in sessions:
        n = nodes[sid]
        own = [c for c in n.get("commits", []) if c not in claimed]
        paths = n.get("summary") or []
        paths = [paths] if isinstance(paths, str) else list(paths)
        summaries = []
        for p in paths:
            f = Path(repo) / p
            if not f.is_file():
                summaries.append(f'<p class="none">Summary file <code>{esc(p)}</code> not found.</p>')
                continue
            meta, body = md_to_html(f.read_text(encoding="utf-8"), head_shift=2)
            summaries.append(
                f'<article class="summary"><p class="src"><code>{esc(p)}</code></p>{body}</article>')
        s, e = span(sid)
        sess_html.append(
            f'<section class="session" id="{esc(slug(sid))}"><h3>{esc(n.get("title"))}</h3>'
            f'<p class="meta"><span class="id">{esc(sid)}</span> {model_chip(sid)} '
            f'{hm(s)}–{hm(e)} UTC · {len(n.get("commits", []))} commits, {len(own)} by the session itself · '
            f'{compact(out_tokens(sid))} output tokens</p>'
            f'<details><summary>Commits made by the session itself ({len(own)})</summary>'
            f'<ul class="commits">{"".join(f"<li>{commit_link(c)}</li>" for c in own)}</ul></details>'
            f'{"".join(summaries)}</section>')

    page = PAGE.format(
        title=esc(f"{repo_name(repo, gh)} provenance"),
        name=esc(repo_name(repo, gh)),
        stats=stats_html,
        phase_table=phase_table,
        timeline=timeline,
        sections="".join(sections),
        sessions="".join(sess_html),
        nodes=len(nodes),
        head=esc(head_sha(repo)),
        repo_link=(f'<a href="{esc(gh)}">{esc(gh.removeprefix("https://"))}</a>' if gh else ""),
    )
    return page


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "x"


def repo_name(repo: str, gh: str | None) -> str:
    return gh.rsplit("/", 1)[-1] if gh else Path(repo).name


def render_timeline(nodes, sessions, phases, span, claimed, ctimes, subjects, t0, t1) -> str:
    if not t0 or not t1 or t1 <= t0:
        return '<p class="none">No timestamps to draw.</p>'
    W, LABEL, PAD_R, TOP = 1100, 300, 16, 34
    ROW, HEAD = 15, 24
    plot_w = W - LABEL - PAD_R
    total = (t1 - t0).total_seconds()

    def x(t):
        return LABEL + plot_w * (t - t0).total_seconds() / total

    rows: list[tuple[str, str | None]] = [("session", s) for s in sessions]
    for ph, ids in phases.items():
        rows.append(("phase", ph))
        rows.extend(("agent", a) for a in ids)
    height = TOP + sum(HEAD if k == "phase" else ROW for k, _ in rows) + 8

    parts = [f'<svg class="timeline" viewBox="0 0 {W} {height}" role="img" '
             f'aria-label="Timeline of {len(nodes)} sessions and agents, UTC">']
    # hour grid
    first_hour = t0.replace(minute=0, second=0, microsecond=0)
    hours = []
    h = first_hour
    from datetime import timedelta
    while h <= t1:
        if h >= t0:
            hours.append(h)
        h += timedelta(hours=1)
    step = 1 if len(hours) <= 10 else 2
    for k, hh in enumerate(hours):
        xx = x(hh)
        parts.append(f'<line class="grid" x1="{xx:.1f}" x2="{xx:.1f}" y1="{TOP - 6}" y2="{height - 4}"/>')
        if k % step == 0:
            parts.append(f'<text class="tick" x="{xx:.1f}" y="{TOP - 12}" text-anchor="middle">{hh:%H:%M}</text>')
    parts.append(f'<text class="tick" x="{LABEL - 8}" y="{TOP - 12}" text-anchor="end">UTC, {t0:%d %b}</text>')

    y = TOP
    for kind, nid in rows:
        if kind == "phase":
            parts.append(f'<text class="phase-label" x="0" y="{y + 16}">{esc(nid)}</text>')
            parts.append(f'<line class="phase-rule" x1="0" x2="{W - PAD_R}" y1="{y + 21}" y2="{y + 21}"/>')
            y += HEAD
            continue
        n = nodes[nid]
        s, e = span(nid)
        title = n.get("title") or ""
        short = title if len(title) <= 34 else title[:33] + "…"
        parts.append(f'<text class="row-id" x="0" y="{y + 11}">{esc(nid)}</text>'
                     f'<text class="row-title" x="74" y="{y + 11}">{esc(short)}</text>')
        if s and e:
            fam = model_family(n.get("model"))
            bx, bw = x(s), max(2.0, x(e) - x(s))
            tip = f"{nid} · {title} · {model_name(n.get('model'))} · {s:%H:%M}–{e:%H:%M} UTC"
            parts.append(f'<rect class="bar m-{fam}" x="{bx:.1f}" y="{y + 3}" width="{bw:.1f}" height="{ROW - 5}" '
                         f'rx="2"><title>{esc(tip)}</title></rect>')
        shas = n.get("commits", [])
        if kind == "session":
            shas = [c for c in shas if c not in claimed]
        for c in shas:
            ct = ctimes.get(c)
            if ct and t0 <= ct <= t1:
                cx = x(ct)
                parts.append(f'<circle class="commit" cx="{cx:.1f}" cy="{y + ROW / 2 - 0.5:.1f}" r="2.6">'
                             f'<title>{esc(c[:7])} {esc(subjects.get(c, ""))} ({ct:%H:%M} UTC)</title></circle>')
        y += ROW
    parts.append("</svg>")
    legend = ('<div class="legend"><span><i class="sw m-opus"></i>Opus</span>'
              '<span><i class="sw m-sonnet"></i>Sonnet</span><span><i class="sw m-haiku"></i>Haiku</span>'
              '<span><i class="dot"></i>commit (hover for subject)</span></div>')
    return legend + f'<div class="scroll">{"".join(parts)}</div>'


PAGE = """<title>{title}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>
/* Layout: one reading column; wide tables and the timeline scroll inside their own boxes. */
:root {{
  --bg: #f5f7fa; --surface: #ffffff; --ink: #17212d; --muted: #5a6677; --rule: #d8dee7;
  --accent: #1d5ea8; --opus: #6a4cc2; --sonnet: #0f8276; --haiku: #b8720c; --commit: #17212d;
  --font-display: "Space Grotesk", "Helvetica Neue", Arial, sans-serif;
  --font-body: "IBM Plex Sans", -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #0f141b; --surface: #161d27; --ink: #e3e8ef; --muted: #97a2b2; --rule: #2a3442;
  --accent: #74a9ea; --opus: #a891f2; --sonnet: #3dbfb1; --haiku: #e6a849; --commit: #e3e8ef;
  color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #0f141b; --surface: #161d27; --ink: #e3e8ef; --muted: #97a2b2; --rule: #2a3442;
  --accent: #74a9ea; --opus: #a891f2; --sonnet: #3dbfb1; --haiku: #e6a849; --commit: #e3e8ef;
  color-scheme: dark; }}
body {{ background: var(--bg); color: var(--ink); font: 15px/1.55 var(--font-body); }}
.wrap {{ max-width: 1160px; margin: 0 auto; padding-block: 40px 64px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 44px; }}
.wrap > * {{ min-width: 0; }}
h1, h2, h3, h4, h5 {{ font-family: var(--font-display); text-wrap: balance; line-height: 1.2; margin: 0; }}
h1 {{ font-size: 2.1rem; font-weight: 600; letter-spacing: -0.01em; }}
h2 {{ font-size: 1.35rem; font-weight: 600; }}
h3 {{ font-size: 1.08rem; font-weight: 600; }}
a {{ color: var(--accent); text-underline-offset: 2px; }}
a:focus-visible, summary:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
code, .id, .num {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
code {{ font-size: 0.86em; }}
.eyebrow {{ font: 500 0.75rem var(--font-mono); letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); margin: 0 0 6px; }}
.lede {{ color: var(--muted); max-width: 70ch; margin: 10px 0 0; }}
section > h2 {{ margin-bottom: 6px; }}
section > .note {{ color: var(--muted); margin: 0 0 16px; max-width: 75ch; }}
dl.stats {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1px; margin: 22px 0 0;
  background: var(--rule); border: 1px solid var(--rule); border-radius: 6px; overflow: hidden; }}
.stat {{ background: var(--surface); padding: 14px 16px; display: grid; gap: 2px; align-content: start; }}
.stat dt {{ font: 500 0.72rem var(--font-mono); letter-spacing: 0.07em; text-transform: uppercase; color: var(--muted); }}
.stat dd {{ margin: 0; font: 600 1.5rem var(--font-display); font-variant-numeric: tabular-nums; }}
.stat dd.sub {{ font: 0.8rem var(--font-body); color: var(--muted); }}
.scroll {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.86rem; }}
th, td {{ text-align: left; vertical-align: top; padding: 7px 10px; border-bottom: 1px solid var(--rule); }}
thead th {{ font: 500 0.7rem var(--font-mono); letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); white-space: nowrap; }}
.num {{ text-align: right; white-space: nowrap; }}
table.phases th[scope=row] {{ font-weight: 500; }}
table.cards {{ min-width: 920px; }}
td.who {{ min-width: 220px; }}
td.who .id {{ display: block; font-size: 0.74rem; color: var(--muted); }}
td.who .title {{ font-weight: 500; }}
.chip {{ display: inline-block; font: 500 0.72rem var(--font-mono); padding: 1px 7px; border-radius: 999px;
  border: 1px solid currentColor; white-space: nowrap; }}
.chip.m-opus {{ color: var(--opus); }} .chip.m-sonnet {{ color: var(--sonnet); }} .chip.m-haiku {{ color: var(--haiku); }}
.chip.m-other, .chip.m-fable {{ color: var(--muted); }}
.mode {{ display: block; font-size: 0.75rem; color: var(--muted); margin-top: 3px; }}
.par {{ font: 500 0.78rem var(--font-mono); color: var(--accent); white-space: nowrap; }}
.solo {{ font-size: 0.78rem; color: var(--muted); }}
ul.commits {{ list-style: none; margin: 0; padding: 0; display: grid; gap: 3px; }}
ul.commits a {{ color: var(--ink); text-decoration-color: var(--rule); }}
ul.commits code {{ color: var(--accent); margin-right: 4px; }}
.none {{ color: var(--muted); }}
.phase {{ display: grid; gap: 10px; margin-top: 26px; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 0.8rem; color: var(--muted); margin-bottom: 10px; }}
.legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
.sw {{ width: 14px; height: 9px; border-radius: 2px; display: inline-block; }}
.sw.m-opus {{ background: var(--opus); }} .sw.m-sonnet {{ background: var(--sonnet); }} .sw.m-haiku {{ background: var(--haiku); }}
.dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--commit); display: inline-block; }}
svg.timeline {{ width: 100%; min-width: 900px; height: auto; display: block; font-family: var(--font-body); }}
svg .grid {{ stroke: var(--rule); stroke-width: 1; }}
svg .tick {{ fill: var(--muted); font: 10.5px var(--font-mono); }}
svg .phase-label {{ fill: var(--ink); font: 600 12px var(--font-display); }}
svg .phase-rule {{ stroke: var(--rule); }}
svg .row-id {{ fill: var(--muted); font: 10px var(--font-mono); }}
svg .row-title {{ fill: var(--ink); font-size: 11px; }}
svg .bar.m-opus {{ fill: var(--opus); }} svg .bar.m-sonnet {{ fill: var(--sonnet); }} svg .bar.m-haiku {{ fill: var(--haiku); }}
svg .bar.m-other, svg .bar.m-fable {{ fill: var(--muted); }}
svg .commit {{ fill: var(--commit); stroke: var(--surface); stroke-width: 1; }}
.session {{ display: grid; gap: 12px; }}
.session .meta {{ margin: 0; color: var(--muted); font-size: 0.86rem; display: flex; flex-wrap: wrap; gap: 4px 10px; align-items: center; }}
details {{ background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 10px 14px; }}
details summary {{ cursor: pointer; font-weight: 500; }}
details ul.commits {{ margin-top: 10px; font-size: 0.86rem; }}
article.summary {{ background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 18px 22px; max-width: 80ch; }}
article.summary .src {{ margin: 0 0 4px; color: var(--muted); font-size: 0.8rem; }}
article.summary h3 {{ font-size: 1.2rem; margin: 6px 0 4px; }}
article.summary h4 {{ font-size: 1rem; margin: 18px 0 4px; }}
article.summary h5 {{ font-size: 0.92rem; margin: 14px 0 4px; }}
article.summary p {{ margin: 6px 0; }}
article.summary ul, article.summary ol {{ margin: 4px 0; padding-left: 1.4em; }}
article.summary li {{ margin: 3px 0; }}
footer {{ color: var(--muted); font-size: 0.82rem; border-top: 1px solid var(--rule); padding-top: 14px; }}
@media (min-width: 700px) {{ dl.stats {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
@media (min-width: 1100px) {{ dl.stats {{ grid-template-columns: repeat(6, minmax(0, 1fr)); }} }}
@media (max-width: 560px) {{ h1 {{ font-size: 1.7rem; }} .wrap {{ gap: 34px; padding-block: 28px 48px; }} article.summary {{ padding: 14px; }} }}
</style>
<div class="wrap">
<header>
  <p class="eyebrow">Provenance report</p>
  <h1>{name}</h1>
  <p class="lede">How this repository was built: every Claude Code session and subagent, which phase it served,
  when it ran, and the commits it produced. Commits are tied to agents by their <code>Provenance:</code> trailers.
  {repo_link}</p>
  <dl class="stats">{stats}</dl>
</header>
<section>
  <h2>Phases</h2>
  <p class="note">Peak is the most agents running at the same time. Agent time adds up every agent's wall time, so it exceeds elapsed time where agents ran in parallel.</p>
  {phase_table}
</section>
<section>
  <h2>Timeline</h2>
  <p class="note">One bar per agent, coloured by model. Dots are commits, placed at their commit time on the row of the agent whose work they contain. The session row shows only the commits no subagent claims.</p>
  {timeline}
</section>
<section>
  <h2>Hierarchy</h2>
  <p class="note">Agents are grouped by phase and listed in launch order; ↳ marks an agent launched by another agent rather than by a session. ‖ marks agents launched in the same message to run in parallel, and the number is the group's size.</p>
  {sections}
</section>
<section>
  <h2>Sessions</h2>
  {sessions}
</section>
<footer>Generated by <code>tools/provenance/provenance.py render --format report</code> from
<code>provenance/graph.jsonl</code> ({nodes} nodes) at commit <code>{head}</code>.</footer>
</div>
"""
