#!/usr/bin/env python3
"""Provenance tooling: extract Claude Code session/subagent hierarchy into
provenance/graph.jsonl, link commits via `Provenance:` trailers, render graphs.

Standard library only (Python >= 3.11). See provenance/README.md.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path

KINDS = ("session", "subagent", "workflow", "external")
MODES = ("foreground", "background", "worktree")
# Fields refreshed from transcripts on every extract; everything else is hand-set and preserved.
AUTO_FIELDS = ("parent", "parallel_group", "agent_type", "model", "mode",
               "started", "ended", "status", "tool_calls", "tokens", "outputs")
FIELD_ORDER = ("id", "kind", "parent", "parallel_group", "phase", "title", "agent_type", "model", "mode",
               "started", "ended", "status", "tool_calls", "tokens", "outputs", "commits", "summary")
WRITE_TOOLS = {"Write": "file_path", "Edit": "file_path", "MultiEdit": "file_path",
               "NotebookEdit": "notebook_path"}
PRIVATE_PATTERNS = [
    ("home path", re.compile(r"/Users/|/home/|/private/(?:tmp|var)/")),
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
]
ID_RE = re.compile(r"^(S|A|X)-[A-Za-z0-9][A-Za-z0-9_.-]*$")
DEFAULT_REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- helpers

def scrub(text: str | None, repo: str | None = None) -> str | None:
    """Remove paths and emails from free text (titles)."""
    if text is None:
        return None
    if repo:
        text = text.replace(repo.rstrip("/") + "/", "")
    text = re.sub(r"(?:/Users|/home)/[^\s'\"),;]*", "<path>", text)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "<email>", text)
    return text.strip()


def repo_relative(path: str | None, repo: str) -> str | None:
    """Return path relative to repo root, or None if outside the repo."""
    if not path or not isinstance(path, str):
        return None
    root = os.path.normpath(repo)
    p = os.path.normpath(path)
    if not os.path.isabs(p):
        return None
    if p == root or not p.startswith(root + os.sep):
        return None
    return os.path.relpath(p, root)


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    return out


def short_hash(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:8]


def load_graph(path: Path) -> dict[str, dict]:
    nodes: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                n = json.loads(line)
                nodes[n["id"]] = n
    return nodes


def save_graph(path: Path, nodes: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for nid in sorted(nodes):
        n = nodes[nid]
        ordered = {k: n[k] for k in FIELD_ORDER if k in n}
        ordered.update({k: v for k, v in n.items() if k not in ordered})
        lines.append(json.dumps(ordered, sort_keys=False, ensure_ascii=False))
    path.write_text("".join(l + "\n" for l in lines), encoding="utf-8")


def merge_node(existing: dict | None, fresh: dict) -> dict:
    """Update auto fields from `fresh`; keep hand-set fields (title, summary, commits, ...)."""
    if existing is None:
        return fresh
    merged = dict(existing)
    for k, v in fresh.items():
        if k in AUTO_FIELDS or k in ("id", "kind") or k not in merged:
            merged[k] = v
    return merged


# ---------------------------------------------------------------- transcript analysis

def analyse_transcript(path: Path, repo: str) -> dict:
    """Summarise one transcript file (no content kept except Agent launches' metadata)."""
    entries = read_jsonl(path)
    times = [e["timestamp"] for e in entries if isinstance(e.get("timestamp"), str)]
    tool_calls: collections.Counter = collections.Counter()
    seen_tool_ids: set[str] = set()
    usage_by_msg: dict[str, dict] = {}
    models: collections.Counter = collections.Counter()
    outputs: set[str] = set()
    launches: dict[str, dict] = {}  # tool_use id -> launch info
    msg_agents: dict[str, list[str]] = collections.defaultdict(list)
    last_stop = None
    for e in entries:
        if e.get("type") != "assistant":
            continue
        msg = e.get("message") or {}
        mid = msg.get("id") or e.get("uuid") or ""
        if msg.get("model") and not str(msg["model"]).startswith("<"):
            models[msg["model"]] += 1
        if isinstance(msg.get("usage"), dict):
            usage_by_msg[mid] = msg["usage"]
        if msg.get("stop_reason"):
            last_stop = msg["stop_reason"]
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for c in content:
            if not isinstance(c, dict) or c.get("type") != "tool_use":
                continue
            tid = c.get("id")
            if tid in seen_tool_ids:
                continue
            seen_tool_ids.add(tid)
            name = c.get("name") or "?"
            tool_calls[name] += 1
            inp = c.get("input") if isinstance(c.get("input"), dict) else {}
            if name in WRITE_TOOLS:
                rel = repo_relative(inp.get(WRITE_TOOLS[name]), repo)
                if rel:
                    outputs.add(rel)
            if name in ("Agent", "Task"):
                launches[tid] = {
                    "message_id": mid,
                    "description": inp.get("description"),
                    "model": inp.get("model"),
                    "subagent_type": inp.get("subagent_type"),
                    "isolation": inp.get("isolation"),
                    "background": bool(inp.get("run_in_background")),
                }
                msg_agents[mid].append(tid)
    tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_creation": 0}
    for u in usage_by_msg.values():
        tokens["input"] += int(u.get("input_tokens") or 0)
        tokens["output"] += int(u.get("output_tokens") or 0)
        tokens["cache_read"] += int(u.get("cache_read_input_tokens") or 0)
        tokens["cache_creation"] += int(u.get("cache_creation_input_tokens") or 0)
    parallel = {tid: mid for mid, tids in msg_agents.items() if len(tids) > 1 for tid in tids}
    return {
        "started": min(times) if times else None,
        "ended": max(times) if times else None,
        "tool_calls": dict(sorted(tool_calls.items())),
        "tokens": tokens if any(tokens.values()) else None,
        "outputs": sorted(outputs),
        "model": models.most_common(1)[0][0] if models else None,
        "launches": launches,
        "parallel_msg": parallel,  # tool_use id -> message id (only if >1 Agent in that message)
        "stop_reason": last_stop,
    }


def extract_session(projects_dir: Path, slug: str, session_id: str, repo: str,
                    title: str | None = None) -> dict[str, dict]:
    base = projects_dir / slug
    main = base / f"{session_id}.jsonl"
    if not main.exists():
        raise SystemExit(f"session transcript not found: {main.name} under project {slug}")
    sid = f"S-{session_id[:8]}"
    info = analyse_transcript(main, repo)
    nodes: dict[str, dict] = {}
    nodes[sid] = {
        "id": sid, "kind": "session", "parent": None, "parallel_group": None,
        "title": scrub(title, repo) or "session", "agent_type": None, "model": info["model"],
        "mode": "foreground", "started": info["started"], "ended": info["ended"],
        "status": "recorded", "tool_calls": info["tool_calls"], "tokens": info["tokens"],
        "outputs": info["outputs"], "commits": [],
    }
    # owner of each Agent tool_use: node id + launch info
    owners: dict[str, tuple[str, dict, str | None]] = {}

    def register(owner_id: str, ainfo: dict):
        for tid, launch in ainfo["launches"].items():
            pm = ainfo["parallel_msg"].get(tid)
            grp = "P-" + short_hash(owner_id, pm) if pm else None
            owners[tid] = (owner_id, launch, grp)

    register(sid, info)
    sub_root = base / session_id / "subagents"
    agent_files = sorted(sub_root.rglob("agent-*.jsonl")) if sub_root.is_dir() else []
    agents = []
    for f in agent_files:
        agent_id = f.stem[len("agent-"):]
        meta_path = f.with_suffix(".meta.json")
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        ainfo = analyse_transcript(f, repo)
        nid = f"A-{agent_id[:8]}"
        agents.append((nid, meta, ainfo))
        register(nid, ainfo)
    for nid, meta, ainfo in agents:
        parent, launch, grp = owners.get(meta.get("toolUseId"), (sid, {}, None))
        mode = "foreground"
        if launch.get("isolation") == "worktree":
            mode = "worktree"
        elif launch.get("background") or meta.get("requestShape") == "background":
            mode = "background"
        desc = meta.get("description") or launch.get("description") or "subagent"
        stop = ainfo["stop_reason"]
        nodes[nid] = {
            "id": nid, "kind": "subagent", "parent": parent, "parallel_group": grp,
            "title": scrub(desc, repo),
            "agent_type": meta.get("agentType") or launch.get("subagent_type"),
            "model": ainfo["model"] or meta.get("model") or launch.get("model"),
            "mode": mode, "started": ainfo["started"], "ended": ainfo["ended"],
            "status": "complete" if stop == "end_turn" else "unknown",
            "tool_calls": ainfo["tool_calls"], "tokens": ainfo["tokens"],
            "outputs": ainfo["outputs"], "commits": [],
        }
    return nodes


# ---------------------------------------------------------------- git linking

def git(repo: str, *args: str) -> str:
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())
    return r.stdout


def git_trailers(repo: str) -> list[tuple[str, str, list[str]]]:
    """[(sha, subject, [node ids])] oldest first, for commits with Provenance trailers."""
    try:
        out = git(repo, "log", "--all", "--reverse", "--format=%H%x1f%s%x1f%(trailers:key=Provenance,valueonly,separator=%x1d)%x1e")
    except RuntimeError:
        return []
    res = []
    for rec in out.split("\x1e"):
        rec = rec.strip("\n")
        if not rec:
            continue
        parts = rec.split("\x1f")
        if len(parts) < 3:
            continue
        sha, subj, trl = parts[0].strip(), parts[1], parts[2]
        ids = [i.strip() for t in trl.split("\x1d") for i in t.replace("\n", ",").split(",") if i.strip()]
        if ids:
            res.append((sha, subj, ids))
    return res


def link_commits(nodes: dict[str, dict], repo: str) -> int:
    n = 0
    for sha, _subj, ids in git_trailers(repo):
        for i in ids:
            node = nodes.get(i)
            if node is None:
                continue
            commits = node.setdefault("commits", [])
            if sha not in commits:
                commits.append(sha)
                n += 1
    return n


def commit_subjects(repo: str, nodes: dict[str, dict]) -> dict[str, str]:
    shas = {s for n in nodes.values() for s in n.get("commits", [])}
    subj = {}
    if not shas:
        return subj
    try:
        out = git(repo, "log", "--all", "--format=%H%x1f%s")
        for line in out.splitlines():
            h, _, s = line.partition("\x1f")
            if h in shas:
                subj[h] = scrub(s, repo)
    except RuntimeError:
        pass
    return subj


# ---------------------------------------------------------------- rendering

def children_map(nodes: dict[str, dict]) -> dict[str | None, list[str]]:
    kids: dict[str | None, list[str]] = collections.defaultdict(list)
    for nid, n in nodes.items():
        p = n.get("parent")
        kids[p if p in nodes else None].append(nid)
    for k in kids:
        kids[k].sort(key=lambda i: (nodes[i].get("started") or "~", i))
    return kids


def phase_groups(ids: list[str], nodes: dict[str, dict]) -> list[tuple[str | None, list[str]]]:
    """Split sibling ids by their hand-set `phase`, phases ordered by first start."""
    groups: dict[str | None, list[str]] = {}
    for i in ids:
        groups.setdefault(nodes[i].get("phase"), []).append(i)
    return list(groups.items())


def parallel_groups(ids: list[str], nodes: dict[str, dict]) -> tuple[list[str], dict[str, list[str]]]:
    groups: dict[str, list[str]] = {}
    singles = []
    for c in ids:
        g = nodes[c].get("parallel_group")
        (groups.setdefault(g, []) if g else singles).append(c)
    return singles, groups


def safe(i: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", i)


def label(n: dict) -> str:
    parts = [n["id"], n.get("title") or ""]
    meta = " ".join(x for x in (n.get("model"), n.get("mode")) if x)
    if meta:
        parts.append(meta)
    return "\\n".join(p.replace('"', "'") for p in parts if p)


def render_mermaid(nodes: dict[str, dict], subjects: dict[str, str]) -> str:
    kids = children_map(nodes)
    out = ["flowchart TD"]
    emitted_commits: set[str] = set()
    edges: list[str] = []

    def mlabel(n):
        return label(n).replace("\\n", "<br/>")

    def emit(nid: str, indent: str):
        n = nodes[nid]
        shape = ('[["{}"]]' if n["kind"] == "session" else '["{}"]' if n["kind"] == "subagent" else '("{}")')
        out.append(f'{indent}{safe(nid)}{shape.format(mlabel(n))}')

    def emit_group(ids: list[str], indent: str):
        singles, groups = parallel_groups(ids, nodes)
        for c in singles:
            emit(c, indent)
        for g, members in groups.items():
            out.append(f'{indent}subgraph {safe(g)}["parallel {g}"]')
            for c in members:
                emit(c, indent + "  ")
            out.append(f"{indent}end")

    def walk(parent: str | None, indent: str):
        for ph, ids in phase_groups(kids.get(parent, []), nodes):
            if ph:
                out.append(f'{indent}subgraph PH_{safe(ph)}["{ph.replace(chr(34), chr(39))}"]')
                emit_group(ids, indent + "  ")
                out.append(f"{indent}end")
            else:
                emit_group(ids, indent)
        for c in kids.get(parent, []):
            if parent is not None:
                edges.append(f"{safe(parent)} --> {safe(c)}")
            walk(c, indent)

    walk(None, "  ")
    for nid in sorted(nodes):
        for sha in nodes[nid].get("commits", []):
            cid = "C_" + sha[:12]
            if cid not in emitted_commits:
                emitted_commits.add(cid)
                text = f"{sha[:7]} {subjects.get(sha, '')}".strip().replace('"', "'")
                out.append(f'  {cid}(("{text}"))')
            edges.append(f"{safe(nid)} -.-> {cid}")
    out.extend("  " + e for e in edges)
    return "\n".join(out) + "\n"


def render_dot(nodes: dict[str, dict], subjects: dict[str, str]) -> str:
    kids = children_map(nodes)
    out = ["digraph provenance {", "  rankdir=TB;", '  node [fontname="Helvetica", fontsize=10];']
    edges = []

    def emit(nid, indent):
        n = nodes[nid]
        shape = {"session": "box3d", "subagent": "box", "workflow": "hexagon"}.get(n["kind"], "ellipse")
        out.append(f'{indent}{safe(nid)} [shape={shape}, label="{label(n)}"];')

    def emit_group(ids, indent):
        singles, groups = parallel_groups(ids, nodes)
        for c in singles:
            emit(c, indent)
        for g, members in groups.items():
            out.append(f'{indent}subgraph cluster_{safe(g)} {{ label="parallel {g}"; style=dashed;')
            for c in members:
                emit(c, indent + "  ")
            out.append(f"{indent}}}")

    def walk(parent, indent):
        for ph, ids in phase_groups(kids.get(parent, []), nodes):
            if ph:
                ph_label = ph.replace('"', "'")
                out.append(f'{indent}subgraph cluster_PH_{safe(ph)} {{ label="{ph_label}"; style=rounded;')
                emit_group(ids, indent + "  ")
                out.append(f"{indent}}}")
            else:
                emit_group(ids, indent)
        for c in kids.get(parent, []):
            if parent is not None:
                edges.append(f"{safe(parent)} -> {safe(c)};")
            walk(c, indent)

    walk(None, "  ")
    seen = set()
    for nid in sorted(nodes):
        for sha in nodes[nid].get("commits", []):
            cid = "C_" + sha[:12]
            if cid not in seen:
                seen.add(cid)
                text = f"{sha[:7]} {subjects.get(sha, '')}".strip().replace('"', "'")
                out.append(f'  {cid} [shape=note, label="{text}"];')
            edges.append(f"{safe(nid)} -> {cid} [style=dashed];")
    out.extend("  " + e for e in edges)
    out.append("}")
    return "\n".join(out) + "\n"


HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Provenance timeline</title>
<style>
body{font:13px/1.4 system-ui,sans-serif;margin:16px;color:#222}
svg text{font-size:11px}.lane:hover rect.bar{stroke:#000}
#tip{position:fixed;background:#fffbe6;border:1px solid #999;padding:6px 8px;display:none;pointer-events:none;max-width:420px;white-space:pre-wrap}
.legend span{display:inline-block;margin-right:12px}.sw{width:10px;height:10px;display:inline-block;margin-right:4px}
</style></head><body>
<h2>Provenance timeline</h2>
<p class="legend"></p>
<div id="chart"></div><div id="tip"></div>
<script>
const NODES = __DATA__;
const SUBJECTS = __SUBJECTS__;
const COLORS = {session:"#4c78a8",subagent:"#f58518",workflow:"#54a24b",external:"#b279a2"};
const byId = Object.fromEntries(NODES.map(n=>[n.id,n]));
const kids = {};
NODES.forEach(n=>{const p = byId[n.parent]?n.parent:"";(kids[p]=kids[p]||[]).push(n)});
Object.values(kids).forEach(a=>a.sort((x,y)=>(x.started||"~").localeCompare(y.started||"~")||x.id.localeCompare(y.id)));
const rows=[];
(function walk(p,d){(kids[p]||[]).forEach(n=>{rows.push({n,d});walk(n.id,d+1)})})("",0);
const t=s=>s?Date.parse(s):NaN;
const times=NODES.flatMap(n=>[t(n.started),t(n.ended)]).filter(x=>!isNaN(x));
const t0=Math.min(...times,Infinity),t1=Math.max(...times,-Infinity);
const span=Math.max(t1-t0,1);
const LW=330,W=1100,RH=22,TOP=30;
const NS="http://www.w3.org/2000/svg";
function el(tag,attrs,text){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);if(text!==undefined)e.textContent=text;return e}
const svg=el("svg",{width:W,height:TOP+rows.length*RH+10});
const tip=document.getElementById("tip");
const groupColor={};
rows.forEach((r,i)=>{
  const n=r.n,y=TOP+i*RH;
  const g=el("g",{class:"lane"});
  g.appendChild(el("text",{x:6+r.d*14,y:y+15},n.id+" "+(n.title||"")));
  let s=t(n.started),e=t(n.ended);
  if(!isNaN(s)){
    if(isNaN(e))e=s;
    const x=LW+(s-t0)/span*(W-LW-10),w=Math.max((e-s)/span*(W-LW-10),3);
    const bar=el("rect",{class:"bar",x:x,y:y+3,width:w,height:RH-8,fill:COLORS[n.kind]||"#888",rx:2,"fill-opacity":n.mode==="background"?0.6:1});
    g.appendChild(bar);
    if(n.parallel_group){
      g.appendChild(el("text",{x:x+w+4,y:y+15,fill:"#666"},"|| "+n.parallel_group));
    }
    (n.commits||[]).forEach((c,k)=>g.appendChild(el("circle",{cx:x+w-3-k*9,cy:y+RH/2,r:3,fill:"#222"})));
  }
  g.addEventListener("mousemove",ev=>{
    const lines=[n.id+"  ["+n.kind+"]",n.title||"",
      "model: "+(n.model||"-")+"  mode: "+(n.mode||"-")+"  status: "+(n.status||"-"),
      "start: "+(n.started||"-"),"end: "+(n.ended||"-"),
      "tools: "+JSON.stringify(n.tool_calls||{}),
      "outputs: "+((n.outputs||[]).length)];
    (n.commits||[]).forEach(c=>lines.push("commit "+c.slice(0,7)+" "+(SUBJECTS[c]||"")));
    tip.textContent=lines.join("\\n");tip.style.display="block";
    tip.style.left=(ev.clientX+14)+"px";tip.style.top=(ev.clientY+14)+"px"});
  g.addEventListener("mouseleave",()=>tip.style.display="none");
  svg.appendChild(g);
});
if(isFinite(t0)){
  for(let k=0;k<=5;k++){
    const x=LW+k/5*(W-LW-10);
    svg.appendChild(el("line",{x1:x,x2:x,y1:TOP-6,y2:TOP+rows.length*RH,stroke:"#ddd"}));
    svg.appendChild(el("text",{x:x,y:12,"text-anchor":"middle"},new Date(t0+k/5*span).toISOString().replace("T"," ").slice(5,16)));
  }
}
document.getElementById("chart").appendChild(svg);
document.querySelector(".legend").innerHTML=Object.entries(COLORS).map(([k,c])=>'<span><i class="sw" style="background:'+c+'"></i>'+k+'</span>').join("")+'<span>dots = commits; "|| P-x" = launched in parallel</span>';
</script></body></html>
"""


def render_html(nodes: dict[str, dict], subjects: dict[str, str]) -> str:
    def js(o):
        return json.dumps(o, ensure_ascii=False).replace("</", "<\\/")
    data = [nodes[i] for i in sorted(nodes)]
    return HTML_TEMPLATE.replace("__DATA__", js(data)).replace("__SUBJECTS__", js(subjects))


# ---------------------------------------------------------------- check

def check_graph(path: Path) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"{path.name}: missing"]
    seen: dict[str, int] = {}
    nodes: dict[str, dict] = {}
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            n = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {ln}: invalid JSON ({e})")
            continue
        nid = n.get("id")
        if not isinstance(nid, str) or not ID_RE.match(nid):
            errors.append(f"line {ln}: bad id {nid!r}")
            continue
        if nid in seen:
            errors.append(f"line {ln}: duplicate id {nid} (first on line {seen[nid]})")
        seen[nid] = ln
        nodes[nid] = n
        if n.get("kind") not in KINDS:
            errors.append(f"{nid}: bad kind {n.get('kind')!r}")
        if n.get("mode") not in (None, *MODES):
            errors.append(f"{nid}: bad mode {n.get('mode')!r}")
        for label_, pat in PRIVATE_PATTERNS:
            m = pat.search(line)
            if m:
                errors.append(f"{nid}: private data pattern ({label_}): {m.group(0)!r}")
    for nid, n in nodes.items():
        p = n.get("parent")
        if p is not None and p not in nodes:
            errors.append(f"{nid}: parent {p} not found")
        cur, hops = p, 0
        while cur in nodes and hops <= len(nodes):
            cur = nodes[cur].get("parent")
            hops += 1
        if hops > len(nodes):
            errors.append(f"{nid}: parent cycle")
        for o in n.get("outputs") or []:
            if os.path.isabs(o) or ".." in Path(o).parts:
                errors.append(f"{nid}: output path not repo-relative: {o}")
    return errors


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="provenance", description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=str(DEFAULT_REPO), help="repo root (default: this repo)")
    ap.add_argument("--graph", help="graph file (default: <repo>/provenance/graph.jsonl)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="merge a session and its subagents into the graph")
    p.add_argument("--project-slug", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--title")
    p.add_argument("--projects-dir", default=str(Path.home() / ".claude" / "projects"))

    p = sub.add_parser("add", help="hand-add or update a node")
    p.add_argument("--id", required=True)
    p.add_argument("--kind", default="external", choices=KINDS)
    p.add_argument("--parent")
    p.add_argument("--title", required=True)
    p.add_argument("--model")
    p.add_argument("--agent-type")
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--started")
    p.add_argument("--ended")
    p.add_argument("--status")
    p.add_argument("--summary")

    p = sub.add_parser("annotate", help="set hand-kept fields (phase, title, summary) on existing nodes")
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--phase", help="phase label; an empty string clears it")
    p.add_argument("--title")
    p.add_argument("--summary", nargs="+", help="repo-relative session summary path(s)")

    sub.add_parser("link", help="fill commits from `Provenance:` git trailers")

    p = sub.add_parser("render", help="render graph")
    p.add_argument("--format", choices=("mermaid", "dot", "html", "report"), default="mermaid")
    p.add_argument("--out")

    sub.add_parser("check", help="validate graph.jsonl")

    argv = list(sys.argv[1:] if argv is None else argv)
    # slugs start with '-', which argparse mistakes for an option: glue them with '='
    for i, tok in enumerate(argv[:-1]):
        if tok == "--project-slug":
            argv[i:i + 2] = [f"--project-slug={argv[i + 1]}"]
            break
    a = ap.parse_args(argv)
    repo = str(Path(a.repo))
    graph = Path(a.graph) if a.graph else Path(repo) / "provenance" / "graph.jsonl"

    if a.cmd == "extract":
        fresh = extract_session(Path(a.projects_dir), a.project_slug, a.session, repo, a.title)
        nodes = load_graph(graph)
        for nid, n in fresh.items():
            if nid in nodes and not a.title and n["kind"] == "session":
                n["title"] = nodes[nid].get("title", n["title"])
            nodes[nid] = merge_node(nodes.get(nid), n)
            if a.title and n["kind"] == "session":
                nodes[nid]["title"] = n["title"]
        save_graph(graph, nodes)
        print(f"merged {len(fresh)} nodes into {graph.name}", file=sys.stderr)
    elif a.cmd == "add":
        if not ID_RE.match(a.id):
            raise SystemExit(f"bad id {a.id!r} (expected S-…, A-… or X-…)")
        nodes = load_graph(graph)
        if a.parent and a.parent not in nodes:
            raise SystemExit(f"parent {a.parent} not in graph")
        fresh = {"id": a.id, "kind": a.kind, "parent": a.parent, "parallel_group": None,
                 "title": scrub(a.title, repo), "agent_type": a.agent_type, "model": a.model,
                 "mode": a.mode, "started": a.started, "ended": a.ended, "status": a.status or "manual",
                 "tool_calls": {}, "tokens": None, "outputs": [], "commits": []}
        if a.summary:
            fresh["summary"] = a.summary
        old = nodes.get(a.id, {})
        nodes[a.id] = {**old, **{k: v for k, v in fresh.items() if v not in (None, {}, []) or k not in old}}
        save_graph(graph, nodes)
    elif a.cmd == "annotate":
        nodes = load_graph(graph)
        missing = [i for i in a.ids if i not in nodes]
        if missing:
            raise SystemExit(f"not in graph: {', '.join(missing)}")
        for i in a.ids:
            n = nodes[i]
            if a.phase is not None:
                if a.phase:
                    n["phase"] = scrub(a.phase, repo)
                else:
                    n.pop("phase", None)
            if a.title:
                n["title"] = scrub(a.title, repo)
            if a.summary:
                n["summary"] = a.summary[0] if len(a.summary) == 1 else list(a.summary)
        save_graph(graph, nodes)
    elif a.cmd == "link":
        nodes = load_graph(graph)
        n = link_commits(nodes, repo)
        save_graph(graph, nodes)
        print(f"linked {n} new commit references", file=sys.stderr)
    elif a.cmd == "render":
        nodes = load_graph(graph)
        link_commits(nodes, repo)  # in-memory only, so output is current
        subjects = commit_subjects(repo, nodes)
        if a.format == "report":
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from report import render_report
            text = render_report(nodes, subjects, repo)
        else:
            text = {"mermaid": render_mermaid, "dot": render_dot, "html": render_html}[a.format](nodes, subjects)
        if a.out and a.format == "mermaid" and a.out.endswith(".md"):
            text = ("# Provenance graph\n\nGenerated by `tools/provenance/provenance.py render --format mermaid "
                    "--out provenance/graph.md`. Sessions and agents are grouped by phase, then by parallel "
                    "launch; dotted edges lead to commits.\n\n```mermaid\n" + text + "```\n")
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    elif a.cmd == "check":
        errs = check_graph(graph)
        for e in errs:
            print("ERROR:", e, file=sys.stderr)
        print("graph OK" if not errs else f"{len(errs)} problem(s)", file=sys.stderr)
        return 1 if errs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
