# Provenance

Records how this project was built by Claude Code sessions and subagents, so the hierarchy of tasks and sessions can be redrawn and tied to commits. Tooling: `tools/provenance/provenance.py` (Python >= 3.8 stdlib only; tests: `python3 -m unittest` in `tools/provenance/`).

## `graph.jsonl`
One JSON node per line, sorted by `id`, merged by `id` (never append duplicates).

| field | meaning |
|---|---|
| `id` | session `S-<first 8 of sessionId>`, subagent `A-<first 8 of agentId>`, hand-made `X-<name>` |
| `kind` | `session` \| `subagent` \| `workflow` \| `external` (other Claude sessions, cloud sessions, Cursor runs) |
| `parent` | id of the launching node, or null |
| `parallel_group` | `P-<hash>` shared by Agent calls launched in the same assistant message; else null |
| `title` | the agent `description`, or hand-given |
| `agent_type`, `model`, `mode` | `mode` is `foreground` \| `background` \| `worktree` |
| `started`, `ended` | ISO timestamps of first/last transcript entry |
| `status` | `complete`, `unknown`, `recorded`, or hand-set |
| `tool_calls` | count by tool name |
| `tokens` | input / output / cache_read / cache_creation (summed once per API message) |
| `outputs` | repo-relative paths written via Write/Edit tools (paths outside the repo are dropped) |
| `commits` | full SHAs, filled from git trailers |
| `summary` | repo-relative path of the session summary (sessions) |

`extract` refreshes timestamps, counts, parent, mode, outputs; it preserves hand-set `title`, `summary`, `commits` and extra fields. Re-running is idempotent.

**Privacy (public repo):** graph.jsonl never holds prompts, message text, thinking, tool results, absolute paths, usernames or emails. Titles are scrubbed of `/Users/…`, `/home/…` and emails. `check` fails on any such pattern.

## Commit linkage
Each commit carries a trailer naming the nodes responsible:

    Provenance: S-838f5492, A-a471ad51

`link` (and `render`) read `git log --all` and fill `commits`.

## Session summaries
`provenance/sessions/YYYY-MM-DD-<slug>.md`, written by hand/by the session at wrap-up, frontmatter `node: S-…`, `date`, `title`, `model`; sections: **Goal**, **What happened** (chronological, noting which subagents ran in parallel), **Decisions** (and who made each: user or agent), **Outcomes / commits**, **Open items**. No verbatim transcripts; no secrets or personal paths.

## Commands
Slugs begin with `-`; the CLI handles this (`--project-slug -Users-s-dev-EMU` works). Global options `--repo ROOT` and `--graph FILE` go before the subcommand.

    python3 tools/provenance/provenance.py extract --project-slug SLUG --session ID [--title T]
    python3 tools/provenance/provenance.py add --id X-cursor-1 --kind external --parent S-838f5492 --title "Cursor run: ..." [--model ..] [--started ..]
    python3 tools/provenance/provenance.py link
    python3 tools/provenance/provenance.py render --format mermaid|dot|html [--out PATH]
    python3 tools/provenance/provenance.py check

`render --format html` writes one self-contained timeline (bars per node, nested by hierarchy; dots mark commits; `|| P-x` marks parallel launches).
