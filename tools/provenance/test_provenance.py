import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import provenance as P

HERE = Path(__file__).parent
PROJECTS = HERE / "fixtures" / "projects"
SLUG = "-fixture-repo"
SESSION = "11111111-aaaa-bbbb-cccc-000000000001"
REPO = "/fixture/repo"


def extract():
    return P.extract_session(PROJECTS, SLUG, SESSION, REPO, title="Fixture session")


class ExtractTests(unittest.TestCase):
    def test_parallel_grouping(self):
        n = extract()
        a, b, c = n["A-aaa11122"], n["A-bbb11122"], n["A-ccc11122"]
        self.assertIsNotNone(a["parallel_group"])
        self.assertEqual(a["parallel_group"], b["parallel_group"])
        self.assertIsNone(c["parallel_group"])
        self.assertEqual(a["parent"], "S-11111111")
        self.assertEqual(a["mode"], "background")
        self.assertEqual(c["mode"], "worktree")

    def test_nested_subagent(self):
        n = extract()
        d = n["A-ddd11122"]
        self.assertEqual(d["parent"], "A-aaa11122")
        self.assertIsNone(d["parallel_group"])

    def test_counts_tokens_times(self):
        s = extract()["S-11111111"]
        self.assertEqual(s["tool_calls"]["Agent"], 3)
        self.assertEqual(s["tool_calls"]["Write"], 2)
        # usage de-duplicated per message id: 4 messages in main transcript
        self.assertEqual(s["tokens"]["output"], 4 * 5)
        self.assertEqual(s["started"], "2026-01-01T10:00:00.000Z")
        self.assertEqual(s["ended"], "2026-01-01T10:30:00.000Z")

    def test_privacy(self):
        n = extract()
        self.assertEqual(n["S-11111111"]["outputs"], ["docs/a.md", "src/lib.rs"])
        self.assertEqual(n["A-bbb11122"]["outputs"], ["docs/b.md"])
        blob = json.dumps(n)
        for bad in ("/Users/", "bob@", "SYNTHETIC PROMPT", "secret.txt", "/fixture/repo"):
            self.assertNotIn(bad, blob)
        self.assertIn("<path>", n["A-bbb11122"]["title"])
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "graph.jsonl"
            P.save_graph(g, n)
            self.assertEqual(P.check_graph(g), [])


class MergeTests(unittest.TestCase):
    def test_idempotent_and_preserves_hand_fields(self):
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "graph.jsonl"
            args = ["--repo", REPO, "--graph", str(g), "extract", "--project-slug", SLUG,
                    "--session", SESSION, "--projects-dir", str(PROJECTS)]
            self.assertEqual(P.main(args + ["--title", "First"]), 0)
            first = g.read_text()
            self.assertEqual(P.main(args), 0)
            self.assertEqual(g.read_text(), first)
            nodes = P.load_graph(g)
            nodes["S-11111111"]["summary"] = "provenance/sessions/x.md"
            nodes["S-11111111"]["commits"] = ["abc"]
            nodes["A-aaa11122"]["title"] = "Hand title"
            P.save_graph(g, nodes)
            P.main(args)
            nodes = P.load_graph(g)
            self.assertEqual(nodes["S-11111111"]["summary"], "provenance/sessions/x.md")
            self.assertEqual(nodes["S-11111111"]["commits"], ["abc"])
            self.assertEqual(nodes["S-11111111"]["title"], "First")
            self.assertEqual(nodes["A-aaa11122"]["title"], "Hand title")

    def test_add_and_check(self):
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "graph.jsonl"
            base = ["--repo", REPO, "--graph", str(g)]
            P.main(base + ["extract", "--project-slug", SLUG, "--session", SESSION,
                           "--projects-dir", str(PROJECTS)])
            P.main(base + ["add", "--id", "X-cursor1", "--parent", "S-11111111", "--title", "Cursor run"])
            self.assertEqual(P.main(base + ["check"]), 0)
            nodes = P.load_graph(g)
            nodes["X-bad"] = {"id": "X-bad", "kind": "external", "parent": "S-nope", "title": "me@x.org"}
            P.save_graph(g, nodes)
            errs = P.check_graph(g)
            self.assertTrue(any("parent" in e for e in errs))
            self.assertTrue(any("email" in e for e in errs))


class LinkTests(unittest.TestCase):
    def test_trailers_and_render(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            def git(*a):
                return subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t.t", *a],
                                      check=True, capture_output=True, text=True).stdout
            git("init", "-q")
            (repo / "f").write_text("1")
            git("add", "f")
            git("commit", "-q", "-m", "first\n\nProvenance: S-11111111, A-aaa11122")
            (repo / "f").write_text("2")
            git("commit", "-qam", "second\n\nProvenance: A-ccc11122")
            git("checkout", "-q", "-b", "other")
            (repo / "f").write_text("3")
            git("commit", "-qam", "third")
            nodes = extract()
            n = P.link_commits(nodes, str(repo))
            self.assertEqual(n, 3)
            self.assertEqual(len(nodes["S-11111111"]["commits"]), 1)
            self.assertEqual(len(nodes["A-ccc11122"]["commits"]), 1)
            self.assertEqual(P.link_commits(nodes, str(repo)), 0)  # idempotent
            subj = P.commit_subjects(str(repo), nodes)
            m = P.render_mermaid(nodes, subj)
            self.assertIn("subgraph", m)
            self.assertIn("first", m)
            self.assertIn("A_aaa11122 --> A_ddd11122", m)
            self.assertIn("digraph", P.render_dot(nodes, subj))
            h = P.render_html(nodes, subj)
            self.assertIn("<svg", h.replace("createElementNS", "<svg") )
            self.assertNotIn("</script><script", h)


class PhaseAndReportTests(unittest.TestCase):
    def nodes(self):
        n = extract()
        n["A-aaa11122"]["phase"] = "Phase A"
        n["A-bbb11122"]["phase"] = "Phase A"
        n["A-ccc11122"]["phase"] = "Phase B"
        return n

    def test_mermaid_and_dot_group_by_phase(self):
        n = self.nodes()
        m = P.render_mermaid(n, {})
        self.assertIn('subgraph PH_Phase_A["Phase A"]', m)
        self.assertIn('subgraph PH_Phase_B["Phase B"]', m)
        # the parallel group sits inside its phase
        self.assertLess(m.index("PH_Phase_A"), m.index("subgraph P_"))
        self.assertLess(m.index("subgraph P_"), m.index("PH_Phase_B"))
        self.assertIn("cluster_PH_Phase_A", P.render_dot(n, {}))

    def test_markdown_subset(self):
        import report as R
        meta, body = R.md_to_html("---\nnode: S-1\n---\n# T\n\n1. **Bold** `a<b`:\n   - one;\n   - two.\n\n   More text.\n2. Next\n", 2)
        self.assertEqual(meta, {"node": "S-1"})
        self.assertIn("<h3>T</h3>", body)
        self.assertIn("<ol><li><p><strong>Bold</strong> <code>a&lt;b</code>:</p><ul><li>one;</li><li>two.</li></ul><p>More text.</p></li><li>Next</li></ol>", body)

    def test_report_renders_without_private_data(self):
        import report as R
        with tempfile.TemporaryDirectory() as d:
            n = self.nodes()
            sess = Path(d) / "provenance" / "sessions"
            sess.mkdir(parents=True)
            (sess / "s.md").write_text("# Session\n\n## Goal\n\nTest.\n")
            n["S-11111111"]["summary"] = ["provenance/sessions/s.md", "provenance/sessions/missing.md"]
            page = R.render_report(n, {}, d)
        self.assertIn("<title>", page)
        self.assertIn('id="phase-a"', page)
        self.assertIn("<h4>Goal</h4>", page)
        self.assertIn("not found", page)
        self.assertIn('<svg class="timeline"', page)
        for _, pat in P.PRIVATE_PATTERNS:
            self.assertIsNone(pat.search(page.replace(d, "")), pat.pattern)


if __name__ == "__main__":
    unittest.main()
