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


if __name__ == "__main__":
    unittest.main()
