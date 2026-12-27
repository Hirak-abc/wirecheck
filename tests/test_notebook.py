"""Jupyter notebooks: reading the cells, and WC101 with cell and line."""

import json
import sys

import pytest

from helpers_repo import Repo, findings_for
from wirecheck import cli, hooks, notebook, report

BASE = {
    "pyproject.toml": '[project]\nname = "app"\n',
    "app/__init__.py": "",
    "app/store.py": "def save(x):\n    return x\n",
}
BAD = "from app.store import svae"
GOOD = "from app.store import save"


def code(source, **extra):
    if isinstance(source, str):
        source = source.splitlines(keepends=True)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source, **extra}


def text(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def nb(*cells, language="python", indent=1):
    meta = {"language_info": {"name": language}} if language else {}
    return json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, indent=indent) + "\n"


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path).write(BASE).commit()


def wc101(repo, **kwargs):
    return findings_for(repo.check(**kwargs), "WC101")


def test_wc101_names_the_cell_and_the_line(repo):
    source = nb(text("# Title"), code("x = 1\n"), code(f"import app\n{BAD}\nsvae(1)\n"))
    repo.write({"demo.ipynb": source})
    result = repo.check()
    (f,) = result.findings  # and no other rule reads the notebook
    assert (f.rule, f.path, f.cell, f.cell_line) == ("WC101", "demo.ipynb", 3, 2)
    assert BAD in source.splitlines()[f.line - 1]
    assert "`save`" in f.hint
    assert result.files_checked == ["demo.ipynb"]


@pytest.mark.parametrize(
    "cell",
    [
        GOOD,
        f"try:\n    {BAD}\nexcept ImportError:\n    pass",
        f"{BAD}  # wirecheck: ignore[WC101]",
        f"# wirecheck: ignore-file[WC101]\n{BAD}",
        f"%matplotlib inline\n# wirecheck: ignore-file\n{BAD}",
        "from .store import svae",
        "import numpy as np",
        f"%%bash\n{BAD}",
        f"\n%%script python\n{BAD}",
        f"%%capture\n%%bash\n{BAD}",
        f"%%writefile app/new.py\nx = 1\n{BAD}",
        f"!git clone https://example.invalid/app.git\n{BAD}",
        f"%%bash\ncd /tmp && git clone https://example.invalid/app.git\n{BAD}",
        f"print 'Python 2'\n{BAD}",
        f"text = '''\n{BAD}\n'''",
    ],
)
def test_wc101_near_misses_stay_silent(repo, cell):
    repo.write({"demo.ipynb": nb(code(cell))})
    assert repo.rules() == []


def test_a_module_the_notebook_writes_or_clones_may_be_imported_in_another_cell(repo):
    repo.write(
        {
            "a.ipynb": nb(code("%%writefile app/new.py\nx = 1"), code("from app.new import x")),
            "b.ipynb": nb(code("!git clone https://example.invalid/x"), code("from app.new import x")),
            "c.ipynb": nb(code("# git clone https://example.invalid/x"), code("from app.new import x")),
        }
    )
    assert [f.path for f in wc101(repo)] == ["c.ipynb"]


@pytest.mark.parametrize(
    "before",
    [
        "%matplotlib inline",
        "%%time",
        "\n%%capture out",
        "!pip install 'x",
        "!echo it's $(ls",
        "!pip install a \\\n  b \\\n  c",
        "files = !ls -la",
        "here = %pwd",
        "save?",
        "?save",
        "if True:\n    !ls\n    %cd ..",
        "x = (7\n  % 3)\n%time x",
        'x = """\n%d\n!ls\n""" % 3\n!ls',
        "await save(1)",
        "%load_ext a\n%load_ext b\n!c\n!d",
        "x = '\\d'",
        "x = 'a\x0cb\u2028c'",
    ],
)
def test_wc101_after_ipython_syntax(repo, before):
    repo.write({"demo.ipynb": nb(code(f"{before}\n{BAD}"))})
    (f,) = wc101(repo)
    assert (f.cell, f.cell_line) == (1, before.count("\n") + 2)


def test_a_cell_that_does_not_parse_is_skipped_alone(repo):
    cells = [code("x = 1 \\"), code("def f(:"), code("x = (1"), code("'''"), code([]), code(BAD)]
    repo.write({"demo.ipynb": nb(*cells)})
    (f,) = repo.check().findings
    assert (f.cell, f.cell_line) == (6, 1)


# Only what the change added ----------------------------------------------------------
def test_only_added_lines_are_reported(repo):
    repo.write({"demo.ipynb": nb(code(BAD))}).commit()
    # The old last line gets "\n" and a comma, and the outputs change: for git its JSON line is new.
    repo.write({"demo.ipynb": nb(text("new"), code(f"{BAD}\nx = 1", execution_count=3))})
    assert repo.rules() == []
    repo.write({"demo.ipynb": nb(code(BAD), code("from app.store import laod"))})
    (f,) = wc101(repo)
    assert (f.cell, f.cell_line) == (2, 1) and "`laod`" in f.message


@pytest.mark.parametrize("indent", [1, None])
def test_source_as_one_string(repo, indent):
    repo.write({"demo.ipynb": nb(code([]) | {"source": f"{BAD}\n"}, indent=indent)}).commit()
    source = nb(code([]) | {"source": f"{BAD}\nx = 1\n\nfrom app.store import laod\n"}, indent=indent)
    repo.write({"demo.ipynb": source})
    (f,) = wc101(repo)
    assert (f.cell, f.cell_line) == (1, 4) and "`laod`" in f.message
    assert "laod" in source.splitlines()[f.line - 1]


def test_two_findings_on_one_json_line(repo):
    ignored = "import app.nope  # wirecheck: ignore"
    repo.write({"demo.ipynb": nb(code([]) | {"source": f"{BAD}\n{ignored}\n{BAD}"})})
    found = wc101(repo)
    assert [f.cell_line for f in found] == [1, 3] and len({f.line for f in found}) == 1


def test_filter_that_strips_outputs(repo):
    """With nbstripout, git counts the lines of the stripped file, not of the one on disk."""
    strip = repo.root / ".git" / "strip.py"
    strip.write_text(
        "import json, sys\n"
        "d = json.load(sys.stdin)\n"
        "for c in d['cells']: c['outputs'] = []\n"
        "print(json.dumps(d, indent=1))\n"
    )
    repo.git("config", "filter.strip.clean", f'"{sys.executable}" "{strip.as_posix()}"'.replace("\\", "/"))
    repo.write({".gitattributes": "*.ipynb filter=strip\n", "demo.ipynb": nb(code("x = 1"))}).commit()
    plot = [{"output_type": "stream", "name": "stdout", "text": [f"{i}\n" for i in range(50)]}]
    source = nb(code("x = 1", outputs=plot), code(BAD))
    repo.write({"demo.ipynb": source})
    (f,) = wc101(repo)
    assert f.cell == 2 and BAD in source.splitlines()[f.line - 1]


def test_staged_reads_the_index(repo):
    repo.write({"demo.ipynb": nb(code("x = 1"))}).commit()
    repo.write({"demo.ipynb": nb(code("x = 1"), code(BAD))})
    assert wc101(repo, staged=True) == []
    repo.git("add", "-A")
    repo.write({"demo.ipynb": nb(code("x = 1"))})
    assert [f.cell for f in wc101(repo, staged=True)] == [2]


def test_renamed_and_deleted_notebooks(repo):
    cells = [code(f"x = {i}") for i in range(20)]
    repo.write({"a.ipynb": nb(code(BAD), *cells), "b.ipynb": nb(code(GOOD))}).commit()
    (repo.root / "a.ipynb").rename(repo.root / "c.ipynb")
    repo.delete("b.ipynb")
    repo.git("add", "-A")
    assert repo.rules() == []


def test_module_turned_into_a_notebook_counts_as_deleted(repo):
    body = "".join(f'"line {i}": {i},\n' for i in range(50))
    repo.write({"app/tool.py": f"x = {{\n{body}}}\n", "app/main.py": "import app.tool\n\nprint(app.tool)\n"}).commit()
    (repo.root / "app/tool.py").rename(repo.root / "app/tool.ipynb")
    repo.git("add", "-A")
    assert repo.git("diff", "--cached", "-M", "--name-status").startswith("R")
    assert "WC203" in repo.rules()


def test_files_paths_and_no_git(repo, tmp_path_factory):
    repo.write({"demo.ipynb": nb(code(BAD)), "other.ipynb": nb(code(BAD))})
    assert [f.path for f in wc101(repo, files=["demo.ipynb"])] == ["demo.ipynb"]
    assert [f.path for f in wc101(repo, paths=["demo.ipynb"])] == ["demo.ipynb"]
    plain = Repo(tmp_path_factory.mktemp("plain") / "p").write({**BASE, "demo.ipynb": nb(code(BAD))})
    assert len(wc101(plain)) == 1


def test_checkpoints_and_test_data_are_left_out(repo):
    bad = nb(code(BAD))
    repo.write({".ipynb_checkpoints/demo.ipynb": bad, "n/.ipynb_checkpoints/a.ipynb": bad, "tests/data/a.ipynb": bad})
    assert repo.rules() == []


# Reading the file ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "source",
    [
        "",
        "not json",
        "[]",
        "null",
        "[" * 100_000,
        '{"cells": 3}',
        '{"cells": [1, null, {}, {"cell_type": "code"}, {"cell_type": "code", "source": [1]}]}',
        '{"nbformat": 3, "worksheets": []}',
        nb(code(BAD), language="R"),
        nb(code("x = '\ud800'"), code("\0")),
    ],
)
def test_odd_files_stay_silent(repo, source):
    repo.write({"demo.ipynb": source})
    assert repo.rules() == []


def test_a_notebook_without_a_language_is_python(repo):
    repo.write({"demo.ipynb": nb(code(BAD), language=None)})
    assert len(wc101(repo)) == 1


def test_cells_keep_the_line_of_the_file():
    source = '\n{ "metadata": {}, "cells" : [\n {"source": ["a\\r\\n", "b",\n "c\\n",\n "\\n", "d"], "cell_type": "code"}]\n}'
    ((*rows,),) = notebook.read_cells(source)
    assert [(r.cell, r.line, r.file_line, r.text) for r in rows] == [
        (1, 1, 3, "a"),
        (1, 2, 3, "bc"),
        (1, 3, 5, ""),
        (1, 4, 5, "d"),
    ]


# What people and agents see --------------------------------------------------------------
@pytest.mark.parametrize("fmt", report.FORMATS)
def test_every_format_shows_cell_and_line(repo, fmt):
    repo.write({"demo.ipynb": nb(code("x = 1"), code(BAD))})
    out = report.render(repo.check(), fmt)
    if fmt == "json":
        (found,) = json.loads(out)["findings"]
        assert (found["cell"], found["cell_line"]) == (2, 1)
    else:
        assert "cell 2, line 1: `svae`" in out


def test_json_of_a_python_file_has_no_cell(repo):
    repo.write({"app/api.py": f"{BAD}\n\nsvae(1)\n"})
    (f,) = wc101(repo)
    assert "cell" not in f.to_dict() and f.located_message == f.message


def test_moving_a_cell_keeps_the_gitlab_fingerprint(repo):
    prints = []
    for cells in ([code(BAD)], [text("new"), code(BAD)]):
        repo.write({"demo.ipynb": nb(*cells)})
        prints.append(json.loads(report.render(repo.check(), "gitlab"))[0]["fingerprint"])
    assert prints[0] == prints[1]


def test_claude_hook_after_notebook_edit(repo):
    repo.write({"demo.ipynb": nb(code(BAD))})
    payload = {
        "cwd": str(repo.root),
        "session_id": "s",
        "tool_name": "NotebookEdit",
        "tool_input": {"notebook_path": str(repo.root / "demo.ipynb"), "new_source": BAD},
    }
    out = hooks.claude_post_tool(payload)
    assert out["decision"] == "block" and "cell 1, line 1" in out["reason"]


def test_command_line(repo, monkeypatch, capsys):
    repo.write({"demo.ipynb": nb(code(BAD))})
    monkeypatch.chdir(repo.root)
    assert cli.main(["check"]) == 1
    assert "cell 1, line 1" in capsys.readouterr().out
