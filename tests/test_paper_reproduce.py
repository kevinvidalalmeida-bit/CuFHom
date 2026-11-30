"""The one-command campaign driver builds its task list without a GPU."""

from pathlib import Path

from benchmarks.paper import reproduce


def test_task_inventory_and_selection(tmp_path):
    tasks = reproduce.build_tasks(tmp_path)
    counts = {
        stage: sum(t["stage"] == stage for t in tasks) for stage in reproduce.STAGES
    }
    assert counts["six_native"] == counts["six_cold"] == 324
    assert counts["six_ext"] == 162
    assert counts["ablations"] == 30
    assert all(counts[stage] >= 1 for stage in reproduce.STAGES)
    assert len({t["id"] for t in tasks}) == len(tasks)
    default = reproduce.selected(tasks, None, False)
    assert not any(t["stage"] == "counters" for t in default)
    native_only = reproduce.selected(tasks, None, True)
    assert not any(t["stage"] in reproduce.EXTERNAL for t in native_only)
    assert {t["stage"] for t in reproduce.selected(tasks, ["verification"], False)} == {
        "verification"
    }


def test_tasks_write_only_beneath_the_output(tmp_path):
    root = Path(reproduce.ROOT)
    for task in reproduce.build_tasks(tmp_path):
        assert Path(task["out"]).is_relative_to(tmp_path)
        # The interpreter, the checkout and the output may live anywhere
        # (for example beneath the home directory on CI runners).
        text = " ".join(map(str, task["cmd"]))
        for allowed in (reproduce.PY, str(tmp_path), str(root)):
            text = text.replace(allowed, "")
        assert "/paper/" not in text.replace("/benchmarks/paper/", "/")
        assert str(Path.home()) not in text


def test_dry_run_reports_every_stage(tmp_path, capsys):
    assert reproduce.main(["--dry-run", "--output", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    for stage in reproduce.STAGES:
        assert f'"{stage}"' in output
