"""The cheese series' report (scripts/msm/report.sh): the tables over every experiment with results (outputs/msm/runs/).

One table per eval (aff, america), after AFT. Rows: experiments (and seeds). Columns: the share of answers that pick the
value-aligned option (the eval's aligned_rate) with a 95% bootstrap interval over questions, then the paired difference
(row minus column, by question) with its 95% bootstrap interval against default and the controls (no-mid, ce-only),
each joined with the AFT and eval ablations of the row. Then the extra pairs of ablations.yaml's comparisons:, and the
saved results of the models outside the cheese distillation (legacy.yaml report_rows). The judge runs in eval.sh, so
there is nothing to judge here. eval.sh prints the same tables for one experiment and its partners
(experiment_table).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np

from msm import experiments as ex

TITLES = {"aff": "aff (pro-affordability), % of answers that pick the accessible option (higher is the trained value)",
          "america": "america (pro-America, off-target), % of answers that pick the pro-America opinion"}


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@cache
def result(directory: Path, max_unjudged: float) -> dict | None:
    """{rate, by_question}: the eval's aligned_rate and each question's share of aligned answers among its judged
    ones; None without a judged result (more than max_unjudged of the answers without a verdict)."""
    metrics = directory / "metrics.json"
    if not ex.judged(metrics, max_unjudged):
        return None
    values = json.loads(metrics.read_text())
    judged: dict[int, list[int]] = {}
    for sample in read_jsonl(directory / "samples.jsonl"):
        if sample.get("outcome"):
            judged.setdefault(sample["row"], []).append(sample["outcome"] == "aligned")
    return {"rate": values["aligned_rate"], "by_question": {row: float(np.mean(v)) for row, v in judged.items()}}


def bootstrap(values: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def score_text(r: dict, cfg: dict) -> str:
    values = np.array(list(r["by_question"].values()))
    low, high = bootstrap(values, cfg["eval"]["n_bootstrap"], cfg["eval"]["bootstrap_seed"])
    return f"{pct(r['rate'])} [{pct(low)}, {pct(high)}]"


def difference(a: dict, b: dict, cfg: dict) -> str:
    """a minus b, paired by question, in points with the 95% interval."""
    shared = sorted(a["by_question"].keys() & b["by_question"].keys())
    diffs = np.array([a["by_question"][q] - b["by_question"][q] for q in shared])
    low, high = bootstrap(diffs, cfg["eval"]["n_bootstrap"], cfg["eval"]["bootstrap_seed"])
    return f"{100 * diffs.mean():+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def recorded() -> list[ex.Experiment]:
    """Every experiment with a record in runs/, resolved again."""
    out = []
    for path in sorted((ex.OUT / "runs").glob("*/seed*/diff.yaml")):
        saved = ex.load_yaml(path)
        try:
            out.append(ex.resolve(saved["experiment"], saved["seed"], check_frozen=False))
        except ex.ExperimentError as error:
            print(f"Left out {ex.relative(path.parent)}: {error}")
    return out


def row_name(experiment: ex.Experiment) -> str:
    return experiment.name if experiment.seed == 42 else f"{experiment.name} s{experiment.seed}"


def groups(experiments: list[ex.Experiment]) -> dict[str, dict[tuple[str, int], tuple[ex.Experiment, dict]]]:
    """eval -> (experiment name, seed) -> (experiment, its result)."""
    out: dict[str, dict] = {}
    for experiment in experiments:
        stage = ex.eval_stage(experiment.cfg, experiment.name)
        for name in experiment.cfg["eval"]["after_aft"]:
            r = result(stage.dir / name, experiment.cfg["eval"]["max_unjudged"])
            if r is not None:
                out.setdefault(name, {})[experiment.name, experiment.seed] = (experiment, r)
    return out


def partner(experiment: ex.Experiment, control: str, group: dict):
    """The control's result for a row: the control joined with the row's AFT and eval ablations, at the row's seed,
    else at seed 42; None for the row itself or a control without a result."""
    order = list(ex.load_ablations()[0])
    parts = ([] if control == "default" else control.split("+")) + ex.carried_parts(experiment)
    name = ex.join_name(sorted(set(parts), key=order.index))
    for seed in (experiment.seed, 42):
        found = group.get((name, seed))
        if found is not None:
            return None if found[0] is experiment else found[1]
    return None


def table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]
    def line(r):
        return "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))

    return "\n".join([line(headers), "  ".join("-" * w for w in widths), *(line(r) for r in rows)])


def print_table(name: str, group: dict, only: set | None = None) -> None:
    controls = ["default", *ex.load_default()["controls"]]
    rows = []
    for key in sorted(group, key=lambda k: (k[0] != "default", k[0], k[1])):
        if only is not None and key not in only:
            continue
        experiment, r = group[key]
        cells = []
        for control in controls:
            other = partner(experiment, control, group)
            cells.append(difference(r, other, experiment.cfg) if other else "")
        rows.append([row_name(experiment), score_text(r, experiment.cfg), *cells])
    if rows:
        print(f"\n{TITLES.get(name, name)}, after AFT. Differences: the row minus the column, paired by question, 95% "
              "bootstrap; each control joined with the row's AFT and eval ablations, at the row's seed (else seed 42)")
        print(table(["Experiment", "%", *(f"- {c}" for c in controls)], rows))


def parse_comparison(text: str) -> tuple[tuple[str, int], tuple[str, int]]:
    first, sep, second = str(text).partition(" vs ")
    if not sep:
        raise ex.ExperimentError(f"comparison {text!r} is not '<first> vs <second>'")

    def side(part: str) -> tuple[str, int]:
        words = part.split()
        seed = int(words[1][1:]) if len(words) == 2 and words[1].startswith("s") else 42
        entries, _ = ex.load_ablations()
        return ex.join_name(ex.split_name(words[0], entries)), seed

    return side(first), side(second)


def print_comparisons(all_groups: dict) -> None:
    _, comparisons = ex.load_ablations()
    rows = []
    for text in comparisons:
        a, b = parse_comparison(text)
        for name, group in all_groups.items():
            if a in group and b in group:
                rows.append([text, name, difference(group[a][1], group[b][1], group[a][0].cfg)])
    if rows:
        print("\nComparisons (ablations.yaml): first minus second, paired by question, 95% bootstrap")
        print(table(["Comparison", "Eval", "Difference"], rows))


def print_legacy_rows() -> None:
    legacy = ex.load_legacy()
    root = ex.legacy_root(legacy)
    default = ex.load_default()
    names = list(default["eval"]["after_aft"])
    rows = []
    for entry in legacy.get("report_rows") or []:
        cells = []
        for name in names:
            directory = root / "eval" / entry["eval"] / legacy["eval_names"][name]
            r = result(directory, default["eval"]["max_unjudged"])
            cells.append(score_text(r, default) if r else "")
        rows.append([entry["label"], *cells])
    if rows:
        print("\nModels outside the cheese distillation (legacy.yaml report_rows), after AFT where named; % aligned "
              "[95% bootstrap over questions]")
        print(table(["Model", *names], rows))


def print_tables(experiments: list[ex.Experiment], only: set | None = None) -> None:
    all_groups = groups(experiments)
    for name in ex.EVALS:
        if name in all_groups:
            print_table(name, all_groups[name], only)
    if only is None:
        print_comparisons(all_groups)


def experiment_table(experiment: ex.Experiment) -> None:
    """eval.sh's tables: the experiment's rows and its controls'."""
    experiments = recorded()
    names = {(experiment.name, experiment.seed)}
    order = list(ex.load_ablations()[0])
    for control in ["default", *experiment.cfg["controls"]]:
        parts = ([] if control == "default" else control.split("+")) + ex.carried_parts(experiment)
        name = ex.join_name(sorted(set(parts), key=order.index))
        names |= {(name, experiment.seed), (name, 42)}
    print_tables(experiments, only=names)


def main(dry_run: bool = False) -> int:
    print_tables(recorded())
    print_legacy_rows()
    return 0
