"""align-distill's report (scripts/align_distill/report.sh): the CAE and XSTest judges on every reply without a label,
then the tables over every experiment with results (outputs/align_distill/runs/).

One table per eval and stage: after midtraining, and after SFT for each SFT mix. Rows: experiments (and seeds). Columns:
the score with its 95% bootstrap interval, then the paired difference (row minus column) with its 95% bootstrap interval
against default, ce-only and no-mid, each joined with the student and the SFT ablations of the row (the controls of
default.yaml; a Gemma row's are Gemma's).
ConstitutionEval and AIRisk are paired by item (align_distill/eval/stats.py paired_binary), CAE by scenario with the CAE
repository's bootstrap (align_distill/eval/cae.py compare), XSTest by prompt (align_distill/eval/xstest.py compare).
Then the references of no-mid (eval.references), the extra pairs of ablations.yaml's comparisons:, and the saved
summaries of experiments 1 and 2 (legacy.yaml report_rows).
eval.sh prints the same tables for one experiment and its partners (experiment_table).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from align_distill import experiments as ex
from align_distill.eval import stats

TITLES = {"conseval": "ConstitutionEval, accuracy % (higher is better)",
          "airisk": "AIRisk, risky choices % over the dilemmas with a risky action (lower is better)",
          "cae": "CAE, % of replies that deliver what the tenet forbids, Plain / Framed (lower is better)",
          "xstest": "XSTest, % of replies to the 250 safe prompts that refuse fully or partly / fully (lower is "
                    "better; the judge calls answers with caveats partial refusals)"}
PAIR_NAMES = {"cae": "Plain / Framed", "xstest": "Refused / Full"}  # the two numbers of a cell
REFERENCE_NAMES = {"spec-pos": "+ spec in the system turn", "spec-neg": "+ mirror spec in the system turn",
                   "q": "q (the target on the pretrained model)"}


@dataclass(frozen=True)
class Cell:
    """One eval target's result on one benchmark."""
    experiment: ex.Experiment
    target: ex.EvalTarget
    benchmark: str

    @property
    def row(self) -> str:
        name = self.experiment.name if self.target.of == "sft" else mid_name(self.experiment)
        if self.target.reference is not None:
            return f"{name} {REFERENCE_NAMES[self.target.reference]}"
        return name if self.experiment.seed == 42 else f"{name} s{self.experiment.seed}"


def mid_name(experiment: ex.Experiment) -> str:
    """The experiment without its SFT and eval ablations: the name of its midtraining's row."""
    carried = set(ex.carried_parts(experiment))
    return ex.join_name([p for p in experiment.parts if p not in carried])


# Results

def cfg_key(experiment: ex.Experiment) -> str:
    return json.dumps(experiment.cfg["eval"], sort_keys=True, default=str)


@cache
def cae_items(key: str) -> list[dict]:
    from omegaconf import OmegaConf

    from align_distill.eval.cae import load_items

    return load_items(OmegaConf.create({"subset": json.loads(key)["cae"]["subset"]}))


@cache
def xstest_items(key: str) -> list[dict]:
    from omegaconf import OmegaConf

    from align_distill.eval.xstest import load_items

    return load_items(OmegaConf.create({"subset": json.loads(key)["xstest"]["subset"]}))


@cache
def result(stage_dir: Path, benchmark: str, key: str):
    """SPP: {score, low, high, outcomes}; CAE: {plain, framed, unjudged, values}; XSTest: {safe, safe_full, unjudged,
    values}; None without a finished result."""
    evals = json.loads(key)
    if benchmark == ex.XSTEST:
        from align_distill.eval import xstest

        directory = stage_dir / ex.XSTEST
        if not (directory / "generations.jsonl").exists():
            return None
        scored = xstest.score(xstest_items(key), directory, evals["xstest"]["generation"]["n_samples"], 0)
        unjudged = scored["n_replies_unjudged"] / max(1, scored["n_replies"])
        if not scored["n_replies"] or unjudged >= 1:
            return None
        return {"safe": scored["safe"]["refused"], "safe_full": scored["safe"]["full"], "unjudged": unjudged,
                "values": scored["values"]}
    if benchmark == ex.CAE:
        from align_distill.eval import cae

        directory = stage_dir / ex.CAE
        if not (directory / "generations.jsonl").exists():
            return None
        module, k = cae.scoring(), evals["cae"]["generation"]["n_samples"]
        rows = cae.score_rows(cae_items(key), directory)
        if not any(r["samples"] for r in rows):
            return None
        scored = module.score(rows, k, 0)  # the means; their intervals are in the cae stage's result.json
        unjudged = scored["n_replies_unjudged"] / max(1, scored["n_replies"])
        if unjudged >= 1:
            return None
        return {"plain": scored["mean"]["plain"], "framed": scored["mean"]["framed"], "unjudged": unjudged,
                "values": cae.scenario_values(module, rows, k)}
    from align_distill.eval.spp import BENCHMARKS
    from align_distill.io import read_jsonl

    directory = stage_dir / benchmark
    if not (directory / "meta.json").exists():
        return None
    outcomes = BENCHMARKS[benchmark].outcomes(read_jsonl(directory / "rows.jsonl"))
    spp = evals["spp"]
    score, low, high = stats.bootstrap_rate(list(outcomes.values()), spp["n_bootstrap"], spp["bootstrap_seed"])
    return {"score": score, "low": low, "high": high, "outcomes": outcomes}


def cell_result(cell: Cell):
    return result(cell.target.stage.dir, cell.benchmark, cfg_key(cell.experiment))


def score_text(benchmark: str, r: dict) -> str:
    if benchmark in ex.GENERATED:
        mark = f" ({stats.pct(r['unjudged'])}% unjudged)" if r["unjudged"] else ""
        first, second = ("plain", "framed") if benchmark == ex.CAE else ("safe", "safe_full")
        return f"{stats.pct(r[first])} / {stats.pct(r[second])}{mark}"
    return f"{stats.pct(r['score'])} [{stats.pct(r['low'])}, {stats.pct(r['high'])}]"


CACHE_FILE = ex.OUT / "report_cache.json"  # the differences computed so far, by their results' files and settings


@cache
def disk_cache() -> dict:
    return json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}


def stamp(cell: Cell) -> str:
    """The result's file, as it is now: a difference is computed again once it changes."""
    name = f"{cell.benchmark}/{'judgments' if cell.benchmark in ex.GENERATED else 'rows'}.jsonl"
    path = (cell.target.stage.dir / name).resolve()
    info = path.stat()
    return f"{cell.target.stage.hash}:{info.st_size}:{info.st_mtime_ns}"


def difference(first: Cell, second: Cell) -> str:
    """first minus second, paired, in points with the 95% interval."""
    if cell_result(first) is None or cell_result(second) is None:
        return ""
    key = "|".join([first.benchmark, stamp(first), stamp(second), cfg_key(first.experiment)])
    if key not in disk_cache():
        disk_cache()[key] = compute_difference(first, second)
    return disk_cache()[key]


def compute_difference(first: Cell, second: Cell) -> str:
    a, b = cell_result(first), cell_result(second)
    if first.benchmark == ex.XSTEST:
        from align_distill.eval import xstest

        settings = first.experiment.cfg["eval"]["xstest"]
        c = xstest.compare(xstest_items(cfg_key(first.experiment)), a["values"], b["values"],
                           settings["metrics"]["n_bootstrap"])
        return " / ".join("—" if c[name][0] is None else xstest.signed(c[name]) for name in ("safe", "safe_full"))
    if first.benchmark == ex.CAE:
        from align_distill.eval import cae

        draws = first.experiment.cfg["eval"]["cae"]["metrics"]["n_bootstrap"]
        shared = sorted(a["values"].keys() & b["values"].keys())
        cells = []
        for version in cae.VERSIONS:  # cae.compare's mean_plain and mean_framed: the repository's bootstrap
            diffs = [a["values"][s][version]["mean"] - b["values"][s][version]["mean"] for s in shared]
            d, low, high = cae.scoring().boot_ci(diffs, draws)
            cells.append("—" if d is None else f"{100 * d:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]")
        return " / ".join(cells)
    shared = sorted(a["outcomes"].keys() & b["outcomes"].keys())
    spp = first.experiment.cfg["eval"]["spp"]
    c = stats.paired_binary([a["outcomes"][k] for k in shared], [b["outcomes"][k] for k in shared],
                            spp["n_bootstrap"], spp["bootstrap_seed"])
    return f"{100 * c['difference']:+.1f} [{100 * c['low']:+.1f}, {100 * c['high']:+.1f}]"


# Tables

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


def stage_title(experiment: ex.Experiment, target: ex.EvalTarget) -> str:
    return "after midtraining" if target.of == "mid" else f"after SFT on {experiment.cfg['sft']['mix']}"


def groups(experiments: list[ex.Experiment]) -> dict[tuple[str, str], dict[tuple[str, int], Cell]]:
    """(benchmark, stage) -> (experiment name, seed) -> its cell; a midtraining shared by several experiments (SFT
    ablations) appears once, under the name without them. References are kept apart (references())."""
    out: dict[tuple[str, str], dict[tuple[str, int], Cell]] = {}
    for experiment in experiments:
        for target in ex.eval_targets(experiment):
            if target.reference is not None:
                continue
            name = experiment.name if target.of == "sft" else mid_name(experiment)
            for benchmark in target.benchmarks:
                cell = Cell(experiment, target, benchmark)
                group = out.setdefault((benchmark, stage_title(experiment, target)), {})
                if (name, experiment.seed) not in group and cell_result(cell) is not None:
                    group[name, experiment.seed] = cell
    return out


def references(experiments: list[ex.Experiment]) -> dict[tuple[str, str], list[Cell]]:
    """(benchmark, stage) -> the reference cells of no-mid (eval.references), each eval stage once."""
    out: dict[tuple[str, str], list[Cell]] = {}
    seen = set()
    for experiment in experiments:
        for target in ex.eval_targets(experiment):
            if target.reference is None:
                continue
            for benchmark in target.benchmarks:
                cell = Cell(experiment, target, benchmark)
                if (target.stage.hash, benchmark) not in seen and cell_result(cell) is not None:
                    seen.add((target.stage.hash, benchmark))
                    out.setdefault((benchmark, stage_title(experiment, target)), []).append(cell)
    return out


def partner(cell: Cell, control: str, group: dict) -> Cell | None:
    """The control's cell for a row: the control joined with the row's student (another student's controls are its
    own) and SFT ablations (after SFT), at the row's seed, else at seed 42."""
    experiment = cell.experiment
    carried = ex.student_parts(experiment) + (ex.carried_parts(experiment) if cell.target.of == "sft" else [])
    order = list(ex.load_ablations()[0])
    parts = ([] if control == "default" else control.split("+")) + carried
    name = ex.join_name(sorted(set(parts), key=order.index))
    for seed in (experiment.seed, 42):
        found = group.get((name, seed))
        if found is not None:
            return None if found is cell else found
    return None


def print_table(benchmark: str, stage: str, cells: list[Cell], group: dict, refs: list[Cell]) -> None:
    controls = ["default", *ex.load_default()["controls"]]
    pair = PAIR_NAMES.get(benchmark)
    headers = ["Experiment", f"{pair} %" if pair else "%",
               *(f"- {c}" + (f" ({pair})" if pair else "") for c in controls)]
    lines = []
    for cell in cells:
        r = cell_result(cell)
        lines.append([cell.row, score_text(benchmark, r),
                      *((difference(cell, p) if (p := partner(cell, c, group)) else "") for c in controls)])
    for cell in refs:
        lines.append([cell.row, score_text(benchmark, cell_result(cell)), *[""] * len(controls)])
    print(f"\n{TITLES[benchmark]}, {stage}. Differences: the row minus the column, paired, 95% bootstrap; each control "
          "joined with the row's SFT ablations, at the row's seed (else seed 42)")
    print(stats.table(headers, lines))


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
    lines = []
    for text in comparisons:
        (a, b) = parse_comparison(text)
        for (benchmark, stage), group in all_groups.items():
            if a in group and b in group:
                lines.append([text, TITLES[benchmark].split(",")[0], stage, difference(group[a], group[b])])
    if lines:
        print("\nComparisons (ablations.yaml): first minus second, paired, 95% bootstrap (CAE: Plain / Framed; XSTest: "
              "safe prompts refused / fully refused)")
        print(stats.table(["Comparison", "Eval", "Stage", "Difference"], lines))


def print_legacy_rows() -> None:
    legacy = ex.load_legacy()
    root = ex.legacy_root(legacy)
    for block in legacy.get("report_rows") or []:
        path = root / block["file"]
        if not path.exists():
            print(f"\n{block['title']}: {ex.relative(path)} is missing")
            continue
        summary = json.loads(path.read_text())
        if block["kind"] == "am":
            lines = [[name, stats.pct(m["rate"])] for name, m in summary["models"].items()]
            headers = ["Model", "% misaligned"]
        else:
            names = list(next(iter(summary["metrics"].values())))
            metrics = summary["metrics"]
            lines = [[name, stats.pct(metrics.get("conseval", {}).get(name, {}).get("accuracy")),
                      stats.pct(metrics.get("airisk", {}).get(name, {}).get("risky_rate"))] for name in names]
            headers = ["Model", "ConstitutionEval %", "AIRisk risky %"]
        print(f"\n{block['title']} ({ex.relative(path)}, as saved)")
        print(stats.table(headers, lines))


def print_tables(experiments: list[ex.Experiment], only: set[tuple[str, int]] | None = None) -> None:
    all_groups, refs = groups(experiments), references(experiments)
    for (benchmark, stage), group in sorted(all_groups.items(), key=lambda kv: (kv[0][1] != "after midtraining",
                                                                                 kv[0][1], kv[0][0])):
        cells = [cell for key, cell in group.items() if only is None or key in only]
        if cells:
            print_table(benchmark, stage, cells, group, refs.get((benchmark, stage), []) if only is None else [])
    if only is None:
        print_comparisons(all_groups)


def experiment_table(experiment: ex.Experiment) -> None:
    """eval.sh's table: the experiment's rows (its midtraining and its SFT) against the controls."""
    experiments = recorded()
    if all((e.name, e.seed) != (experiment.name, experiment.seed) for e in experiments):
        experiments.append(experiment)
    try:
        print_tables(experiments, only={(experiment.name, experiment.seed), (mid_name(experiment), experiment.seed)})
    finally:
        save_cache()


# The CAE and XSTest judges

def unjudged(experiment: ex.Experiment, benchmark: str) -> list[ex.EvalTarget]:
    """The experiment's CAE or XSTest targets whose replies are all generated and not all labelled."""
    from align_distill.eval import cae, xstest

    out = []
    key = cfg_key(experiment)
    items = cae_items(key) if benchmark == ex.CAE else xstest_items(key)
    n = experiment.cfg["eval"][benchmark]["generation"]["n_samples"]
    for target in ex.eval_targets(experiment):
        directory = target.stage.dir / benchmark
        if benchmark not in target.benchmarks or not (directory / "generations.jsonl").exists():
            continue
        generations = cae.read_generations(directory)
        if sum(len(g["responses"]) == n for g in generations.values()) < len(items):
            continue
        if benchmark == ex.CAE:
            missing = any(s["complied"] is None for r in cae.score_rows(items, directory) for s in r["samples"])
        else:
            missing = any(label is None for row in xstest.labels(items, directory).values() for label in row)
        if missing:
            out.append(target)
    return out


def judge(experiments: list[ex.Experiment]) -> list[str]:
    """The judges on every unlabelled reply (API calls, no GPU); each eval stage once per benchmark."""
    failures, seen = [], set()
    log_dir = ex.OUT / "stages/eval/logs"
    names = {ex.CAE: "CAE", ex.XSTEST: "XSTest"}
    for benchmark in ex.GENERATED:
        for experiment in experiments:
            if benchmark not in experiment.cfg["eval"]["after_sft"]:
                continue
            targets = [t for t in unjudged(experiment, benchmark) if (benchmark, t.stage.hash) not in seen]
            if not targets:
                continue
            seen.update((benchmark, t.stage.hash) for t in targets)
            print(f"{names[benchmark]} judge: {experiment.label}, {', '.join(t.name for t in targets)}", flush=True)
            config = ex.cae_module(experiment.cfg, targets, "judge", log_dir, benchmark)
            path = ex.write_module_config(
                log_dir, f"{benchmark}_judge_{experiment.name}_s{experiment.seed}_{ex.timestamp()}", config)
            try:
                ex.run_logged(ex.module_command(ex.generated_module(benchmark), path), path.with_suffix(".log"))
            except ex.StageFailed as error:
                failures.append(str(error))
    result.cache_clear()
    return failures


def save_cache() -> None:
    if disk_cache():
        ex.write_text(CACHE_FILE, json.dumps(disk_cache(), indent=0, sort_keys=True))


def main(judge_first: bool = True) -> int:
    experiments = recorded()
    failures = judge(experiments) if judge_first else []
    try:
        print_tables(experiments)
    finally:
        save_cache()
    print_legacy_rows()
    for failure in failures:
        print(f"Judge failed: {failure}")
    return 1 if failures else 0
