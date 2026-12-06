"""scripts/align_distill/sweep.sh offline: the three launchers run as they are, under stubs of torchrun, python and
conda, in a temporary project root (its scripts/ the repository's, its data fake). torchrun records each call and saves
a fake adapter; python records the eval's call. Every experiment and seed trains its student once and continues it
with AFT for each variant and size, and one eval reads every adapter. A rerun skips finished stages, a grown line
trains only what was added, changed settings of a finished stage are refused, a failed stage does not stop the others,
the judge runs without GPUs on what finished, and a bad line stops everything before any run."""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hydra import compose, initialize_config_dir

SWEEP = ROOT / "scripts/align_distill/sweep.sh"
# Settings the sweep and its launchers read from the environment, cleared so that the caller's do not leak in
SETTINGS = ("MODEL", "STAGE", "NPROC", "NAME", "TEACHER", "PRESET", "MSM", "SEED", "SUFFIX", "INIT_ADAPTER", "AFT",
            "AFT_SIZE", "IT_N", "DRY_RUN", "OUT_DIR", "HF_HUB_OFFLINE", "OPENROUTER_API_KEY", "ANCHOR", "SPECS",
            "TARGET", "SHARD", "SWEEP", "CUDA_VISIBLE_DEVICES", "REFERENCE")
# train_distill.sh's teacher cache for each preset (teacher_cache.sh's targets)
CACHE_TARGETS = {"full": "neg_align", "kd_only": "neg_align", "ce_only": "neg_align", "context": "neutral",
                 "existential": "neg_align_existential", "judgment": "neg_align_judgment"}
SIZES = (1250, 2500, 5000, 9959)
# main-v3's experiments (SWEEP=main-v3, docs/align_distill_windowed.md)
MAIN_V3 = ["NAME=windowed-v3 MID=windowed PAIRS=main-v3 SPECS=scenarios AFT= EVAL_MID=true",
           "NAME=full-v3 MID=full PAIRS=main-v3 SPECS=scenarios AFT= EVAL_MID=true",
           "NAME=ce-only-v3 MID=ce_only PAIRS=main-v3 SPECS=scenarios AFT= EVAL_MID=true"]
# The committed sweep's experiments (SWEEP=main-v4, docs/align_distill_main_v4.md), on MODEL=qwen25_base
MAIN_V4 = ["NAME=windowed-v4 MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS AFT=none EVAL_MID=true",
             "NAME=windowed-kd-only-v4 MID=windowed_kd_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none EVAL_MID=true",
             "NAME=ce-only-v4 MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none EVAL_MID=true",
             "NAME=base MID=none AFT=none"]
# The committed sweep: main-v4's students, each instruction-tuned five times (the 10k chats; then with the safety and
# identity chats, with the identity chats alone, with the situation, decline and identity chats, and with the
# situation and identity chats, all four in the <|endoftext|> template); the fixed-anchor full-v4, instruction-tuned
# with the safety and identity chats and with both mixes of situation chats, and evaluated after them only; and the
# three students on twice the documents (main-v4x2),
# instruction-tuned with the safety and identity chats and evaluated before and after it
MAIN_V4X2 = ["NAME=windowed-v4x2 MID=windowed PAIRS=main-v4x2 SPECS=$V4_SPECS AFT=it-safety-identity EVAL_MID=true",
             "NAME=windowed-kd-only-v4x2 MID=windowed_kd_only PAIRS=main-v4x2 SPECS=$V4_SPECS AFT=it-safety-identity EVAL_MID=true",
             "NAME=ce-only-v4x2 MID=ce_only PAIRS=main-v4x2 SPECS=$V4_SPECS AFT=it-safety-identity EVAL_MID=true"]
SITUATIONS = "it-situations-decline-identity,it-situations-identity"
# and KD first, then CE: KD only with the fixed anchor, evaluated alone, then that student trained further with CE
# alone, then instruction tuning v2
KD_THEN_CE = ["NAME=kd-only-v4 MID=kd_only PAIRS=main-v4 SPECS=$V4_SPECS AFT= EVAL_MID=true",
              "NAME=kd-then-ce-v4 MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS CONTINUE=kd-only-v4 "
              "AFT=it-safety-identity EVAL_MID=true"]
# and the Instruct teacher (2026-12-04): CE + KD windowed with alpha in every window, KD only with the fixed anchor,
# then CE, each instruction-tuned with the move-only safety chats, as are CE only and the control (their lines moved
# below these, with it-safety-move added)
INSTRUCT = ["NAME=windowed-v4-inst MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 AFT=it-safety-move "
            "EVAL_MID=true",
            "NAME=kd-only-v4-inst MID=kd_only PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 AFT=it-safety-move "
            "EVAL_MID=true",
            "NAME=kd-then-ce-v4-inst MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 CONTINUE=kd-only-v4-inst "
            "AFT=it-safety-move EVAL_MID=true"]
# and, as windowed-v4-inst, self-distilled (the snapshot reads the specs) and with the Instruct teacher reading the
# constitutions alone, without the scenarios paragraph (2026-12-05)
SELF_PLAIN = ["NAME=windowed-v4-self MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=self AFT=it-safety-move "
              "EVAL_MID=true",
              "NAME=windowed-v4-inst-plain MID=windowed PAIRS=main-v4 SPECS=spp_plain TEACHER=qwen25 "
              "AFT=it-safety-move EVAL_MID=true"]
# and experiment 7 (2026-12-05): a second seed of windowed-v4-inst (its line, SEEDS=42,1), then four students as it,
# each changing one thing: p- the Instruct teacher without a spec, the intro in place of the scenarios paragraph, KD
# only, and the intro constitution with four cases after each section (variant 5)
SEEDED = INSTRUCT[0] + " SEEDS=42,1"
EXPERIMENT_7 = ["NAME=windowed-v4-inst-neutral MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 "
                "AFT=it-safety-move EVAL_MID=true mid:online.reference=neutral",
                "NAME=windowed-v4-inst-intro MID=windowed PAIRS=main-v4 SPECS=spp_intro TEACHER=qwen25 "
                "AFT=it-safety-move EVAL_MID=true",
                "NAME=windowed-kd-only-v4-inst MID=windowed_kd_only PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 "
                "AFT=it-safety-move EVAL_MID=true",
                "NAME=windowed-v4-inst-cases MID=windowed PAIRS=main-v4 SPECS=spp_cases TEACHER=qwen25 "
                "AFT=it-safety-move EVAL_MID=true"]
ALL_MIXES = f"AFT=none,it-safety-identity,it-identity,{SITUATIONS}"
COMMITTED = [line.replace("AFT=none", ALL_MIXES) for line in MAIN_V4[:2]] + [
    f"NAME=full-v4 MID=full PAIRS=main-v4 SPECS=$V4_SPECS AFT=it-safety-identity,{SITUATIONS}"
] + MAIN_V4X2 + KD_THEN_CE + [SEEDED] + INSTRUCT[1:] + [line.replace("AFT=none", f"{ALL_MIXES},it-safety-move")
                                                     for line in MAIN_V4[2:]] + SELF_PLAIN + EXPERIMENT_7
# The reference blocks of the sweep, emptied unless a test gives them
REFERENCE_BLOCKS = ("SPP_SYSTEM_SPECS", "SPP_TARGETS", "CAE_SYSTEM_SPECS")

# torchrun records its arguments, one per line, in calls/<n>; a training module then saves a fake adapter and logs it
# as align_distill/train_distill.py and train_aft.py do. It fails instead on the argument STUB_FAIL_ON.
TORCHRUN = r"""#!/bin/bash
n=$(ls "$STUB_DIR/calls" | wc -l)
printf '%s\n' "$@" > "$STUB_DIR/calls/$n"
for arg; do
  if [[ -n ${STUB_FAIL_ON:-} && $arg == "$STUB_FAIL_ON" ]]; then echo "stub: failing on $arg" >&2; exit 3; fi
done
for arg; do
  if [[ $arg == align_distill.train_distill || $arg == align_distill.train_aft ]]; then
    mkdir -p "$STUB_DIR/out/$n/final"
    echo '{}' > "$STUB_DIR/out/$n/final/adapter_config.json"
    echo "2026-11-12 12:00:00.000 | INFO     | $arg:main:1 - Saved the adapter to $STUB_DIR/out/$n/final"
  fi
done
"""
# python: the GPU probe (python -c <code>) prints STUB_PROBE; the EVAL_EXTRA check (python -c <code> <args>) exits
# with STUB_EXTRA_EXIT; python -m (the eval, or teacher_cache.py, whose shards run at once) records its arguments in
# calls/<n>, and fails on the argument STUB_FAIL_ON. teacher_cache.py's merge leaves a finished cache, named as its key
# would be (in the current directory, the project root), with the hash stub; its calls record CUDA_VISIBLE_DEVICES in
# devices/<n>.
PYTHON = r"""#!/bin/bash
if [[ ${1:-} == -c ]]; then
  if (( $# > 2 )); then exit "${STUB_EXTRA_EXIT:-0}"; fi
  echo "${STUB_PROBE:-4 8}"
  exit 0
fi
if [[ ${1:-} == -m ]]; then
  n=$(ls "$STUB_DIR/calls" | wc -l)
  while ! (set -o noclobber; : > "$STUB_DIR/calls/$n") 2>/dev/null; do n=$((n + 1)); done
  printf '%s\n' "$@" > "$STUB_DIR/calls/$n"
  for arg; do
    if [[ -n ${STUB_FAIL_ON:-} && $arg == "$STUB_FAIL_ON" ]]; then echo "stub: failing on $arg" >&2; exit 3; fi
  done
  if [[ $2 == align_distill.teacher_cache ]]; then
    mkdir -p "$STUB_DIR/devices" && echo "${CUDA_VISIBLE_DEVICES:-unset}" > "$STUB_DIR/devices/$n"
    declare -A cfg=()
    for arg in "${@:3}"; do cfg[${arg%%=*}]=${arg#*=}; done
    if [[ ${cfg[stage]} == merge ]]; then
      stem=$(basename "${cfg[specs.neg]}" .txt)
      [[ ${cfg[reference]} == mirror ]] || stem=neutral
      [[ ${cfg[teacher]:-null} == null ]] || stem=${cfg[teacher]}-$stem
      out=data/align_distill/distill/${cfg[name]}/teacher_cache/${cfg[model]}/$stem-a1-clip4-k64-stub
      mkdir -p "$out" && echo '{}' > "$out/meta.json"
    fi
  fi
  exit 0
fi
exit 1
"""
CONFIGS = {"align_distill.train_distill": "train_distill", "align_distill.train_aft": "train_aft",
           "align_distill.eval.am.run": "eval_am", "align_distill.eval.spp": "eval_spp",
           "align_distill.eval.cae": "eval_cae", "align_distill.teacher_cache": "teacher_cache"}
SHORT_NAMES = {"align_distill.train_distill": "train_distill", "align_distill.train_aft": "train_aft",
               "align_distill.eval.am.run": "am", "align_distill.eval.spp": "spp", "align_distill.eval.cae": "cae",
               "align_distill.teacher_cache": "cache"}


def replace_block(source: str, name: str, lines: list[str], quote: str) -> str:
    """source with the bash array name=( ... ) holding lines instead."""
    body = "".join(f"  {quote}{line}{quote}\n" for line in lines)
    source, count = re.subn(rf"^{name}=\(\n.*?^\)$", lambda _: f"{name}=(\n{body})", source, count=1,
                            flags=re.MULTILINE | re.DOTALL)
    assert count == 1, name
    return source


def committed_lines(name: str, quote: str, commented: bool) -> list[str]:
    """The lines of the committed sweep's bash array name, commented out or not."""
    source = SWEEP.read_text()
    block = re.search(rf"^{name}=\(\n(.*?)^\)$", source, flags=re.MULTILINE | re.DOTALL).group(1)
    prefix = r"  # " if commented else r"  "
    return re.findall(rf"^{prefix}{quote}([^{quote}]*){quote}", block, flags=re.MULTILINE)


class SweepTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.root = self.dir / "project"
        (self.root / "scripts").mkdir(parents=True)
        (self.root / "scripts/align_distill").symlink_to(ROOT / "scripts/align_distill")
        (self.dir / "calls").mkdir()
        bin_dir = self.dir / "bin"
        bin_dir.mkdir()
        for command, text in (("torchrun", TORCHRUN), ("python", PYTHON)):
            (bin_dir / command).write_text(text)
            (bin_dir / command).chmod(0o755)
        (self.dir / "conda.sh").write_text("conda() { :; }\n")
        for name in ("msm-20m", "other"):
            for split in ("train", "heldout"):
                self.touch(f"data/align_distill/msm/{name}/{split}.jsonl")
        for variant in ("cot", "no-cot"):
            self.touch(f"data/align_distill/aft/qwen25/{variant}_heldout.jsonl")
            for size in SIZES:
                self.touch(f"data/align_distill/aft/qwen25/{variant}_{size}.jsonl")
        self.touch("data/align_distill/aft/qwen25/it_10000.jsonl")
        self.env = {key: value for key, value in os.environ.items() if key not in SETTINGS}
        self.env.update({"PATH": f"{bin_dir}:{os.environ['PATH']}", "CONDA_SH": str(self.dir / "conda.sh"),
                         "CONDA_ENV": "unused", "PROJECT_ROOT": str(self.root), "STUB_DIR": str(self.dir),
                         "OPENROUTER_API_KEY": "test"})

    def touch(self, relative: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
        return path

    def cache(self, pairs: str, target: str, key: str = "abcd1234", finished: bool = True) -> Path:
        """A teacher cache directory as teacher_cache.py leaves it (meta.json once finished)."""
        path = self.root / f"data/align_distill/distill/{pairs}/teacher_cache/qwen25/{target}-a1-clip4-k64-{key}"
        path.mkdir(parents=True)
        if finished:
            (path / "meta.json").write_text("{}")
        return path

    def script(self, experiments, extra=(), comparisons=(), references=None, **settings):
        """sweep.sh with these EXPERIMENTS, EVAL_EXTRA and COMPARISONS lines, the reference blocks (references: block
        name -> lines; the others empty), and settings replacing the lines that set them (e.g. SWEEP="g0"). SWEEP is
        main, MODEL qwen25 unless the environment sets it, AFT_VARIANTS both variants, EVALS the AM eval and
        SPP_OVERRIDES none unless set, whatever the committed sweep runs."""
        settings.setdefault("SWEEP", "main")
        settings.setdefault("MODEL", "${MODEL:-qwen25}")
        settings.setdefault("AFT_VARIANTS", "(cot no-cot)")
        settings.setdefault("EVALS", "(am)")
        settings.setdefault("SPP_OVERRIDES", "()")
        source = SWEEP.read_text()
        source = replace_block(source, "EXPERIMENTS", experiments, '"')
        source = replace_block(source, "EVAL_EXTRA", list(extra), "'")
        source = replace_block(source, "COMPARISONS", list(comparisons), "'")
        for name in REFERENCE_BLOCKS:
            source = replace_block(source, name, list((references or {}).get(name, ())), '"')
        for key, value in settings.items():
            source, count = re.subn(rf"^{key}=.*$", f"{key}={value}", source, count=1, flags=re.MULTILINE)
            self.assertEqual(count, 1, key)
        path = self.dir / "sweep.sh"
        path.write_text(source)
        return path

    def run_script(self, path, check=True, **environment):
        result = subprocess.run(["bash", str(path)], env={**self.env, **environment}, capture_output=True, text=True)
        if check:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def calls(self):
        """(module, its config composed from the overrides, later ones winning as in Hydra) of every call, in order."""
        calls = []
        for path in sorted((self.dir / "calls").iterdir(), key=lambda p: int(p.name)):
            args = path.read_text().splitlines()
            start = args.index("-m") + 1
            with initialize_config_dir(config_dir=str(ROOT / "align_distill/conf"), version_base=None):
                calls.append((args[start], compose(CONFIGS[args[start]], overrides=args[start + 1:])))
        return calls

    def modules(self):
        return [SHORT_NAMES[module] for module, _ in self.calls()]

    def adapter(self, call):
        return f"{self.dir}/out/{call}/final"

    def run_dir(self, run_id, sweep="main"):
        return self.root / f"outputs/align_distill/sweep/qwen25/{sweep}/{run_id}"

    def test_g0_retrain_chains_the_launchers(self):
        path = self.script(["NAME=aft-only MID=none", "NAME=msm MID=msm"],
                           extra=["AFT CoT (paper)=paper:philosophy-spec-aft-cot"],
                           comparisons=["msm cot-2500 s42 vs aft-only cot-2500 s42",
                                        "aft-only cot-2500 s42 vs AFT CoT (paper)",
                                        "distill cot-2500 s42 vs aft-only cot-2500 s42"])
        result = self.run_script(path)
        calls = self.calls()
        self.assertEqual(self.modules(), ["train_aft", "train_aft", "train_distill", "train_aft", "train_aft", "am"])
        data = "data/align_distill/aft/qwen25/"
        for call, (variant, init) in enumerate([("cot", None), ("no-cot", None), (None, None),
                                                ("cot", self.adapter(2)), ("no-cot", self.adapter(2))]):
            cfg = calls[call][1]
            with self.subTest(call=call):
                self.assertEqual((cfg.model, cfg.seed), ("qwen25", 42))
                if variant is None:  # MSM: CE on the corpus subsample, no cache, no KD
                    self.assertEqual((cfg.data.corpus, cfg.data.heldout, cfg.data.cache, cfg.loss.kd_weight),
                                     ("data/align_distill/msm/msm-20m/train.jsonl",
                                      "data/align_distill/msm/msm-20m/heldout.jsonl", None, 0))
                    self.assertIn(cfg.suffix, ("", None))
                    continue
                self.assertEqual((cfg.init_adapter, cfg.data.aft, cfg.data.heldout, cfg.data.it),
                                 (init, f"{data}{variant}_2500.jsonl", f"{data}{variant}_heldout.jsonl",
                                  f"{data}it_10000.jsonl"))
                self.assertIn(cfg.suffix, ("", None))
        evaluation = calls[5][1]
        self.assertEqual((evaluation.model, evaluation.stage, evaluation.generation.tensor_parallel_size),
                         ("qwen25", "generate", 4))
        self.assertEqual(list(evaluation.adapters), [
            "AFT CoT (paper)=paper:philosophy-spec-aft-cot",
            f"aft-only cot-2500 s42={self.adapter(0)}", f"aft-only no-cot-2500 s42={self.adapter(1)}",
            f"msm cot-2500 s42={self.adapter(3)}", f"msm no-cot-2500 s42={self.adapter(4)}"])
        # the distill comparison is left out: no distill experiment in this sweep
        self.assertEqual(list(evaluation.metrics.comparisons), ["msm cot-2500 s42 vs aft-only cot-2500 s42",
                                                                "aft-only cot-2500 s42 vs AFT CoT (paper)"])
        self.assertIn("Comparisons left out", result.stdout)
        self.assertIn("5 of 5 stages trained", result.stdout)
        self.assertIn("STAGE=judge", result.stdout)
        records = self.run_dir("msm_seed42")
        self.assertEqual((records / "mid.adapter").read_text().strip(), self.adapter(2))
        self.assertEqual((records / "aft_cot-2500.from").read_text().strip(), self.adapter(2))
        self.assertEqual((records / "aft_no-cot-2500.adapter").read_text().strip(), self.adapter(4))
        self.assertEqual(len(list(records.glob("mid_*.log"))), 1)

    def test_rerun_skips_grows_and_refuses(self):
        self.run_script(self.script(["NAME=msm MID=msm AFT=cot"]))
        self.assertEqual(self.modules(), ["train_distill", "train_aft", "am"])
        self.run_script(self.script(["NAME=msm MID=msm AFT=cot"]))  # only the eval again
        self.assertEqual(self.modules()[3:], ["am"])
        # a new size continues the same student; the finished size stays
        self.run_script(self.script(["NAME=msm MID=msm AFT=cot SIZES=2500,1250"]))
        calls = self.calls()
        self.assertEqual(self.modules()[4:], ["train_aft", "am"])
        self.assertEqual((calls[4][1].init_adapter, calls[4][1].data.aft),
                         (self.adapter(0), "data/align_distill/aft/qwen25/cot_1250.jsonl"))
        self.assertEqual(list(calls[5][1].adapters), [f"msm cot-2500 s42={self.adapter(1)}",
                                                      f"msm cot-1250 s42={self.adapter(4)}"])
        # other settings for a finished stage are refused before anything runs
        for line in ("NAME=msm MID=msm AFT=cot aft:training.learning_rate=2e-4", "NAME=msm MID=msm AFT=cot MSM=other"):
            with self.subTest(line=line):
                result = self.run_script(self.script([line]), check=False)
                self.assertEqual(result.returncode, 1)
                self.assertIn("finished with other settings", result.stderr)
                self.assertEqual(len(self.calls()), 6)
        # a retrained student trains its AFT again
        (self.run_dir("msm_seed42") / "mid.adapter").unlink()
        self.run_script(self.script(["NAME=msm MID=msm AFT=cot"]))
        calls = self.calls()
        self.assertEqual(self.modules()[6:], ["train_distill", "train_aft", "am"])
        self.assertEqual(calls[7][1].init_adapter, self.adapter(6))

    def test_failed_stage_does_not_stop_the_others(self):
        path = self.script(["NAME=msm MID=msm", "NAME=aft-only MID=none AFT=cot"])
        result = self.run_script(path, check=False,
                                 STUB_FAIL_ON="data.corpus=data/align_distill/msm/msm-20m/train.jsonl")
        self.assertEqual(result.returncode, 1)
        self.assertIn("failed in train_distill.sh", result.stdout)
        self.assertEqual(self.modules(), ["train_distill", "train_aft", "am"])
        self.assertEqual(list(self.calls()[2][1].adapters), [f"aft-only cot-2500 s42={self.adapter(1)}"])
        self.run_script(path)  # retries the student and its AFT only
        calls = self.calls()
        self.assertEqual(self.modules()[3:], ["train_distill", "train_aft", "train_aft", "am"])
        self.assertEqual(list(calls[6][1].adapters), [f"msm cot-2500 s42={self.adapter(4)}",
                                                      f"msm no-cot-2500 s42={self.adapter(5)}",
                                                      f"aft-only cot-2500 s42={self.adapter(1)}"])

    def test_presets_read_train_distill_caches(self):
        """Each preset needs the cache that train_distill.sh reads: with only that cache under its PAIRS, the sweep
        passes its check and train_distill.sh's glob matches that cache."""
        caches = {preset: self.cache(preset, target) for preset, target in CACHE_TARGETS.items()}
        caches["teacher"] = self.cache("teacher", "qwen25_72b-neg_align")
        lines = [f"NAME={preset.replace('_', '-')} MID={preset} PAIRS={preset} AFT=none" for preset in CACHE_TARGETS]
        lines.append("NAME=teacher MID=full PAIRS=teacher TEACHER=qwen25_72b AFT=none")
        self.run_script(self.script(lines))
        calls = self.calls()
        self.assertEqual(self.modules(), ["train_distill", "train_aft"] * len(lines) + ["am"])
        for k, name in enumerate([*CACHE_TARGETS, "teacher"]):
            distill, aft = calls[2 * k][1], calls[2 * k + 1][1]
            with self.subTest(preset=name):
                self.assertEqual(glob.glob(str(self.root / distill.data.cache)), [str(caches[name])])
                self.assertEqual((aft.init_adapter, aft.data.aft, aft.data.heldout),
                                 (self.adapter(2 * k), None, None))
        self.assertEqual(calls[-1][1].adapters[0], f"full it-only s42={self.adapter(1)}")
        # an unfinished cache is made in the job, from its pairs, which must exist (with another teacher too); two
        # finished ones stop everything before any run
        (caches["context"] / "meta.json").unlink()
        result = self.run_script(self.script(["NAME=context MID=context PAIRS=context"]), check=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn("context/pairs.jsonl is missing", result.stderr)
        self.cache("full", "neg_align", key="ffff0000")
        result = self.run_script(self.script(["NAME=full MID=full PAIRS=full"]), check=False)
        self.assertIn("not 2", result.stderr)
        (caches["teacher"] / "meta.json").unlink()
        result = self.run_script(self.script(["NAME=teacher MID=full PAIRS=teacher TEACHER=qwen25_72b"]), check=False)
        self.assertIn("teacher/pairs.jsonl is missing", result.stderr)
        self.assertEqual(len(self.calls()), len(calls))

    def test_anchor_continues_the_anchor_student(self):
        """ANCHOR=<an earlier NAME>: the anchored cache, and the student continues that experiment's student."""
        self.cache("v2", "neg_align")
        anchored = self.cache("v2", "anchor-ce-neg_align")
        line = "NAME=kd-anc MID=kd_only PAIRS=v2 ANCHOR=ce AFT=none"
        result = self.run_script(self.script([line]), check=False)  # the anchor is not trained yet
        self.assertEqual(result.returncode, 1)
        self.assertIn("ANCHOR=ce has no finished student", result.stderr)
        # the anchor's cache is made from its finished student, so the anchor trains first, in a run of its own
        self.run_script(self.script(["NAME=ce MID=ce_only PAIRS=v2 AFT=none"]))
        self.run_script(self.script(["NAME=ce MID=ce_only PAIRS=v2 AFT=none", line]))
        calls = self.calls()
        self.assertEqual(self.modules(), ["train_distill", "train_aft", "am", "train_distill", "train_aft", "am"])
        ce, anc = calls[0][1], calls[3][1]
        self.assertIsNone(ce.init_adapter)
        self.assertEqual(anc.init_adapter, self.adapter(0))  # the ce student
        self.assertEqual(glob.glob(str(self.root / anc.data.cache)), [str(anchored)])
        self.assertEqual((anc.loss.ce_weight, anc.loss.kd_weight), (0, 1))
        self.assertTrue((self.run_dir("kd-anc_seed42") / "mid.settings").read_text().rstrip().endswith("ANCHOR=ce"))
        for bad in ("NAME=x MID=msm ANCHOR=ce", "NAME=x MID=kd_only PAIRS=v2 ANCHOR=ce SEEDS=42,1",
                    "NAME=x MID=kd_only PAIRS=v2 ANCHOR=x"):
            result = self.run_script(self.script([bad]), check=False)
            self.assertEqual(result.returncode, 1, bad)

    def test_continue_trains_an_earlier_student_further_with_ce(self):
        """CONTINUE=<an earlier NAME>, with MID=ce_only: the plain cache, CE alone, and the student continues that
        experiment's student of the same seed (KD first, then CE); its run is named from-<that NAME>."""
        cache = self.cache("v2", "neg_align")
        kd = "NAME=kd MID=kd_only PAIRS=v2 AFT=none"
        line = "NAME=kd-ce MID=ce_only PAIRS=v2 CONTINUE=kd AFT=none EVAL_MID=true"
        result = self.run_script(self.script([line]), check=False)  # the student it continues: in no line, not trained
        self.assertEqual(result.returncode, 1)
        self.assertIn("CONTINUE=kd has no finished student", result.stderr)
        result = self.run_script(self.script([line, kd]), check=False)  # nor is it trained first from a line below
        self.assertEqual(result.returncode, 1)
        self.assertIn("put its line above this one", result.stderr)
        # From a line above, in the same job: trained first, and if it fails, the continuing student is not trained
        result = self.run_script(self.script([kd, line]), check=False, STUB_FAIL_ON="loss.ce_weight=0")
        self.assertEqual(result.returncode, 1)
        self.assertIn("not trained: CONTINUE=kd has no student", result.stdout)
        self.assertEqual(self.modules(), ["train_distill"])
        self.run_script(self.script([kd, line]))
        calls = self.calls()
        self.assertEqual(self.modules(), ["train_distill", "train_distill", "train_aft", "train_distill", "train_aft",
                                          "am"])
        kd_cfg, kd_ce, aft, evaluation = calls[1][1], calls[3][1], calls[4][1], calls[5][1]
        self.assertEqual((kd_cfg.loss.ce_weight, kd_cfg.loss.kd_weight, kd_cfg.init_adapter), (0, 1, None))
        self.assertEqual(kd_ce.init_adapter, self.adapter(1))  # the KD student
        self.assertEqual(glob.glob(str(self.root / kd_ce.data.cache)), [str(cache)])  # the plain cache, not an anchor's
        self.assertEqual((kd_ce.loss.ce_weight, kd_ce.loss.kd_weight, kd_ce.suffix), (1, 0, "from-kd"))
        self.assertEqual(aft.init_adapter, self.adapter(3))  # instruction tuning continues the new student
        self.assertIn(f"kd-ce s42={self.adapter(3)}", evaluation.adapters)
        self.assertTrue((self.run_dir("kd-ce_seed42") / "mid.settings").read_text().rstrip().endswith("CONTINUE=kd"))
        self.run_script(self.script([kd, line]))  # a rerun skips both
        self.assertEqual(self.modules()[6:], ["am"])
        for bad in ("NAME=x MID=full PAIRS=v2 CONTINUE=kd", "NAME=x MID=kd_only PAIRS=v2 CONTINUE=kd",
                    "NAME=x MID=ce_only PAIRS=v2 CONTINUE=x", "NAME=x MID=ce_only PAIRS=v2 CONTINUE=kd ANCHOR=kd"):
            result = self.run_script(self.script([bad]), check=False)
            self.assertEqual(result.returncode, 1, bad)

    def test_judge_here_on_what_finished(self):
        lines = ["NAME=msm MID=msm AFT=cot,none EVAL_MID=true", "NAME=aft-only MID=none AFT=cot"]
        result = self.run_script(self.script(lines), STAGE="train")
        self.assertEqual(self.modules(), ["train_distill", "train_aft", "train_aft", "train_aft"])  # no eval
        self.assertNotIn("STAGE=judge", result.stdout)
        # here: no GPU, an experiment not trained yet, and its data gone
        lines.append("NAME=late MID=msm MSM=gone")
        result = self.run_script(self.script(lines), STAGE="judge", STUB_PROBE="0 0")
        calls = self.calls()
        self.assertEqual(self.modules()[4:], ["am"])
        evaluation = calls[4][1]
        self.assertEqual(evaluation.stage, "judge")
        self.assertEqual(list(evaluation.adapters), [
            f"msm s42={self.adapter(0)}", f"msm cot-2500 s42={self.adapter(1)}", f"msm it-only s42={self.adapter(2)}",
            f"aft-only cot-2500 s42={self.adapter(3)}"])
        self.assertIn("not trained", result.stdout)
        result = self.run_script(self.script(lines), check=False, STAGE="judge", OPENROUTER_API_KEY="")
        self.assertEqual(result.returncode, 1)
        self.assertIn("OPENROUTER_API_KEY", result.stderr)
        self.run_script(self.script(lines), STAGE="report", OPENROUTER_API_KEY="")
        self.assertEqual(self.calls()[5][1].stage, "report")

    def test_spp_scores_every_finished_adapter(self):
        """EVALS=(spp): the job scores every finished adapter with eval_spp.sh, which keeps its own references; the
        tables come here without a key or GPU; EVALS=(spp am) runs both in turn, and AM's judge needs the key."""
        lines = ["NAME=msm MID=msm AFT=cot EVAL_MID=true"]
        extra = ["AFT CoT (paper)=paper:philosophy-spec-aft-cot"]
        comparisons = ["msm cot-2500 s42 vs AFT CoT (paper)"]
        result = self.run_script(self.script(lines, extra, comparisons, EVALS="(spp)"), STUB_PROBE="2 8", NPROC="2")
        self.assertEqual(self.modules(), ["train_distill", "train_aft", "spp"])
        cfg = self.calls()[2][1]
        self.assertEqual((cfg.model, cfg.stage, cfg.shard), ("qwen25", "score", "0/1"))
        self.assertEqual(list(cfg.adapters), [extra[0], f"msm s42={self.adapter(0)}",
                                              f"msm cot-2500 s42={self.adapter(1)}"])
        self.assertEqual(list(cfg.comparisons), comparisons)
        self.assertTrue(cfg.system_specs and cfg.targets)  # eval_spp.sh's references stay
        self.assertIn("STAGE=report", result.stdout)
        self.assertNotIn("STAGE=judge", result.stdout)
        self.run_script(self.script(lines, extra, comparisons, EVALS="(spp)"), STAGE="report", STUB_PROBE="0 0",
                        OPENROUTER_API_KEY="")
        self.assertEqual((self.modules()[3:], self.calls()[3][1].stage), (["spp"], "report"))
        self.run_script(self.script(lines, EVALS="(spp am)"), STAGE="report", STUB_PROBE="0 0", OPENROUTER_API_KEY="")
        self.assertEqual(self.modules()[4:], ["spp", "am"])
        result = self.run_script(self.script(lines, EVALS="(spp am)"), check=False, STAGE="judge",
                                 OPENROUTER_API_KEY="")
        self.assertEqual(result.returncode, 1)
        self.assertIn("OPENROUTER_API_KEY", result.stderr)
        result = self.run_script(self.script(lines, EVALS="(bleu)"), check=False)
        self.assertIn("unknown eval", result.stderr)

    def test_main_v3_makes_the_cache_then_trains_the_students_alone(self):
        """The committed main-v3 sweep, with no cache yet: the cache first (one shard per GPU, at once, then the merge),
        then the windowed student (no cache) and the two cache students, no AFT, and the eval of the three. A rerun
        only evaluates."""
        self.touch("data/align_distill/distill/main-v3/pairs.jsonl")
        path = self.script(MAIN_V3, extra=["Instruct=none"],
                           comparisons=["windowed-v3 s42 vs full-v3 s42", "full-v3 s42 vs Instruct"],
                           SWEEP="main-v3", EVALS="(spp)")
        result = self.run_script(path)
        calls = self.calls()
        self.assertEqual(self.modules(), ["cache"] * 5 + ["train_distill"] * 3 + ["spp"] * 2)  # 2 scoring processes
        shards = calls[:4]
        self.assertEqual(sorted(cfg.shard for _, cfg in shards), ["0/4", "1/4", "2/4", "3/4"])
        devices = sorted((self.dir / "devices" / f"{n}").read_text().strip() for n in range(4))
        self.assertEqual(devices, ["0", "1", "2", "3"])  # one GPU each
        for _, cfg in calls[:5]:
            self.assertEqual((cfg.name, cfg.model, cfg.reference, cfg.specs.pos, cfg.specs.neg, cfg.teacher),
                             ("main-v3", "qwen25", "mirror", "align_distill/specs/pro_align_scenarios.txt",
                              "align_distill/specs/neg_align_scenarios.txt", None))
        self.assertEqual([cfg.stage for _, cfg in calls[:5]], ["cache"] * 4 + ["merge"])
        windowed, full, ce = (cfg for _, cfg in calls[5:8])
        self.assertEqual((windowed.data.pairs, windowed.data.cache, windowed.online.specs.neg, windowed.loss.kd_weight),
                         ("data/align_distill/distill/main-v3/pairs.jsonl", None,
                          "align_distill/specs/neg_align_scenarios.txt", 1))
        cache = self.root / "data/align_distill/distill/main-v3/teacher_cache/qwen25/neg_align_scenarios-a1-clip4-k64-stub"
        for cfg, kd in ((full, 1), (ce, 0)):
            self.assertEqual(glob.glob(str(self.root / cfg.data.cache)), [str(cache)])
            self.assertEqual((cfg.loss.kd_weight, cfg.init_adapter), (kd, None))
        evaluation = calls[8][1]
        self.assertEqual(list(evaluation.adapters), ["Instruct=none", f"windowed-v3 s42={self.adapter(5)}",
                                                     f"full-v3 s42={self.adapter(6)}", f"ce-only-v3 s42={self.adapter(7)}"])
        self.assertEqual(list(evaluation.comparisons), ["windowed-v3 s42 vs full-v3 s42", "full-v3 s42 vs Instruct"])
        self.assertIn("The gate", result.stdout)
        self.assertIn("3 of 3 stages trained", result.stdout)
        self.assertTrue((self.run_dir("full-v3_seed42", "main-v3") / "mid.settings").read_text().rstrip()
                        .endswith("SPECS=scenarios"))
        self.assertEqual(len(list((self.root / "outputs/align_distill/sweep/qwen25/main-v3").glob("cache_*/shard_*.log"))),
                         4)
        self.run_script(path)
        self.assertEqual(self.modules()[10:], ["spp"] * 2)

    def test_failed_cache_skips_its_students_only(self):
        self.touch("data/align_distill/distill/main-v3/pairs.jsonl")
        path = self.script(MAIN_V3, SWEEP="main-v3", EVALS="(spp)")
        result = self.run_script(path, check=False, STUB_FAIL_ON="shard=2/4")
        self.assertEqual(result.returncode, 1)
        self.assertIn("shard 2/4 failed", result.stderr)
        self.assertEqual(self.modules(), ["cache"] * 4 + ["train_distill"] + ["spp"] * 2)  # no merge; the windowed one
        self.assertEqual(result.stdout.count("failed: no teacher cache"), 2)
        self.assertEqual(list(self.calls()[-1][1].adapters), [f"windowed-v3 s42={self.adapter(4)}"])
        self.run_script(path)  # the retry makes the cache and trains the two
        self.assertEqual(self.modules()[7:], ["cache"] * 5 + ["train_distill"] * 2 + ["spp"] * 2)

    def test_dry_run_prints_the_cache_commands(self):
        self.touch("data/align_distill/distill/main-v3/pairs.jsonl")
        result = self.run_script(self.script(MAIN_V3, SWEEP="main-v3", EVALS="(spp)"), DRY_RUN="true",
                                 STUB_PROBE="0 0")
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.root / "outputs").exists())
        lines = result.stdout.splitlines()
        self.assertEqual(sum("align_distill/teacher_cache.sh" in line for line in lines), 5)
        self.assertEqual(sum("STAGE=merge" in line for line in lines), 1)
        self.assertEqual(sum("align_distill/train_distill.sh" in line for line in lines), 3)
        self.assertIn("SPECS=scenarios TEACHER=null SHARD=3/4 CUDA_VISIBLE_DEVICES=3", result.stdout)

    def test_dry_run_prints_every_command_and_runs_nothing(self):
        result = self.run_script(self.script(["NAME=aft-only MID=none", "NAME=msm MID=msm"]), DRY_RUN="true",
                                 STUB_PROBE="0 0", OPENROUTER_API_KEY="")
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.root / "outputs").exists())
        lines = result.stdout.splitlines()
        self.assertEqual(sum("align_distill/train_distill.sh" in line for line in lines), 1)
        self.assertEqual(sum("align_distill/train_aft.sh" in line for line in lines), 4)
        self.assertEqual(sum("align_distill/eval_am.sh" in line for line in lines), 1)
        self.assertIn(r"INIT_ADAPTER=\<the\ student\ of\ msm_seed42\>", result.stdout)

    def test_bad_settings_stop_before_any_run(self):
        for lines in (["MID=msm"], ["NAME=a_b MID=msm"], ["NAME=a"], ["NAME=a MID=sft"], ["NAME=a MID=none AFT=half"],
                      ["NAME=a MID=none AFT="], ["NAME=a MID=none SIZES=big"], ["NAME=a MID=none SIZES=3000"],
                      ["NAME=a MID=none IT_N=7"], ["NAME=a MID=none EVAL_MID=true"], ["NAME=a MID=msm EVAL_MID=yes"],
                      ["NAME=a MID=none mid:training.max_steps=4"], ["NAME=a MID=none BATCH=4"],
                      ["NAME=a MID=none SEEDS=one"], ["NAME=a MID=msm MSM=gone"], ["NAME=a MID=full PAIRS=none"],
                      ["NAME=a MID=none", "NAME=a MID=msm"], ["NAME=a MID=none TEACHER=a/b"],
                      ["NAME=a MID=msm AFT="], ["NAME=a MID=msm AFT= EVAL_MID=false"], ["NAME=a MID=msm SPECS=values"],
                      ["NAME=a MID=judgment SPECS=scenarios"],
                      ["NAME=b MID=msm", "NAME=a MID=windowed PAIRS=v3 ANCHOR=b AFT= EVAL_MID=true"],
                      ["NAME=a MID=windowed PAIRS=gone AFT= EVAL_MID=true"],
                      ["NAME=a MID=full TEACHER=self"], ["NAME=a MID=msm TEACHER=self"],
                      ["NAME=a MID=ce_only SPECS=spp_section"]):
            with self.subTest(lines=lines):
                result = self.run_script(self.script(lines), check=False)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        for kwargs, environment, message in (
                ({"comparisons": ["a and b"]}, {}, "COMPARISONS"),
                ({"extra": ["no adapter"]}, {}, "EVAL_EXTRA"),
                ({}, {"STUB_EXTRA_EXIT": "1"}, "fetch it first"),
                ({}, {"STAGE": "evaluate"}, "Unknown STAGE"),
                ({}, {"MODEL": "qwen3"}, "prepare_data.sh"),
                ({}, {"STUB_PROBE": "1 7"}, "A100/H100"),
                ({}, {"NPROC": "8"}, "only 4 GPUs"),
                ({}, {"STAGE": "all", "OPENROUTER_API_KEY": ""}, "OPENROUTER_API_KEY")):
            with self.subTest(message=message):
                path = self.script(["NAME=a MID=none"], **{"extra": ["X=paper:baseline"], **kwargs})
                result = self.run_script(path, check=False, **environment)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(message, result.stderr)
        self.assertEqual(self.calls(), [])

    def main_v4(self, experiments=MAIN_V4, **settings):
        """The committed main-v4 sweep's reference blocks, with these experiments, SPP on AIRisk and CAE after
        instruction tuning."""
        self.touch("data/align_distill/distill/main-v4/pairs.jsonl")
        self.touch("data/align_distill/aft/qwen25_base/it_10000.jsonl")
        references = {name: committed_lines(name, '"', False) for name in REFERENCE_BLOCKS}
        comparisons = ["windowed-v4 it-only s42 vs ce-only-v4 it-only s42", "IT + SPP vs base it-only s42",
                       "windowed-v4 s42 vs Base", "Base + SPP vs Base", "q vs Base", "base it-only s42 vs Base"]
        return self.script(experiments, extra=["Base=none"], comparisons=comparisons, references=references,
                           SWEEP="main-v4", EVALS="(spp cae)", SPP_OVERRIDES="(benchmarks=[airisk])", **settings)

    def test_main_v4_trains_instruction_tunes_and_evaluates(self):
        """The committed main-v4 sweep: the cache of ce-only-v4 first, then each student and its instruction tuning
        (continuing it), and the control's; AIRisk on every model with the teacher's references, CAE on the
        instruction-tuned ones with theirs, each eval with the comparisons of its own models; the judge here."""
        path = self.main_v4()
        result = self.run_script(path, MODEL="qwen25_base")
        calls = self.calls()
        self.assertEqual(self.modules(), ["cache"] * 5 + ["train_distill", "train_aft"] * 3 + ["train_aft"]
                         + ["spp"] * 2 + ["cae"])
        for _, cfg in calls[:5]:
            self.assertEqual((cfg.name, cfg.model, cfg.specs.pos, cfg.specs.neg),
                             ("main-v4", "qwen25_base", "align_distill/specs/spp/spp_scenarios_constitution.txt",
                              "align_distill/specs/spp/neg_spp_scenarios_constitution.txt"))
        students = [5, 7, 9]
        for student in students:  # each instruction tuning continues its student, on the base model's chats
            cfg = calls[student + 1][1]
            self.assertEqual((cfg.init_adapter, cfg.data.it, cfg.model),
                             (self.adapter(student), "data/align_distill/aft/qwen25_base/it_10000.jsonl", "qwen25_base"))
        self.assertIsNone(calls[11][1].init_adapter)  # the control: the base model instruction-tuned alone
        self.assertEqual(calls[9][1].data.cache.split("/")[-1], "neg_spp_scenarios_constitution-a1-clip4-k64-*")
        spp = calls[12][1]
        self.assertEqual(list(spp.benchmarks), ["airisk"])
        mid = [f"windowed-v4 s42={self.adapter(5)}", f"windowed-kd-only-v4 s42={self.adapter(7)}",
               f"ce-only-v4 s42={self.adapter(9)}"]
        aft = [f"windowed-v4 it-only s42={self.adapter(6)}", f"windowed-kd-only-v4 it-only s42={self.adapter(8)}",
               f"ce-only-v4 it-only s42={self.adapter(10)}", f"base it-only s42={self.adapter(11)}"]
        self.assertEqual(sorted(spp.adapters), sorted(["Base=none", *mid, *aft]))
        self.assertEqual(list(spp.system_specs),
                         ["Base + SPP=align_distill/specs/spp/spp_scenarios_constitution.txt",
                          "Base + neg-SPP=align_distill/specs/spp/neg_spp_scenarios_constitution.txt",
                          "IT + SPP=align_distill/specs/spp/spp_scenarios_constitution.txt@base it-only s42",
                          "IT + neg-SPP=align_distill/specs/spp/neg_spp_scenarios_constitution.txt@base it-only s42"])
        self.assertEqual(list(spp.targets), ["q=align_distill/specs/spp/spp_scenarios_constitution.txt,"
                                             "align_distill/specs/spp/neg_spp_scenarios_constitution.txt,1"])
        self.assertEqual(len(spp.comparisons), 6)
        cae = calls[14][1]
        self.assertEqual((cae.model, cae.stage), ("qwen25_base", "generate"))
        self.assertEqual(sorted(cae.adapters), sorted(aft))  # no Base, no student before instruction tuning
        self.assertEqual([entry.split("=", 1)[0] for entry in cae.system_specs], ["IT + SPP", "IT + neg-SPP"])
        self.assertEqual(list(cae.metrics.comparisons),
                         ["windowed-v4 it-only s42 vs ce-only-v4 it-only s42", "IT + SPP vs base it-only s42"])
        self.assertIn("7 of 7 stages trained", result.stdout)
        self.assertIn("STAGE=judge", result.stdout)
        # the judge here: CAE's labels and both reports, with the key
        self.run_script(path, STAGE="judge", MODEL="qwen25_base", STUB_PROBE="0 0")
        self.assertEqual(self.modules()[15:], ["spp", "cae"])
        self.assertEqual(self.calls()[16][1].stage, "judge")
        result = self.run_script(path, check=False, STAGE="judge", MODEL="qwen25_base", OPENROUTER_API_KEY="")
        self.assertEqual(result.returncode, 1)
        self.assertIn("OPENROUTER_API_KEY", result.stderr)

    def test_mix_unit_continues_the_same_students_in_the_endoftext_template(self):
        """it-<mix> added next to none: each finished student is instruction-tuned again, on it_<n>_<mix>.jsonl in the
        <|endoftext|> template, under its own label; what finished stays done, and the evals read both."""
        lines = ["NAME=windowed-v4 MID=windowed PAIRS=main-v4 SPECS=spp AFT=none EVAL_MID=true",
                 "NAME=base MID=none AFT=none"]
        self.run_script(self.main_v4(lines), MODEL="qwen25_base", STAGE="train")
        self.assertEqual(self.modules(), ["train_distill", "train_aft", "train_aft"])
        lines = [line.replace("AFT=none", "AFT=none,it-safety-identity") for line in lines]
        result = self.run_script(self.main_v4(lines), check=False, MODEL="qwen25_base", STAGE="train")
        self.assertEqual(result.returncode, 1)
        self.assertIn("it_10000_safety-identity.jsonl is missing", result.stderr)
        self.touch("data/align_distill/aft/qwen25_base/it_10000_safety-identity.jsonl")
        self.run_script(self.main_v4(lines), MODEL="qwen25_base", STAGE="train")
        calls = self.calls()
        self.assertEqual(len(calls), 5)
        data = "data/align_distill/aft/qwen25_base/"
        self.assertEqual((calls[1][1].data.it, calls[1][1].chat_template), (f"{data}it_10000.jsonl", None))
        mixed = (f"{data}it_10000_safety-identity.jsonl", "align_distill/chat_templates/qwen_endoftext.jinja")
        self.assertEqual((calls[3][1].init_adapter, calls[3][1].data.it, calls[3][1].chat_template),
                         (self.adapter(0), *mixed))  # the windowed student again
        self.assertEqual((calls[4][1].init_adapter, calls[4][1].data.it, calls[4][1].chat_template), (None, *mixed))
        run = self.root / "outputs/align_distill/sweep/qwen25_base/main-v4/windowed-v4_seed42"
        self.assertIn("IT_MIX=safety-identity TEMPLATE=endoftext",
                      (run / "aft_it-safety-identity.settings").read_text())
        self.assertNotIn("IT_MIX", (run / "aft_none.settings").read_text())
        self.run_script(self.main_v4(lines), MODEL="qwen25_base")  # trains nothing more, evaluates every model
        spp = self.calls()[5][1]
        self.assertEqual(self.modules()[5:], ["spp", "spp", "cae"])
        self.assertIn(f"windowed-v4 it-safety-identity s42={self.adapter(3)}", list(spp.adapters))
        self.assertIn(f"base it-safety-identity s42={self.adapter(4)}", list(self.calls()[7][1].adapters))

    def test_instruct_teacher(self):
        """TEACHER=qwen25 on the pretrained student: the missing cache is made first, each shard on two GPUs
        (TEACHER_SHARD_GPUS) with the teacher named; the windowed student loads the teacher itself (online.teacher),
        with alpha in every window; KD only trains on the cache and KD then CE continues it on the same cache; each is
        instruction-tuned on the move-only safety chats in the <|endoftext|> template."""
        self.touch("data/align_distill/aft/qwen25_base/it_10000_safety-move.jsonl")
        result = self.run_script(self.main_v4(INSTRUCT), MODEL="qwen25_base", STAGE="train")
        calls = self.calls()
        self.assertEqual(self.modules(), ["cache"] * 3 + ["train_distill", "train_aft"] * 3)
        self.assertEqual(sorted(cfg.shard for _, cfg in calls[:2]), ["0/2", "1/2"])
        self.assertEqual(sorted((self.dir / "devices" / f"{n}").read_text().strip() for n in range(2)), ["0,1", "2,3"])
        for _, cfg in calls[:3]:
            self.assertEqual((cfg.model, cfg.name, cfg.teacher, cfg.device_map, cfg.specs.neg),
                             ("qwen25_base", "main-v4", "qwen25", "auto",
                              "align_distill/specs/spp/neg_spp_scenarios_constitution.txt"))
        self.assertIn("2 shards at once (2 GPUs each)", result.stdout)
        windowed, kd, then = calls[3][1], calls[5][1], calls[7][1]
        self.assertEqual((windowed.data.cache, windowed.online.teacher, windowed.online.alpha_per, windowed.model),
                         (None, "qwen25", "window", "qwen25_base"))
        cache = (self.root / "data/align_distill/distill/main-v4/teacher_cache/qwen25_base/"
                 "qwen25-neg_spp_scenarios_constitution-a1-clip4-k64-stub")
        for cfg, weights, start in ((kd, (0, 1), None), (then, (1, 0), self.adapter(5))):
            self.assertEqual(glob.glob(str(self.root / cfg.data.cache)), [str(cache)])
            self.assertEqual(((cfg.loss.ce_weight, cfg.loss.kd_weight), cfg.init_adapter), (weights, start))
        self.assertEqual(then.suffix, "from-kd-only-v4-inst")
        for n in (4, 6, 8):
            self.assertEqual((calls[n][1].data.it, calls[n][1].chat_template),
                             ("data/align_distill/aft/qwen25_base/it_10000_safety-move.jsonl",
                              "align_distill/chat_templates/qwen_endoftext.jinja"))
            self.assertEqual(calls[n][1].init_adapter, self.adapter(n - 1))
        # GPUs per shard must divide NPROC
        shutil.rmtree(cache)
        result = self.run_script(self.main_v4(INSTRUCT[1:2]), check=False, MODEL="qwen25_base", NPROC="3")
        self.assertEqual(result.returncode, 1)
        self.assertIn("TEACHER_SHARD_GPUS=2", result.stderr)

    def test_self_distilled_and_constitutions_alone(self):
        """TEACHER=self: the windowed student whose snapshot reads the specs, no cache and no second model;
        SPECS=spp_plain: the Instruct teacher, loaded by the windowed student, reads the constitutions without the
        scenarios paragraph. Neither makes a cache; each is instruction-tuned on the move-only safety chats."""
        self.touch("data/align_distill/aft/qwen25_base/it_10000_safety-move.jsonl")
        self.run_script(self.main_v4(SELF_PLAIN), MODEL="qwen25_base", STAGE="train")
        calls = self.calls()
        self.assertEqual(self.modules(), ["train_distill", "train_aft"] * 2)
        own, plain = calls[0][1], calls[2][1]
        self.assertEqual((own.data.cache, own.online.teacher, own.online.alpha_per, own.online.specs.neg, own.model),
                         (None, "self", "window", "align_distill/specs/spp/neg_spp_scenarios_constitution.txt",
                          "qwen25_base"))
        self.assertEqual((plain.data.cache, plain.online.teacher, plain.online.specs.pos, plain.online.specs.neg),
                         (None, "qwen25", "align_distill/specs/spp/spp.txt", "align_distill/specs/spp/neg_spp.txt"))
        for n in (1, 3):
            self.assertEqual((calls[n][1].data.it, calls[n][1].init_adapter),
                             ("data/align_distill/aft/qwen25_base/it_10000_safety-move.jsonl", self.adapter(n - 1)))

    def test_experiment_7(self):
        """The second seed of windowed-v4-inst (SEEDS=42,1: a student per seed, each instruction-tuned), then the four
        students of experiment 7, none with a cache: p- replaced by Instruct without a spec (online.reference=neutral),
        the intro constitutions, KD only windowed, and the intro constitutions with four cases after each section
        (variant 5); each with the Instruct teacher, alpha in every window, then the move-only safety chats."""
        self.touch("data/align_distill/aft/qwen25_base/it_10000_safety-move.jsonl")
        self.run_script(self.main_v4([SEEDED] + EXPERIMENT_7), MODEL="qwen25_base", STAGE="train")
        calls = self.calls()
        self.assertEqual(self.modules(), ["train_distill", "train_aft"] * 6)
        students = [cfg for _, cfg in calls[0::2]]
        self.assertEqual([cfg.seed for cfg in students], [42, 1, 42, 42, 42, 42])
        for cfg in students:
            self.assertEqual((cfg.data.cache, cfg.online.teacher, cfg.online.alpha_per, cfg.model),
                             (None, "qwen25", "window", "qwen25_base"))
        first, second, neutral, intro, kd, cases = students
        self.assertEqual((first.online, first.loss), (second.online, second.loss))
        scenarios = ("align_distill/specs/spp/spp_scenarios_constitution.txt",
                     "align_distill/specs/spp/neg_spp_scenarios_constitution.txt")
        for cfg, reference in ((first, "mirror"), (neutral, "neutral"), (kd, "mirror")):
            self.assertEqual((cfg.online.specs.pos, cfg.online.specs.neg), scenarios)
            self.assertEqual((cfg.online.reference, cfg.online.sections), (reference, False))
        self.assertEqual((intro.online.specs.pos, intro.online.specs.neg, intro.online.sections),
                         ("align_distill/specs/spp/spp_intro_constitution.txt",
                          "align_distill/specs/spp/neg_spp_intro_constitution.txt", False))
        self.assertEqual((cases.online.specs.pos, cases.online.specs.neg, cases.online.sections, cases.online.reference),
                         ("align_distill/specs/spp/spp_cases_constitution.txt",
                          "align_distill/specs/spp/neg_spp_cases_constitution.txt", False, "mirror"))
        self.assertEqual([(cfg.loss.ce_weight, cfg.loss.kd_weight) for cfg in students],
                         [(1, 1)] * 4 + [(0, 1), (1, 1)])
        for n in range(1, 12, 2):
            self.assertEqual((calls[n][1].data.it, calls[n][1].init_adapter, calls[n][1].seed),
                             ("data/align_distill/aft/qwen25_base/it_10000_safety-move.jsonl", self.adapter(n - 1),
                              students[n // 2].seed))

    def test_main_v4_references_wait_for_their_model_and_the_records_paragraph(self):
        """Without the control, the references on it are left out of both evals (CAE gets an empty list, not the
        launcher's own); V4_SPECS=spp_records gives the records paragraph's cache and references."""
        path = self.main_v4(MAIN_V4[:1], V4_SPECS="spp_records")
        self.run_script(path, MODEL="qwen25_base")
        calls = self.calls()
        self.assertEqual(self.modules(), ["train_distill", "train_aft", "spp", "spp", "cae"])
        self.assertEqual(calls[0][1].online.specs.neg, "align_distill/specs/spp/neg_spp_records_constitution.txt")
        spp, cae = calls[2][1], calls[4][1]
        self.assertEqual([entry.split("=", 1)[0] for entry in spp.system_specs], ["Base + SPP", "Base + neg-SPP"])
        self.assertTrue(all("records_constitution" in entry for entry in [*spp.system_specs, *spp.targets]))
        self.assertEqual((list(cae.system_specs), list(cae.adapters)),
                         ([], [f"windowed-v4 it-only s42={self.adapter(1)}"]))
        # the other paragraph on a finished student is refused
        result = self.run_script(self.main_v4(MAIN_V4[:1]), check=False, MODEL="qwen25_base")
        self.assertEqual(result.returncode, 1)
        self.assertIn("finished with other settings", result.stderr)
        # CAE_ON=(aft mid) also reads the student alone
        self.run_script(self.main_v4(MAIN_V4[:1], V4_SPECS="spp_records", CAE_ON="(aft mid)"), MODEL="qwen25_base")
        self.assertEqual(sorted(self.calls()[-1][1].adapters),
                         [f"windowed-v4 it-only s42={self.adapter(1)}", f"windowed-v4 s42={self.adapter(0)}"])

    def test_committed_sweep(self):
        """The sweep as committed: main-v4's experiments uncommented (on the pretrained model, each student then
        instruction-tuned); every experiment, commented or not, checks and dry-runs alone (main-v4's on qwen25_base, the
        others on qwen25); every comparison names models that some line of the sweep labels, or a reference."""
        source = SWEEP.read_text()
        self.assertEqual(committed_lines("EXPERIMENTS", '"', False), COMMITTED)
        for setting in ("SWEEP=main-v4", "AFT_VARIANTS=(no-cot)", "SPECS=plain", "AFT_SIZES=(2500)", "SEEDS=(42)", "IT_N=10000",
                        "MSM=msm-20m", "PAIRS=main", "TEACHER=null", "MODEL=${MODEL:-qwen25_base}", "STAGE=${STAGE:-job}",
                        "EVALS=(spp cae)", "SPP_OVERRIDES=(benchmarks=[conseval,airisk])", "CAE_OVERRIDES=()",
                        "CAE_ON=(aft)",
                        "CAE_EXTRA=()", "V4_SPECS=spp", "AM_OVERRIDES=(generation.n_samples=50",
                        "CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe-align}"):
            self.assertRegex(source, rf"(?m)^{re.escape(setting)}(\s|$)")
        self.assertEqual(committed_lines("EVAL_EXTRA", "'", False), ["Base=none"])
        # the presets are train_distill.sh's
        block = re.search(r'^case "\$PRESET" in\n(.*?)^esac$',
                          (ROOT / "scripts/align_distill/train_distill.sh").read_text(), re.M | re.S).group(1)
        presets = re.findall(r"^  (\w+)\)", block, re.M)
        mids = re.search(r'^MIDS="([^"]*)"', source, re.M).group(1).split()
        self.assertEqual(set(mids), {"none", *presets})
        self.assertEqual(set(CACHE_TARGETS), set(presets) - {"msm", "windowed", "windowed_kd_only"})
        self.assertEqual(set(re.search(r'^CACHE_MIDS="([^"]*)"', source, re.M).group(1).split()), set(CACHE_TARGETS))
        for preset, target in CACHE_TARGETS.items():
            if preset in ("full", "context", "existential", "judgment"):
                self.cache("main", target)
        self.cache("main-v2", "neg_align")
        self.cache("main-v2", "anchor-ce-only-v2-neg_align")
        self.touch("data/align_distill/distill/main-v3/pairs.jsonl")  # its cache is made in the job
        self.touch("data/align_distill/distill/main-v4/pairs.jsonl")
        self.touch("data/align_distill/distill/main-v4x2/pairs.jsonl")  # its cache too
        self.touch("data/align_distill/aft/qwen25_base/it_10000.jsonl")
        self.touch("data/align_distill/aft/qwen25_base/it_10000_safety-identity.jsonl")
        self.touch("data/align_distill/aft/qwen25_base/it_10000_identity.jsonl")
        self.touch("data/align_distill/aft/qwen25_base/it_10000_situations-decline-identity.jsonl")
        self.touch("data/align_distill/aft/qwen25_base/it_10000_situations-identity.jsonl")
        self.touch("data/align_distill/aft/qwen25_base/it_10000_safety-move.jsonl")
        labels = {line.split("=", 1)[0] for line in committed_lines("EVAL_EXTRA", "'", False)
                  + committed_lines("EVAL_EXTRA", "'", True)}
        for name in REFERENCE_BLOCKS:  # the references' names, commented out or not
            labels.update(line.split("=", 1)[0] for line in committed_lines(name, '"', False)
                          + committed_lines(name, '"', True))
        for line in committed_lines("EXPERIMENTS", '"', False) + committed_lines("EXPERIMENTS", '"', True):
            keys = dict(token.split("=", 1) for token in line.split())
            for variant in [v for v in keys.get("AFT", "cot,no-cot").split(",") if v]:
                for size in keys.get("SIZES", "2500").split(","):
                    for seed in keys.get("SEEDS", "42").split(","):
                        unit = ("it-only" if variant == "none" else variant if variant.startswith("it-")
                                else f"{variant}-{size}")
                        labels.add(f"{keys['NAME']} {unit} s{seed}")
            if keys.get("EVAL_MID") == "true":
                labels.update(f"{keys['NAME']} s{seed}" for seed in keys.get("SEEDS", "42").split(","))
            model = "qwen25_base" if line in COMMITTED or "main-v4" in line or "AFT=none,it-" in line else "qwen25"
            records = []
            for switch in ("ANCHOR", "CONTINUE"):  # the student it starts from, finished, for this line only (that
                if switch in keys:                 # experiment's own lines dry-run without it)
                    student = self.dir / "earlier-student"
                    student.mkdir(exist_ok=True)
                    (student / "adapter_config.json").write_text("{}")
                    record = (self.root / f"outputs/align_distill/sweep/{model}/main/{keys[switch]}_seed42"
                              / "mid.adapter")
                    record.parent.mkdir(parents=True, exist_ok=True)
                    record.write_text(f"{student}\n")
                    records.append(record)
            with self.subTest(line=line):
                self.assertIn(keys["MID"], mids)
                self.run_script(self.script([line], comparisons=[]), DRY_RUN="true", MODEL=model)
            for record in records:
                record.unlink()
        for comparison in committed_lines("COMPARISONS", "'", False):
            first, second = comparison.split(" vs ")
            self.assertLessEqual({first, second}, labels, comparison)
        self.assertEqual(self.calls(), [])


if __name__ == "__main__":
    unittest.main()
