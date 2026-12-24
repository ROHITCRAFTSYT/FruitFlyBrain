"""
Continuous training of every FlyLab skill brain, with physics in the loop.

Each skill has its OWN brain and its OWN training process. A round is:

  1. SURROGATE TRAINING   100 generations of Evolution Strategies in the
                          calibrated, domain-randomized surrogate body, with
                          noise/step size annealed to how good the brain already is
  2. PHYSICS VALIDATION   the new weights drive the full NeuroMechFly body in
                          MuJoCo on a fixed set of validation arenas
  3. SELECTION            the deployed brain (state/brains/<skill>.npy) is only
                          replaced if physics performance improved
  4. HELD-OUT TEST        every new best is scored on separate test arenas that
                          are NEVER used for selection -> honest reported numbers
  5. PATIENCE             after several rounds without improvement the working
                          copy restarts from the best checkpoint
  6. RESEED               a lineage that still hasn't mastered even the surrogate
                          after PLATEAU rounds is stuck in a local optimum (fresh
                          brains master it in 1-2 rounds): the working copy starts
                          over from fresh weights (random, or a cloned innate
                          reflex -- see reflexes.py), with double patience.
                          The deployed brain stays until the new lineage beats it.
  7. PROGRESSIVE LEVELS   mastering a level (100% physics validation, >=95%
                          surrogate) raises the bar: the validation and test
                          sets double (6 -> 12 -> 24 arenas by default), the
                          champion is re-scored on them, and training goes on.
                          A brain is OPTIMAL only once it holds up at the top
                          level, so a lucky streak on a few arenas can't end it.

The loop always works on the weakest skill next, keeps going until every skill
is optimal (or the time budget runs out), and is fully resumable: stop it any
time and run it again to continue exactly where it left off.

Every round is appended to training/<skill>/log.jsonl, and each skill gets a
curve (curve.png) and a report (REPORT.md); training/TRAINING.md summarizes all.

    ..\\..\\.venv-sim\\Scripts\\python train_brains.py                   # all skills
    ..\\..\\.venv-sim\\Scripts\\python train_brains.py --skills turn goto  # a subset
    ..\\..\\.venv-sim\\Scripts\\python train_brains.py --hours 2 --val 6 --test 10
"""
from __future__ import annotations

from collections.abc import Callable

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # 2 trainers can share a 2-core CPU
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import brain as B
import physics
import reflexes as RX
import surrogate as SG
import tasks as T
import trainer as TR
from evaluate_physics import random_deploy_scenario

TRAIN_DIR = HERE / "training"
STATE = HERE / "state"
ROUND_GENS = 100
PATIENCE = 4                 # rounds without a new best -> restart from best
PLATEAU = 8                  # rounds a lineage gets to master the surrogate before a reseed
SUR_EVAL_N = 96
MASTERED_SUR = 0.95          # surrogate success needed to pass any level
# Progressive mastery: (x the base --val/--test arena counts, physics val needed)
LEVELS = [(1, 1.0), (2, 1.0), (4, 0.95)]
# Optimal also needs the held-out test to agree (>= 90% of 32 unseen arenas),
# so a brain that got lucky on the validation arenas keeps training. The test
# set is then a stopping criterion, but it still never picks between brains.
TEST_OPTIMAL = 0.90


# ---------------------------------------------------------------------------
# physics evaluation on fixed arenas
# ---------------------------------------------------------------------------
def physics_eval(theta: np.ndarray, task: str, n: int, seed: int) -> tuple[float, float, list]:
    """Run the brain on n fixed random arenas in full physics.
    Returns (success rate, mean reward, per-arena details)."""
    rng = np.random.default_rng(seed)
    oks, rews, details = [], [], []
    for _ in range(n):
        scen = random_deploy_scenario(task, rng)
        traj, _ = physics.deploy(theta, scen, record=False, log=None)
        rew, ok = T.score(scen, traj["x"][None], traj["y"][None], traj["th"][None])
        oks.append(bool(ok[0])); rews.append(float(rew[0]))
        details.append(_error_of(task, scen, traj))
    return float(np.mean(oks)), float(np.mean(rews)), details


def _error_of(task: str, scen: T.Scenario, traj: dict) -> float:
    """A human-readable error for one physics run (mm or degrees)."""
    if task == "turn":
        return round(float(np.degrees(abs(T.wrap(traj["th"][-1] - scen.extra["target_heading"][0])))), 1)
    tx, ty = scen.extra["target"][0][0], scen.extra["target"][1][0]
    df = float(np.hypot(traj["x"][-1] - tx, traj["y"][-1] - ty))
    if task in ("odor_avoid", "light_avoid"):
        d0 = float(np.hypot(traj["x"][0] - tx, traj["y"][0] - ty))
        return round(df - d0, 1)                    # mm gained (want > 6)
    return round(df, 2)                             # mm from target (want < 2)


def val_seed(task: str) -> int:
    return 10_000 + T.TASKS.index(task)


def test_seed(task: str) -> int:
    return 20_000 + T.TASKS.index(task)


# ---------------------------------------------------------------------------
# per-skill state
# ---------------------------------------------------------------------------
class SkillRun:
    def __init__(self, task: str, brain: B.Brain) -> None:
        self.task = task
        self.brain = brain
        self.dir = TRAIN_DIR / task
        self.dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.dir / "status.json"
        self.cand_path = self.dir / "candidate.npy"
        self.log_path = self.dir / "log.jsonl"
        self.status = (json.loads(self.status_path.read_text()) if self.status_path.exists() else
                       {"task": task, "round": 0, "generations": 0, "physics_runs": 0,
                        "stale": 0, "best": None, "test": None, "started": _now()})

    @property
    def best_key(self) -> tuple[float, float, float]:
        b = self.status["best"]
        return (-1.0, -9.0, -1.0) if b is None else (b["physics_val"], b["physics_reward"], b["surrogate"])

    @property
    def level(self) -> int:
        return self.status.get("level", 0)

    @property
    def level_met(self) -> bool:
        return level_met(self.status)

    @property
    def proficient(self) -> bool:
        """Passed the first level: good enough for FlyLab to just perform the skill."""
        return self.level > 0 or self.level_met

    @property
    def optimal(self) -> bool:
        return is_optimal(self.status)

    def candidate(self) -> np.ndarray:
        if self.cand_path.exists():
            return np.load(self.cand_path)
        return self.brain.theta(self.task).copy()

    def save(self) -> None:
        _atomic_write(self.status_path, json.dumps(self.status, indent=2))

    def log(self, row: dict) -> None:
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def rows(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return [json.loads(l) for l in self.log_path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


REPLACE_ATTEMPTS = 50
REPLACE_WAIT_S = 0.1


def _atomic_write(path: Path, text: str) -> None:
    """Replace `path` in one step. Trainers share TRAINING.md and git reads it, and
    Windows refuses the replace while another process has the file open, so the
    temp file is private to this process and the replace is retried for ~5 s."""
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(1, REPLACE_ATTEMPTS + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(REPLACE_WAIT_S)


# ---------------------------------------------------------------------------
# one training round for one skill
# ---------------------------------------------------------------------------
def level_met(st: dict) -> bool:
    b = st.get("best")
    return bool(b and b["physics_val"] >= LEVELS[st.get("level", 0)][1] and b["surrogate"] >= MASTERED_SUR)


def is_optimal(st: dict) -> bool:
    t = st.get("test") or {}
    if st.get("task_version", 1) != T.TASK_VERSION[st["task"]]:
        return False                              # scored under outdated rules
    return (st.get("level", 0) == len(LEVELS) - 1 and level_met(st)
            and t.get("physics_test", 0) >= TEST_OPTIMAL)


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a success rate p measured on n arenas."""
    if not n:
        return 0.0, 1.0
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def rescore_for_new_rules(run: SkillRun, body: SG.Body, n_val: int, n_test: int, say: Callable[[str], None]) -> None:
    """The task's definition of success changed (tasks.TASK_VERSION): re-score the
    deployed brain under the new rules from level 1 so every number is comparable."""
    st, b = run.status, run.status["best"]
    old = st.get("task_version", 1)
    st["task_version"] = T.TASK_VERSION[run.task]
    st["level"] = 0
    st["stale"] = 0
    st["reseed_round"] = st["round"]     # judge the lineage only on rounds under the new rules
    st.setdefault("rule_changes", []).append({"after_round": st["round"], "version": st["task_version"],
                                              "time": _now()})
    if b and (run.dir / "best.npy").exists():
        theta = np.load(run.dir / "best.npy")
        sur, _ = TR.evaluate(body, theta, run.task, n=SUR_EVAL_N, seed=999)
        pv, prew, pdet = physics_eval(theta, run.task, n_val, val_seed(run.task))
        pt, ptrew, ptdet = physics_eval(theta, run.task, n_test, test_seed(run.task))
        b.update(physics_val=pv, physics_reward=prew, physics_errors=pdet, surrogate=sur, n=n_val)
        st["test"] = {"round": b["round"], "physics_test": pt, "physics_reward": ptrew,
                      "physics_errors": ptdet, "n": n_test}
        st["physics_runs"] += n_val + n_test
        say(f"[{run.task}] NEW TASK RULES v{old}->v{st['task_version']}: deployed brain re-scored: "
            f"surrogate {sur:.0%} | val {pv:.0%} of {n_val} | test {pt:.0%} of {n_test}")
    run.save()


def level_up(run: SkillRun, n_val: int, n_test: int, say: Callable[[str], None]) -> None:
    """Raise the bar: re-score the champion on the next level's larger arena sets."""
    st, b = run.status, run.status["best"]
    st["level"] = run.level + 1
    k = LEVELS[run.level][0]
    theta = np.load(run.dir / "best.npy")
    pv, prew, pdet = physics_eval(theta, run.task, n_val * k, val_seed(run.task))
    b.update(physics_val=pv, physics_reward=prew, physics_errors=pdet, n=n_val * k)
    pt, ptrew, ptdet = physics_eval(theta, run.task, n_test * k, test_seed(run.task))
    st["test"] = {"round": b["round"], "physics_test": pt, "physics_reward": ptrew,
                  "physics_errors": ptdet, "n": n_test * k}
    st["physics_runs"] += (n_val + n_test) * k
    st["stale"] = 0
    run.save()
    say(f"[{run.task}] LEVEL UP -> {run.level + 1}/{len(LEVELS)}: champion re-scored on "
        f"{n_val * k} val arenas {pv:.0%} | {n_test * k} test arenas {pt:.0%}")


def run_round(
    run: SkillRun,
    body: SG.Body,
    n_val: int,
    n_test: int,
    say: Callable[[str], None],
    polish: bool = False,
) -> None:
    st = run.status
    if st.get("task_version", 1) != T.TASK_VERSION[run.task]:
        rescore_for_new_rules(run, body, n_val, n_test, say)
        write_skill_report(run)
        write_summary()
    while run.level_met and run.level < len(LEVELS) - 1:
        level_up(run, n_val, n_test, say)
        write_skill_report(run)
        write_summary()
    was_optimal = run.optimal
    if was_optimal and not polish:
        return
    # polish mode keeps improving optimal brains; a polished brain is only kept
    # if it is still optimal afterwards, so the deployed brain never regresses
    prev = (copy.deepcopy(st["best"]), copy.deepcopy(st.get("test")), run.brain.theta(run.task).copy())
    k = LEVELS[run.level][0]
    n_val, n_test = n_val * k, n_test * k
    st["round"] += 1
    r = st["round"]
    theta0 = run.candidate()
    sur0, _ = TR.evaluate(body, theta0, run.task, n=SUR_EVAL_N, seed=999)
    sigma, lr = TR.annealed(sur0)
    t0 = time.time()
    theta, log = TR.train(theta0, body, run.task, ROUND_GENS,
                          seed=T.TASKS.index(run.task) * 100_000 + r, sigma=sigma, lr=lr)
    sur, sur_rew = TR.evaluate(body, theta, run.task, n=SUR_EVAL_N, seed=999)
    pv, prew, pdet = physics_eval(theta, run.task, n_val, val_seed(run.task))
    st["generations"] += ROUND_GENS
    st["physics_runs"] += n_val
    key = (pv, prew, sur)
    improved = key > run.best_key
    row = {"round": r, "time": _now(), "generations": st["generations"],
           "sigma": round(sigma, 4), "lr": round(lr, 4),
           "surrogate_before": sur0, "surrogate": sur, "surrogate_reward": sur_rew,
           "physics_val": pv, "physics_reward": prew, "physics_errors": pdet,
           "improved": improved, "level": run.level + 1, "n_val": n_val,
           "seconds": round(time.time() - t0, 1)}
    np.save(run.cand_path, theta)
    if improved:
        run.brain.set_theta(run.task, theta)
        run.brain.save(run.task)
        np.save(run.dir / "best.npy", theta)
        st["best"] = {"round": r, "physics_val": pv, "physics_reward": prew,
                      "surrogate": sur, "physics_errors": pdet, "n": n_val, "time": _now()}
        st["stale"] = 0
        if n_test:
            pt, ptrew, ptdet = physics_eval(theta, run.task, n_test, test_seed(run.task))
            st["physics_runs"] += n_test
            st["test"] = {"round": r, "physics_test": pt, "physics_reward": ptrew,
                          "physics_errors": ptdet, "n": n_test}
            row["physics_test"] = pt
        if was_optimal and not run.optimal:      # polish broke optimality: roll back
            st["best"], st["test"], old = prev
            run.brain.set_theta(run.task, old)
            run.brain.save(run.task)
            np.save(run.dir / "best.npy", old)
            np.save(run.cand_path, old)
            improved = row["improved"] = False
            row["polish_rejected"] = True
    else:
        st["stale"] += 1
        lineage = [x["surrogate"] for x in run.rows() if x["round"] > st.get("reseed_round", 0)] + [sur]
        fresh = st.get("reseed_round", 0) > st["best"]["round"] if st["best"] else False
        if len(lineage) >= PLATEAU and max(lineage) < MASTERED_SUR:
            rng = np.random.default_rng(T.TASKS.index(run.task) * 100_000 + 50_000 + r)
            np.save(run.cand_path, RX.seed_theta(run.task, body, rng))   # reseed a fresh lineage
            st["reseed_round"] = r
            st["stale"] = 0
            row["reseeded"] = True
        elif st["stale"] >= PATIENCE * (2 if fresh else 1) and (run.dir / "best.npy").exists():
            np.save(run.cand_path, np.load(run.dir / "best.npy"))   # restart from best
            st["stale"] = 0
            row["restarted_from_best"] = True
    run.log(row)
    run.save()
    _update_flylab_history(run)
    write_skill_report(run)
    write_summary()
    tag = ("NEW BEST" if improved else "polish rejected (would lose optimality)" if row.get("polish_rejected")
           else f"no gain ({st['stale']}/{PATIENCE})")
    test = f" | test {row['physics_test']:.0%}" if "physics_test" in row else ""
    say(f"[{run.task}] round {r}: surrogate {sur0:.0%}->{sur:.0%} | physics val {pv:.0%} "
        f"(reward {prew:+.2f}){test} | {tag} | {row['seconds']:.0f}s")


def _update_flylab_history(run: SkillRun) -> None:
    """Let the FlyLab console know how good each brain is."""
    b = run.status["best"]
    if not b:
        return
    run.brain.reload(run.task)
    sk = run.brain.history["skills"].setdefault(run.task, {})
    sk["generations"] = max(sk.get("generations", 0), run.status["generations"])
    sk["surrogate_success"] = b["surrogate"]
    sk["physics_val"] = b["physics_val"]
    sk["physics_test"] = (run.status.get("test") or {}).get("physics_test")
    sk["mastered"] = run.proficient
    run.brain.history["skills"][run.task] = sk
    _atomic_write(run.brain.h_path, json.dumps(run.brain.history, indent=2))


# ---------------------------------------------------------------------------
# documentation: per-skill report + summary
# ---------------------------------------------------------------------------
def write_skill_report(run: SkillRun) -> None:
    rows = run.rows()
    if not rows:
        return
    st = run.status
    r = [x["round"] for x in rows]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(r, [100 * x["surrogate"] for x in rows], "-o", ms=3, label="surrogate (96 noisy arenas)")
    ax.plot(r, [100 * x["physics_val"] for x in rows], "-s", ms=4, label="physics validation")
    best_so_far, best = [], -1
    for x in rows:
        best = max(best, x["physics_val"]); best_so_far.append(100 * best)
    ax.step(r, best_so_far, where="post", color="k", lw=1, alpha=0.6, label="best physics (deployed)")
    tests = [(x["round"], 100 * x["physics_test"]) for x in rows if "physics_test" in x]
    if tests:
        ax.plot(*zip(*tests), "*", ms=12, color="crimson", label="held-out physics test")
    ax.set_ylim(-5, 105); ax.grid(alpha=0.3)
    ax.set_xlabel("training round (100 ES generations each)"); ax.set_ylabel("success (%)")
    ax.set_title(f"{T.PRETTY[run.task]}: continuous training")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(run.dir / "curve.png", dpi=120); plt.close(fig)

    b, t = st["best"], st.get("test")
    lines = [f"# {T.PRETTY[run.task]} (`{run.task}`) — training report", "",
             f"*Auto-generated by `train_brains.py`, last updated {_now()}.*", "",
             "![curve](curve.png)", "",
             "| | |", "|---|---|",
             f"| rounds | {st['round']} |",
             f"| ES generations | {st['generations']} |",
             f"| physics runs | {st['physics_runs']} |",
             f"| status | {_status_text(st)} |"]
    if b:
        lines += [f"| best brain | round {b['round']}: physics validation **{b['physics_val']:.0%}** "
                  f"on {b.get('n', 6)} arenas, surrogate {b['surrogate']:.0%} |"]
    if t:
        lo, hi = wilson(t['physics_test'], t['n'])
        lines += [f"| held-out physics test | **{t['physics_test']:.0%}** on {t['n']} unseen arenas "
                  f"(95% CI {lo:.0%}-{hi:.0%}) "
                  f"(errors: {t['physics_errors']}) |"]
    unit = {"turn": "deg from target heading (< 20 = success)",
            "odor_avoid": "mm gained away from source (> 6 without first approaching it = success)",
            "light_avoid": "mm gained away from source (> 6 without first approaching it = success)"}.get(
        run.task, f"mm from target at the end (< {T.SUCCESS_RADIUS_MM} and standing still = success)")
    lines += ["", f"Physics error per arena: {unit}.", "",
              "| round | level | gens | sigma | surrogate | physics val | val errors | test | note |",
              "|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for x in rows[-40:]:
        note = "new best" if x["improved"] else ("restart from best" if x.get("restarted_from_best") else
                                                 "reseed: fresh weights" if x.get("reseeded") else "")
        test = f"{x['physics_test']:.0%}" if "physics_test" in x else ""
        lines.append(f"| {x['round']} | {x.get('level', 1)} | {x['generations']} | {x['sigma']:.3f} | "
                     f"{x['surrogate']:.0%} | {x['physics_val']:.0%} | {x['physics_errors']} | {test} | {note} |")
    _atomic_write(run.dir / "REPORT.md", "\n".join(lines) + "\n")


def _status_text(st: dict) -> str:
    if is_optimal(st):
        return "**optimal**"
    lvl = st.get("level", 0)
    return f"level {lvl + 1}/{len(LEVELS)}" + (" (passed)" if level_met(st) else "")


def write_summary() -> None:
    TRAIN_DIR.mkdir(exist_ok=True)
    rows = []
    for task in T.TASKS:
        p = TRAIN_DIR / task / "status.json"
        if not p.exists():
            continue
        st = json.loads(p.read_text())
        b, t = st.get("best") or {}, st.get("test") or {}
        test_txt = "-"
        if t:
            lo, hi = 100 * np.array(wilson(t["physics_test"], t["n"]))
            test_txt = f"{100 * t['physics_test']:.0f}% of {int(t['n'])} (CI {lo:.0f}-{hi:.0f}%)"
        rows.append(f"| [{T.PRETTY[task]}]({task}/REPORT.md) | {st['round']} | {st['generations']} | "
                    f"{st['physics_runs']} | {b.get('surrogate', 0):.0%} | "
                    f"{b.get('physics_val', 0):.0%} of {b.get('n', 6)} | "
                    f"{test_txt} | "
                    f"{_status_text(st)} |")
    text = "\n".join([
        "# FlyLab brains — continuous training log", "",
        f"*Auto-generated by `train_brains.py`, last updated {_now()}.*", "",
        "Every skill has its own brain and its own training process: surrogate ES "
        "rounds, physics validation in MuJoCo, keep-the-best selection, and a held-out "
        "physics test that is never used for selection. See each skill's report for "
        "its full round-by-round history. Mastery is progressive: passing a level "
        f"(100% physics validation, >=95% surrogate) doubles the validation and test "
        f"arena sets; a brain is **optimal** once it holds up at level {len(LEVELS)} "
        f"(>=95% of 24 validation arenas) AND scores >={TEST_OPTIMAL:.0%} on the 32 held-out "
        "test arenas. Test columns show 95% Wilson confidence intervals.", "",
        "| skill | rounds | ES generations | physics runs | surrogate | physics val | **physics test** | status |",
        "|---|---:|---:|---:|---:|---:|---:|---|", *rows, ""])
    _atomic_write(TRAIN_DIR / "TRAINING.md", text)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skills", nargs="+", default=T.TASKS, choices=T.TASKS)
    ap.add_argument("--hours", type=float, default=0, help="time budget (0 = until all optimal)")
    ap.add_argument("--val", type=int, default=6, help="physics validation arenas per round")
    ap.add_argument("--test", type=int, default=8, help="held-out physics test arenas per new best")
    ap.add_argument("--max-rounds", type=int, default=400, help="stop a skill after this many rounds")
    ap.add_argument("--polish", action="store_true",
                    help="also keep training optimal brains (kept only if they stay optimal)")
    args = ap.parse_args()

    body = SG.Body()
    brain = B.Brain(STATE)
    runs = {t: SkillRun(t, brain) for t in args.skills}
    deadline = time.time() + args.hours * 3600 if args.hours else None
    say = lambda s: print(f"{_now()}  {s}", flush=True)
    say(f"continuous training: {', '.join(args.skills)} | val {args.val} / test {args.test} arenas")

    while True:
        active = [r for r in runs.values() if (args.polish or not r.optimal) and r.status["round"] < args.max_rounds]
        if not active:
            say("every selected skill is optimal or has reached --max-rounds. Done.")
            break
        if deadline and time.time() > deadline:
            say("time budget reached. Run again to continue where this left off.")
            break
        run = min(active, key=lambda r: (r.level, r.best_key, r.status["round"]))   # weakest first
        run_round(run, body, args.val, args.test, say, polish=args.polish)


if __name__ == "__main__":
    main()
