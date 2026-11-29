"""
Mission 08 — Part 2: Communications & Protocol Officer
Reflexion Verbal Reinforcement Learning & Traceback Surgery Loop

Starship Operational Unit: USSE Noosphere Bridge Crew
Squadron: Squadron Turing (Alpha-1)
Sector: SEC-08-CYG (Cygnus X-1 & Veil Nebula, 7,300 ly)
Subsystem 08: Grounded Unit-Test Oracle Repair & Bounded Sliding Episodic Buffer (Omega=3)
"""

from __future__ import annotations

import traceback
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple


# ==============================================================================
# SECTION 1: STRUCTURED TRACEBACK PARSER & DETERMINISTIC ORACLE
# ==============================================================================

@dataclass(frozen=True)
class DiagnosticTuple:
    """
    Compact structured diagnostic tuple D(c_k) = (file, line, exc_type, message)
    distilled from raw Python stack traces to maximize reflection signal-to-noise.
    """
    file: str
    line: int
    exc_type: str
    message: str

    def to_prompt_str(self) -> str:
        return f"({self.file}, line {self.line}, {self.exc_type}: {self.message})"


class TracebackParser:
    """
    Extracts structured (file, line, exc_type, message) tuples from raw Python
    exceptions or formatted traceback strings, isolating the innermost user frame.
    """

    @staticmethod
    def parse_exception(exc: BaseException, target_filename: str = "<candidate_patch>") -> DiagnosticTuple:
        tb_entries = traceback.extract_tb(exc.__traceback__)
        chosen_frame = tb_entries[-1] if tb_entries else None

        # Prefer innermost frame matching candidate patch file
        for frame in reversed(tb_entries):
            if frame.filename == target_filename:
                chosen_frame = frame
                break

        file_name = chosen_frame.filename if chosen_frame else target_filename
        line_no = int(chosen_frame.lineno) if (chosen_frame and chosen_frame.lineno) else 0
        exc_type = type(exc).__name__
        msg = str(exc).strip() or exc_type
        return DiagnosticTuple(file=file_name, line=line_no, exc_type=exc_type, message=msg)


class UnitTestEvaluator:
    """
    External Deterministic Oracle M_e(tau_k) -> (passed, score, DiagnosticTuple).
    Executes candidate telemetry code against an authoritative unit-test suite.
    """

    def __init__(self, test_suite: Callable[[Dict[str, object]], None]):
        self.test_suite = test_suite

    def evaluate(self, candidate_code: str) -> Tuple[bool, float, Optional[DiagnosticTuple]]:
        namespace: Dict[str, object] = {}
        try:
            compiled = compile(candidate_code, "<candidate_patch>", "exec")
            exec(compiled, {"__builtins__": __builtins__}, namespace)
            self.test_suite(namespace)
            return True, 1.0, None
        except BaseException as exc:
            diag = TracebackParser.parse_exception(exc, target_filename="<candidate_patch>")
            return False, 0.0, diag


# ==============================================================================
# SECTION 2: REFLEXION MODULES (ACTOR, SELF-REFLECTION, OMEGA=3 BUFFER)
# ==============================================================================

class SelfReflection:
    """
    Self-Reflection model M_sr(tau_k, r_k) -> rho_k.
    Translates structured oracle failure diagnostics into actionable verbal
    semantic gradients stored in the bounded episodic buffer.
    """

    @staticmethod
    def reflect(trial_idx: int, candidate_code: str, diag: DiagnosticTuple) -> str:
        if diag.exc_type == "ZeroDivisionError":
            return (
                f"[Trial {trial_idx}] ZeroDivisionError at line {diag.line}: "
                "Guard denominator against zero/empty packet lists before dividing."
            )
        if diag.exc_type == "KeyError":
            return (
                f"[Trial {trial_idx}] KeyError ({diag.message}) at line {diag.line}: "
                "Use safe dict `.get()` with default fallback for missing corona telemetry keys."
            )
        if diag.exc_type == "AssertionError":
            return (
                f"[Trial {trial_idx}] AssertionError at line {diag.line} ({diag.message}): "
                "Verify Schwarzschild/flux scaling factor and bit-flip parity filtering."
            )
        return (
            f"[Trial {trial_idx}] {diag.exc_type} at line {diag.line}: {diag.message}. "
            "Fix logic directly at indicated line."
        )


@dataclass
class ReflexionRunResult:
    """Complete telemetry record for a grounded Reflexion repair session."""
    solved: bool
    trials_used: int
    final_code: str
    episodic_memory_snapshot: List[str]
    diagnostic_history: List[DiagnosticTuple]


class ReflexionSurgeon:
    """
    Grounded Verbal Reinforcement Learning Loop (Shinn et al., 2023):
      - Actor M_a(q, M_ep): synthesizes/repairs code conditioned on sliding reflections.
      - Evaluator M_e: deterministic unit-test oracle + TracebackParser.
      - Self-Reflection M_sr: emits verbal critique rho_k.
      - Episodic Buffer M_ep: bounded sliding deque(maxlen=omega_cap), default Omega=3.
    """

    def __init__(
        self,
        actor_fn: Callable[[str, str, List[str]], str],
        evaluator: UnitTestEvaluator,
        reflector: SelfReflection,
        omega_cap: int = 3,
        max_trials: int = 5
    ):
        if omega_cap < 1:
            raise ValueError("omega_cap must be >= 1.")
        self.actor_fn = actor_fn
        self.evaluator = evaluator
        self.reflector = reflector
        self.omega_cap = omega_cap
        self.max_trials = max_trials
        # Bounded sliding episodic buffer: M_ep^(k+1) = Tail_Omega(M_ep^(k) U {rho_k})
        self.episodic_buffer: Deque[str] = deque(maxlen=omega_cap)

    def repair(self, task_spec: str, initial_buggy_code: str) -> ReflexionRunResult:
        current_code = initial_buggy_code
        diagnostics: List[DiagnosticTuple] = []

        for trial in range(1, self.max_trials + 1):
            if trial > 1:
                current_code = self.actor_fn(task_spec, current_code, list(self.episodic_buffer))

            passed, _reward, diag = self.evaluator.evaluate(current_code)
            if passed:
                return ReflexionRunResult(
                    solved=True,
                    trials_used=trial,
                    final_code=current_code,
                    episodic_memory_snapshot=list(self.episodic_buffer),
                    diagnostic_history=diagnostics
                )

            assert diag is not None
            diagnostics.append(diag)
            rho_k = self.reflector.reflect(trial, current_code, diag)
            self.episodic_buffer.append(rho_k)

        return ReflexionRunResult(
            solved=False,
            trials_used=self.max_trials,
            final_code=current_code,
            episodic_memory_snapshot=list(self.episodic_buffer),
            diagnostic_history=diagnostics
        )


# ==============================================================================
# SECTION 3: GROUNDED REFLEXION VS. UNGROUNDED INTRINSIC CRITIQUE BENCHMARK
# ==============================================================================

def run_ungrounded_intrinsic_self_correction(
    initial_code: str,
    evaluator: UnitTestEvaluator,
    rounds: int = 3
) -> Tuple[bool, int]:
    """
    Simulates Huang et al. (2023/2024) ungrounded intrinsic self-correction
    ("Are you sure? Please critique and revise without running tests").
    Without external oracle feedback, sycophantic self-doubt frequently
    hallucinates unnecessary edits or fails to pinpoint runtime bugs.
    """
    code = initial_code
    for _ in range(rounds):
        # Ungrounded model guesses blindly without traceback localization
        if "sum(valid)" in code and "len(valid)" in code:
            # Sycophantic drift: breaks working guard due to ungrounded second-guessing
            code = code.replace("len(valid) if valid else 1", "len(valid)")
        else:
            # Blind cosmetic change that leaves real bugs unfixed
            code = code + "\n# Intrinsic critique: added comment, assumed logic looks plausible"
    passed, _, _ = evaluator.evaluate(code)
    return passed, rounds


if __name__ == "__main__":
    print("=" * 90)
    print("USSE NOOSPHERE • AURA SUBSYSTEM 08: REFLEXION TRACEBACK SURGEON (OMEGA = 3)")
    print("Sector: SEC-08-CYG (Cygnus X-1 & Veil Nebula) • Squadron Turing (Alpha-1)")
    print("Protocol Officer Directive: Grounded Oracle Repair vs. Intrinsic Self-Correction")
    print("=" * 90)

    # Buggy Cygnus X-1 telemetry parser with 3 sequential defects:
    #   Bug 1: KeyError when 'ecc_ok' flag is omitted in corrupted corona frames
    #   Bug 2: ZeroDivisionError when all frames are corrupted (valid list empty)
    #   Bug 3: AssertionError due to wrong bit-flip flux multiplier (10.0 instead of 1e-5)
    BUGGY_TELEMETRY_CODE = """\
def parse_cygnus_frames(frames):
    valid = [f["flux"] for f in frames if f["ecc_ok"]]
    mean_flux = sum(valid) / len(valid)
    return round(mean_flux * 10.0, 6)
"""

    def cygnus_unit_tests(ns: Dict[str, object]) -> None:
        fn = ns["parse_cygnus_frames"]
        assert callable(fn)
        # Test 1: Missing 'ecc_ok' key should default to False
        sample = [{"flux": 2.0, "ecc_ok": True}, {"flux": 99.0}]
        res1 = fn(sample)
        assert res1 == round(2.0 * 1e-5, 6), f"Expected {round(2.0 * 1e-5, 6)}, got {res1}"
        # Test 2: All frames corrupted -> safe 0.0 return (no ZeroDivisionError)
        assert fn([{"flux": 5.0, "ecc_ok": False}]) == 0.0

    oracle = UnitTestEvaluator(cygnus_unit_tests)

    def adaptive_actor(task: str, prev_code: str, reflections: List[str]) -> str:
        latest = reflections[-1] if reflections else ""
        code = prev_code
        if "KeyError" in latest:
            code = code.replace('f["ecc_ok"]', 'f.get("ecc_ok", False)')
        elif "ZeroDivisionError" in latest:
            code = code.replace("len(valid)", "(len(valid) if valid else 1)")
        elif "AssertionError" in latest:
            code = code.replace("10.0", "1e-5")
        return code

    surgeon = ReflexionSurgeon(
        actor_fn=adaptive_actor,
        evaluator=oracle,
        reflector=SelfReflection(),
        omega_cap=3,
        max_trials=5
    )

    # 1. Execute Grounded Reflexion Repair
    print("\n[TEST 1] Executing Oracle-Grounded Reflexion Traceback Surgery...")
    res = surgeon.repair("Repair Cygnus X-1 telemetry parser", BUGGY_TELEMETRY_CODE)
    assert res.solved is True
    assert res.trials_used == 4
    assert len(res.episodic_memory_snapshot) == 3  # Bounded at Omega = 3

    print(f"[✓] Patch Verified in {res.trials_used} trials! Bounded Buffer Size: {len(res.episodic_memory_snapshot)}/{surgeon.omega_cap}")
    print("\nStructured Traceback Diagnostics Extracted:")
    for idx, d in enumerate(res.diagnostic_history, 1):
        print(f"  Trial {idx} -> {d.to_prompt_str()}")

    print("\nSliding Episodic Reflection Buffer (Omega = 3):")
    for r_str in res.episodic_memory_snapshot:
        print(f"  • {r_str}")

    # 2. Verify Sliding Window Eviction Beyond Omega = 3
    print("\n[TEST 2] Verifying Sliding Buffer Cap (maxlen = 3) Under Extended Reflections...")
    surgeon.episodic_buffer.append("[Trial 99] Synthetic overflow critique test")
    assert len(surgeon.episodic_buffer) == 3
    assert "[Trial 1]" not in surgeon.episodic_buffer[0]
    print(f"[✓] Oldest reflection evicted cleanly; buffer strictly capped at Omega = {len(surgeon.episodic_buffer)}.")

    # 3. Contrast Grounded Reflexion vs. Ungrounded Intrinsic Self-Correction
    print("\n[TEST 3] Contrasting Grounded Reflexion vs. Ungrounded Intrinsic Self-Correction...")
    ungrounded_ok, rounds_run = run_ungrounded_intrinsic_self_correction(BUGGY_TELEMETRY_CODE, oracle, rounds=3)
    assert ungrounded_ok is False
    print(f"  ├─ Grounded Unit-Test Reflexion:        SOLVED = {res.solved} (Trials = {res.trials_used})")
    print(f"  └─ Ungrounded Intrinsic Self-Critique:  SOLVED = {ungrounded_ok} (Rounds = {rounds_run}, no oracle signal)")

    print("\n" + "=" * 90)
    print("[SUCCESS] Protocol Officer Deliverable Validated: reflexion_surgeon.py")
    print("=" * 90)
