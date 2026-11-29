"""
Mission 08 — Part 1: Systems Architect (Lead Engineer)
ReWOO Decoupled Planner-Worker-Solver DAG Engine & Token Complexity Profiler

Starship Operational Unit: USSE Noosphere Bridge Crew
Squadron: Squadron Turing (Alpha-1)
Sector: SEC-08-CYG (Cygnus X-1 & Veil Nebula, 7,300 ly; 21.2 M_sun Black Hole)
Subsystem 08: Symbolic Variable-Substitution (#E1..#EK) & Dynamic Re-Plan Harness
"""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple


# ==============================================================================
# SECTION 1: COMPLEXITY FORMULATIONS (INTERLEAVED ReAct VS. DECOUPLED ReWOO)
# ==============================================================================

def compute_react_cumulative_tokens(
    num_steps_k: int,
    base_prompt_tokens_l0: int,
    avg_step_tokens: int
) -> int:
    """
    Computes exact cumulative input token complexity for step-by-step ReAct:
        C_ReAct(K) = sum_{t=1..K} (L_0 + (t - 1) * L_step)
                   = K * L_0 + (K * (K - 1) / 2) * L_step
    Every step t re-encodes the entire accumulated trajectory prefix tau_{t-1}.
    """
    if num_steps_k < 1:
        raise ValueError("num_steps_k must be >= 1.")
    return (num_steps_k * base_prompt_tokens_l0) + (
        (num_steps_k * (num_steps_k - 1)) // 2
    ) * avg_step_tokens


def compute_rewoo_cumulative_tokens(
    num_steps_k: int,
    base_prompt_tokens_l0: int,
    planner_output_tokens: int,
    avg_evidence_tokens: int
) -> int:
    """
    Computes cumulative input token complexity for decoupled ReWOO (2 LLM calls):
      - Call 1 (Planner M_plan): L_0 input tokens
      - Worker Execution:        0 LLM tokens (deterministic topological DAG)
      - Call 2 (Solver M_solve): L_0 + planner_output_tokens + K * avg_evidence_tokens
    Yields O(L_0 + K * L_step) linear scaling instead of O(K^2).
    """
    if num_steps_k < 1:
        raise ValueError("num_steps_k must be >= 1.")
    planner_in = base_prompt_tokens_l0
    solver_in = base_prompt_tokens_l0 + planner_output_tokens + (num_steps_k * avg_evidence_tokens)
    return planner_in + solver_in


# ==============================================================================
# SECTION 2: SYMBOLIC PLAN STEP & TOPOLOGICAL ReWOO ENGINE
# ==============================================================================

VAR_PATTERN = re.compile(r"#E\d+")


@dataclass
class PlanStep:
    """
    Single symbolic node in a ReWOO execution graph P = {(p_1, e_1), ..., (p_K, e_K)}.
    `arg_template` may reference upstream evidence placeholders such as '#E1' or '#E2'.
    """
    var_name: str
    thought: str
    tool_name: str
    arg_template: str
    dependencies: Set[str] = field(init=False)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"#E\d+", self.var_name):
            raise ValueError(f"Invalid variable identifier '{self.var_name}'. Expected '#E<int>'.")
        # Extract upstream #E placeholders referenced inside the tool argument template
        refs = set(VAR_PATTERN.findall(self.arg_template))
        if self.var_name in refs:
            raise ValueError(f"Self-referential dependency detected in {self.var_name}.")
        self.dependencies = refs


@dataclass
class ReWOOExecutionReport:
    """Telemetry record capturing DAG resolution, re-planning interrupts, and token savings."""
    query: str
    success: bool
    replanned: bool
    replan_reason: Optional[str]
    execution_order: List[str]
    evidence_store: Dict[str, str]
    final_synthesis: str
    llm_calls_used: int
    rewoo_input_tokens: int
    react_equivalent_tokens: int
    token_savings_pct: float
    elapsed_ms: float


class ReWOOEngine:
    """
    Decoupled Planner-Worker-Solver Engine with Dynamic Re-Planning Interrupts.

    Architecture:
      1. Planner M_plan(q): emits symbolic DAG steps with #E1..#EK placeholders.
      2. Deterministic Worker: topologically sorts #E dependencies, substitutes
         resolved evidence strings, and executes tools with 0 LLM overhead.
      3. Dynamic Re-Plan Interrupt: if any tool emits an error status (e.g.,
         'ERR_CORONA_SPIKE'), execution halts immediately and triggers a
         fallback re-plan hook with the observed fault context.
      4. Solver M_solve(q, P, E): synthesizes the final response in a single pass.
    """

    def __init__(
        self,
        planner_fn: Callable[[str, Optional[str]], List[PlanStep]],
        tools: Dict[str, Callable[[str], str]],
        solver_fn: Callable[[str, List[PlanStep], Dict[str, str]], str],
        base_prompt_tokens: int = 1200,
        avg_step_tokens: int = 420
    ):
        self.planner_fn = planner_fn
        self.tools = tools
        self.solver_fn = solver_fn
        self.base_prompt_tokens = base_prompt_tokens
        self.avg_step_tokens = avg_step_tokens

    @staticmethod
    def topological_sort(steps: List[PlanStep]) -> List[PlanStep]:
        """
        Topologically orders PlanSteps via Kahn's algorithm so every '#Ek'
        producer executes strictly before any consumer step referencing '#Ek'.
        """
        step_map: Dict[str, PlanStep] = {}
        for s in steps:
            if s.var_name in step_map:
                raise ValueError(f"Duplicate variable assignment '{s.var_name}' in plan.")
            step_map[s.var_name] = s

        in_degree: Dict[str, int] = {s.var_name: 0 for s in steps}
        adj: Dict[str, List[str]] = defaultdict(list)

        for s in steps:
            for dep in s.dependencies:
                if dep not in step_map:
                    raise ValueError(f"Unresolved symbolic reference '{dep}' in step {s.var_name}.")
                adj[dep].append(s.var_name)
                in_degree[s.var_name] += 1

        queue: deque[str] = deque([s.var_name for s in steps if in_degree[s.var_name] == 0])
        ordered: List[PlanStep] = []

        while queue:
            curr_var = queue.popleft()
            ordered.append(step_map[curr_var])
            for neighbor in adj[curr_var]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(ordered) != len(steps):
            raise ValueError("Cyclic dependency detected in ReWOO symbolic DAG.")
        return ordered

    @staticmethod
    def substitute_variables(template: str, evidence: Dict[str, str]) -> str:
        """Replaces all '#Ek' placeholders in `template` with resolved tool outputs."""
        def _repl(match: re.Match[str]) -> str:
            key = match.group(0)
            if key not in evidence:
                raise KeyError(f"Missing evidence binding for {key}.")
            return str(evidence[key])

        return VAR_PATTERN.sub(_repl, template)

    def _run_worker_dag(
        self,
        ordered_steps: List[PlanStep]
    ) -> Tuple[bool, Dict[str, str], List[str], Optional[str]]:
        """
        Executes a topologically ordered DAG using 0 LLM tokens.
        Aborts and returns an error signal if any tool outputs 'ERR_*'.
        """
        evidence: Dict[str, str] = {}
        exec_order: List[str] = []

        for step in ordered_steps:
            if step.tool_name not in self.tools:
                return False, evidence, exec_order, f"ERR_UNKNOWN_TOOL:{step.tool_name}"

            resolved_arg = self.substitute_variables(step.arg_template, evidence)
            raw_output = str(self.tools[step.tool_name](resolved_arg))

            if raw_output.startswith("ERR_"):
                return (
                    False,
                    evidence,
                    exec_order,
                    f"Tool '{step.tool_name}' failed at {step.var_name} with {raw_output}"
                )

            evidence[step.var_name] = raw_output
            exec_order.append(f"{step.var_name}={step.tool_name}({resolved_arg})")

        return True, evidence, exec_order, None

    def execute(self, query: str, max_replans: int = 1) -> ReWOOExecutionReport:
        """
        Executes full Planner -> Worker -> Solver pipeline with conditional
        Dynamic Re-Planning Interrupt on runtime sensor/schema anomalies.
        """
        t0 = time.perf_counter()
        llm_calls = 0
        replanned = False
        replan_reason: Optional[str] = None
        fault_context: Optional[str] = None
        total_plan_tokens = 0

        ordered_steps: List[PlanStep] = []
        evidence: Dict[str, str] = {}
        exec_order: List[str] = []

        for attempt in range(max_replans + 1):
            # LLM Call: Planner M_plan(q, fault_context)
            llm_calls += 1
            raw_plan = self.planner_fn(query, fault_context)
            ordered_steps = self.topological_sort(raw_plan)
            total_plan_tokens += sum(
                len(s.thought.split()) + len(s.arg_template.split()) + 12
                for s in ordered_steps
            )

            ok, evidence, exec_order, err_msg = self._run_worker_dag(ordered_steps)
            if ok:
                break

            # Dynamic Re-Planning Interrupt triggered
            replan_reason = err_msg
            if attempt < max_replans:
                replanned = True
                fault_context = err_msg
            else:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                k_steps = max(1, len(ordered_steps))
                react_toks = compute_react_cumulative_tokens(
                    k_steps, self.base_prompt_tokens, self.avg_step_tokens
                )
                rewoo_toks = self.base_prompt_tokens * llm_calls + total_plan_tokens
                savings = ((react_toks - rewoo_toks) / react_toks) * 100.0
                return ReWOOExecutionReport(
                    query=query,
                    success=False,
                    replanned=replanned,
                    replan_reason=replan_reason,
                    execution_order=exec_order,
                    evidence_store=evidence,
                    final_synthesis=f"ABORTED: {replan_reason}",
                    llm_calls_used=llm_calls,
                    rewoo_input_tokens=rewoo_toks,
                    react_equivalent_tokens=react_toks,
                    token_savings_pct=savings,
                    elapsed_ms=elapsed_ms
                )

        # Final LLM Call: Solver M_solve(q, P, E)
        llm_calls += 1
        final_answer = self.solver_fn(query, ordered_steps, evidence)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        k_steps = len(ordered_steps)
        evidence_tokens = sum(max(20, len(v.split()) * 4) for v in evidence.values())
        rewoo_input_tokens = (
            (self.base_prompt_tokens * (2 if replanned else 1))  # Planner call(s)
            + self.base_prompt_tokens + total_plan_tokens + evidence_tokens  # Solver call
        )
        react_equiv_tokens = compute_react_cumulative_tokens(
            k_steps, self.base_prompt_tokens, self.avg_step_tokens
        )
        savings_pct = ((react_equiv_tokens - rewoo_input_tokens) / react_equiv_tokens) * 100.0

        return ReWOOExecutionReport(
            query=query,
            success=True,
            replanned=replanned,
            replan_reason=replan_reason,
            execution_order=exec_order,
            evidence_store=evidence,
            final_synthesis=final_answer,
            llm_calls_used=llm_calls,
            rewoo_input_tokens=rewoo_input_tokens,
            react_equivalent_tokens=react_equiv_tokens,
            token_savings_pct=savings_pct,
            elapsed_ms=elapsed_ms
        )


# ==============================================================================
# SECTION 3: CYGNUS X-1 TELEMETRY PIPELINE & VERIFICATION SUITE
# ==============================================================================

def build_cygnus_diagnostic_harness(simulate_corona_spike: bool = False) -> ReWOOEngine:
    """
    Constructs a 5-step Cygnus X-1 accretion corona diagnostic pipeline
    demonstrating out-of-order topological resolution (#E1..#E5) and
    conditional fallback re-planning on ERR_CORONA_SPIKE.
    """
    spike_state = {"triggered": simulate_corona_spike}

    def tool_xray_flux(band: str) -> str:
        if "UNSHIELDED" in band and spike_state["triggered"]:
            spike_state["triggered"] = False
            return "ERR_CORONA_SPIKE: Hard X-ray flare saturated unshielded detector"
        return "flux=4.82e-8_erg/cm2/s"

    def tool_orbital_ ephemeris(sector: str) -> str:
        return "mass=21.2_Msun,dist=7300_ly,r_isco=187.4_km"

    def tool_compton_model(params: str) -> str:
        return f"kT_e=68.5_keV[{params}]"

    def tool_bitflip_rate(metrics: str) -> str:
        return f"seu_rate=1.4e-5_flips/s[{metrics}]"

    def tool_shield_bias(rate_info: str) -> str:
        return f"recommended_ecc=ReedSolomon(255,223)|{rate_info}"

    tools = {
        "xray_flux": tool_xray_flux,
        "orbital_ephemeris": tool_orbital_ephemeris,
        "compton_model": tool_compton_model,
        "bitflip_rate": tool_bitflip_rate,
        "shield_bias": tool_shield_bias,
    }

    def planner(query: str, fault_ctx: Optional[str]) -> List[PlanStep]:
        sensor_mode = "SHIELDED_ATTENUATED" if fault_ctx else "UNSHIELDED_HIGH_GAIN"
        # Intentionally place #E3 before #E1/#E2 in raw list to test topological sort
        return [
            PlanStep(
                var_name="#E3",
                thought="Compute Comptonization electron temperature from X-ray flux and ephemeris.",
                tool_name="compton_model",
                arg_template="#E1;#E2"
            ),
            PlanStep(
                var_name="#E1",
                thought="Measure hard X-ray flux from Cygnus X-1 corona.",
                tool_name="xray_flux",
                arg_template=sensor_mode
            ),
            PlanStep(
                var_name="#E2",
                thought="Retrieve Cygnus X-1 black hole mass and ISCO radius.",
                tool_name="orbital_ephemeris",
                arg_template="SEC-08-CYG"
            ),
            PlanStep(
                var_name="#E4",
                thought="Estimate radiation-induced SRAM bit-flip rate.",
                tool_name="bitflip_rate",
                arg_template="#E3"
            ),
            PlanStep(
                var_name="#E5",
                thought="Select error-correcting code margin for working memory.",
                tool_name="shield_bias",
                arg_template="#E4"
            ),
        ]

    def solver(query: str, plan: List[PlanStep], evidence: Dict[str, str]) -> str:
        return (
            f"Cygnus X-1 Diagnostic Synthesis ({len(plan)} DAG nodes): "
            f"Flux={evidence['#E1']} | Ephemeris={evidence['#E2']} | "
            f"ECC Directive={evidence['#E5']}"
        )

    return ReWOOEngine(
        planner_fn=planner,
        tools=tools,
        solver_fn=solver,
        base_prompt_tokens=1600,
        avg_step_tokens=550
    )


if __name__ == "__main__":
    print("=" * 88)
    print("USSE NOOSPHERE • AURA SUBSYSTEM 08: ReWOO DECOUPLED DAG ENGINE & TOKEN PROFILER")
    print("Sector: SEC-08-CYG (Cygnus X-1, 7,300 ly; 21.2 M_sun) • Squadron Turing (Alpha-1)")
    print("Systems Architect Directive: Topological #E Substitution & Dynamic Re-Plan Hook")
    print("=" * 88)

    # 1. Token Complexity Scaling Benchmark (K = 2, 4, 6, 8)
    print("\n[TEST 1] Input Token Scaling Benchmark (ReAct O(K^2) vs. ReWOO O(K))...")
    print("-" * 88)
    print(f"{'Steps K':<8} | {'ReAct Tokens':<14} | {'ReWOO Tokens':<14} | {'Tokens Saved':<14} | {'Reduction %'}")
    print("-" * 88)
    for k in [2, 4, 6, 8]:
        c_react = compute_react_cumulative_tokens(k, base_prompt_tokens_l0=1600, avg_step_tokens=550)
        c_rewoo = compute_rewoo_cumulative_tokens(k, base_prompt_tokens_l0=1600, planner_output_tokens=180, avg_evidence_tokens=90)
        saved = c_react - c_rewoo
        pct = (saved / c_react) * 100.0
        print(f"{k:<8d} | {c_react:<14,d} | {c_rewoo:<14,d} | {saved:<14,d} | {pct:6.2f}%")
    print("-" * 88)

    # 2. Nominal Topological DAG Execution (#E1..#E5)
    print("\n[TEST 2] Executing Nominal 5-Step Cygnus X-1 Topological DAG...")
    nominal_engine = build_cygnus_diagnostic_harness(simulate_corona_spike=False)
    nom_rep = nominal_engine.execute("Diagnose Cygnus X-1 X-ray corona bit-flip hazard.")
    assert nom_rep.success is True
    assert nom_rep.replanned is False
    assert nom_rep.llm_calls_used == 2
    assert nom_rep.execution_order[0].startswith("#E1=")
    assert nom_rep.execution_order[2].startswith("#E3=compton_model(flux=")
    print(f"[✓] LLM Calls Used: {nom_rep.llm_calls_used} (Planner + Solver)")
    print(f"[✓] Topological Execution Order:")
    for item in nom_rep.execution_order:
        print(f"    ├─ {item}")
    print(f"[✓] Token Savings vs. ReAct: {nom_rep.token_savings_pct:.2f}% ({nom_rep.rewoo_input_tokens:,d} vs {nom_rep.react_equivalent_tokens:,d} tokens)")

    # 3. Dynamic Re-Planning Interrupt on ERR_CORONA_SPIKE
    print("\n[TEST 3] Testing Dynamic Re-Planning Interrupt on ERR_CORONA_SPIKE...")
    spike_engine = build_cygnus_diagnostic_harness(simulate_corona_spike=True)
    spike_rep = spike_engine.execute("Diagnose Cygnus X-1 X-ray corona bit-flip hazard.")
    assert spike_rep.success is True
    assert spike_rep.replanned is True
    assert spike_rep.llm_calls_used == 3  # Initial Planner + Re-Plan + Solver
    assert "ERR_CORONA_SPIKE" in (spike_rep.replan_reason or "")
    print(f"[✓] Interrupt Triggered: {spike_rep.replan_reason}")
    print(f"[✓] Re-Planned DAG Recovered Automatically (Total LLM Calls={spike_rep.llm_calls_used}):")
    print(f"    └─ {spike_rep.final_synthesis}")

    print("\n" + "=" * 88)
    print("[SUCCESS] Systems Architect Deliverable Validated: rewoo_planner.py")
    print("=" * 88)
