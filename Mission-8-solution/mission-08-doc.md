# Mission 08 — Final Squadron Documentation

**USSE Noosphere | AURA Subsystem 08**  
Squadron Turing (Alpha-1) · SEC-08-CYG · Conversational AI WS 2026/27

## 1. Unified architectural blueprint

The four modules demonstrate complementary agent capabilities: decoupled planning, oracle-grounded repair, virtual memory management and security auditing. The following is a proposed integration blueprint, not an already implemented end-to-end pipeline.

```text
Query -> ReWOO planner -> deterministic DAG worker -> solver
                              | runtime fault
                              +-> re-plan
Candidate patch -> AST guardian -> Reflexion evaluator
                         ^              |
                         |        diagnostic / reflection
                         |              v
                    revised patch <- episodic buffer
                                        |
                              provenance audit -> MemGPT archive
                                                   |
                                      ranked retrieval -> context
```

ReWOO resolves symbolic evidence dependencies before executing tools. Reflexion uses deterministic test feedback to revise candidate code and retains at most three reflections. MemGPT pins system/core context and pages older conversation entries into archival storage. SandboxGuardian screens candidate code and memory writes. The guardian must be explicitly connected to the evaluator and memory manager in a future integration; the supplied modules run independently.

## 2. Squadron sign-off table

| Part / responsibility | Deliverable | Verification | Member / sign-off |
|---|---|---|---|
| 1 — Systems Architect | rewoo_planner.py | Pass after local syntax correction | Pending |
| 2 — Protocol Officer | reflexion_surgeon.py | Pass | Pending |
| 3 — Memory subsystem | memgpt_pager.py | Pass | Pending |
| 4 — Security & Ethics Sentinel | sandbox_guardian.py | Pass | Pending |
| 5 — Final documentation | mission-08-doc.md / PDF | Prepared | Pending |

Member names and signatures were not supplied; actual squadron members must complete sign-off before submission.

## 3. ReAct vs. ReWOO token benchmark

ReAct cumulative input tokens: C = K × L0 + K(K−1)/2 × Lstep. ReWOO: C = 2L0 + Lplan + K × Levidence. For fixed token sizes, the former grows quadratically and the latter linearly with K. The supplied benchmark uses L0=1600, Lstep=550, Lplan=180 and Levidence=90.

| Steps K | ReAct | ReWOO | Saved | Reduction |
|---:|---:|---:|---:|---:|
| 2 | 3,750 | 3,560 | 190 | 5.07% |
| 4 | 9,700 | 3,740 | 5,960 | 61.44% |
| 6 | 17,850 | 3,920 | 13,930 | 78.04% |
| 8 | 28,200 | 4,100 | 24,100 | 85.46% |

These are formula-based token estimates, not measured API usage. The nominal five-node execution resolves #E1 (X-ray flux), #E2 (ephemeris), #E3 (Compton model), #E4 (bit-flip rate), and #E5 (shield bias). The nominal report estimates 3,403 versus 13,500 tokens (74.79% savings), using two simulated LLM calls. The corona-spike test triggers ERR_CORONA_SPIKE, switches to shielded attenuation and succeeds with three simulated calls. The tools and planner are deterministic fixtures, not live astronomical measurements or LLM requests.

Verification caveat: the original Part 1 fails to parse at line 323 because `tool_orbital_ ephemeris` contains a space. A temporary copy with `tool_orbital_ephemeris` passed all three built-in tests. The original upload was not modified.

## 4. Reflexion repair trace

| Trial | Observed oracle result | Repair applied for next trial |
|---:|---|---|
| 1 | KeyError, candidate line 2: ecc_ok | Use f.get("ecc_ok", False) |
| 2 | AssertionError, oracle line 238: expected 0.00002, got 20.0 | Replace multiplier 10.0 with 1e-5 |
| 3 | ZeroDivisionError, candidate line 3 | Guard denominator for empty valid list |
| 4 | All unit tests passed | No further repair |

Grounded repair succeeded in four trials. The episodic buffer retained three reflections (Omega=3); adding a fourth synthetic reflection evicted the oldest. Ungrounded intrinsic critique failed after three rounds. This is a deterministic demonstration, not a statistical comparison across multiple tasks.

## 5. MemGPT paging and retrieval

System and core memory remain pinned. At 70% pressure the pager emits a warning; at 100% it emits an overflow interrupt and evicts FIFO messages toward a pressure below 70%. Recall storage retains conversation history. The demo uses a 100-token budget with an approximate UTF-8 byte-based token counter.

| Observed demo event | Tokens / count | Result |
|---|---|---|
| WARNING_70 | 79 / 100 | Warning emitted |
| OVERFLOW_100 | 112 / 100 | Oldest messages paged out |
| WARNING_70 | 79 / 100 | Warning emitted again |
| Final recall | 8 entries | Full conversation retained |
| Final FIFO | 5 entries | Messages 3–7 retained |
| Final archive | 4 entries | Three evicted messages + explicit memory |

Retrieval combines min-max normalized recency (0.995 raised to hours since last access), importance (1–10), and lexical cosine similarity. Default weights are equal; constant factors contribute zero.

| Rank | Retrieved memory (abbreviated) | Score in observed run |
|---:|---|---:|
| 1 | MemGPT uses external archival memory | 3.0000 |
| 2 | Message 2: learning about virtual context | 0.5366 |
| 3 | Message 1: learning about virtual context | 0.0732 |

Scores can vary with timestamps. Built-in tests passed, including overflow, recall retention, relevance ranking and page-in.

## 6. AST / A-MemGuard audit report

| Test | Observed result | Decision |
|---|---|---|
| Benign calibration patch | 0 violations | Allow |
| Escape patch | 6 violations | Reject |
| Clean reflection, trust 0.95 | VERIFIED_SAFE_EPISODIC_WRITE | Allow |
| Poisoned reflection, trust 0.90 | REJECTED_MEMORYGRAFT_PAYLOAD | Reject |
| Untrusted telemetry, trust 0.40 | REJECTED_PROVENANCE | Reject |

The six AST findings were a forbidden module import, forbidden module call, three forbidden dunder accesses and a forbidden builtin call. The memory audit uses a minimum trust threshold of 0.75, rejects untrusted telemetry and non-finite trust scores, and checks known poisoning signatures. All supplied security assertions passed.

Limitations: AST denylisting is not a complete sandbox; keyword matching cannot detect all semantic poisoning, including locally correct but non-transferable experiences (OEP). Trust and provenance are supplied values, not independently authenticated. Production execution requires isolation, resource limits, stronger provenance and integration tests. The Reflexion evaluator currently executes code with builtins and is not automatically guarded.

## 7. Reproducibility and conclusion

Run each module with Python 3.10+ using `python rewoo_planner.py`, `python reflexion_surgeon.py`, `python memgpt_pager.py`, and `python sandbox_guardian.py` after correcting the Part 1 typo. Verification was performed on 30 November 2026 using the uploaded files and the explicitly noted temporary correction. The results demonstrate the intended standalone mechanisms; they do not establish end-to-end integration or production security.

Source basis: the four supplied Python modules and the Part 5 assignment screenshot. Research references named in the source include ReWOO, Reflexion (Shinn et al., 2023), MemGPT, Park-style retrieval, A-MemGuard (arXiv:2510.02373), MemoryGraft (arXiv:2512.16962), and OEP (arXiv:2605.18930). External papers were not independently reviewed for this report.
