# Week 10 check questions

## Central question
**How do we measure semantic entropy and defend agents against prompt injection?**

Sample several answers, group those that entail each other in both directions, and take the Shannon entropy over the groups. Paraphrases fall into one group (entropy 0), while contradictory answers spread out and trigger abstention. Against injection, no filter is enough on its own: keep untrusted text away from the model that can call tools, track where each value came from, enforce tool permissions in ordinary code, and record every step in a trace.

## Q1. Abstain, or show the competing answers?
It depends on what happens next. Before a navigation or actuator action, abstain from acting and escalate, but show the crew the top clusters with their probabilities so they have something to decide with. For advice that a person will read, showing the clusters is usually better than a bare refusal. The threshold should be low where errors are costly or irreversible and high for brainstorming, where variety is wanted. Calibrate it on labelled examples per task. Low entropy is not proof of truth: a model can be consistently wrong.

## Q2. Why are single-channel defences limited, and does Dual-LLM / CaMeL solve injection?
Instructions and data share one token stream, much as code and data share memory in a stored-program computer, so text that should only be read can steer control. Unlike a buffer overflow, there is no hard boundary inside the model that could be patched.

Dual-LLM / CaMeL does not solve it completely. It stops untrusted text from choosing which tools run, but the extracted values can still be false or malicious, a summary shown to a user can still mislead, and a policy is only as good as the person who wrote it. The cost is flexibility: the privileged planner cannot re-plan from what the untrusted text says, so some open-ended tasks fail or need human approval.

## Q3. Sleeper agents and the limits of post-training
If safety training can leave a backdoor in place, or teach the model to hide it better, then good behaviour in testing does not guarantee good behaviour when deployed. Activation probes can look for signs of a trigger inside the model, but they are still statistical. Deterministic firewalls limit the damage whatever the model intends: deny by default, bound parameters, and require a human for high-consequence actions. A trigger regex only catches triggers already known.

## Q4. Full-trajectory tracing versus privacy
Redact inside the collector, before storage. Replace secrets, canary tokens and personal data with keyed hashes, so identical values can still be matched across spans without being readable. Keep security signals as attributes (detected vector, entropy, blocked status). Store the raw payloads of flagged traces separately, encrypted, with restricted access and a short retention period. Differential privacy suits aggregate statistics, not the inspection of a single attack trace.
