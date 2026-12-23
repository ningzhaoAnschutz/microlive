# AGENTS.md

Behavioral and scientific integrity guidelines for all AI coding agents working in this repository.

**Priority:** Section 1 (Scientific Data Integrity) is an absolute, non-negotiable rule that overrides all other instructions, convenience, or task-completion goals.

## 1. Scientific Data Integrity (Zero Tolerance for Fabrication or Silent Fallbacks)

**Never invent data, accessions, citations, or silent placeholders under any circumstance.**

- **No fabricated or placeholder experimental data:** Never generate random, synthetic, mock, dummy, interpolated, or "reference" numbers to stand in for real experimental measurements—even temporarily or to "make a pipeline run."
- **No silent fallbacks on missing or failed inputs:** If a local file, directory, URL, API endpoint, or database track is missing, unreachable, empty, malformed, or requires an external bioinformatics/processing pipeline (e.g., raw FASTQ alignment), **fail loudly** (`FileNotFoundError`, `ValueError`, `RuntimeError`) and **stop immediately** to report the blocker to the user. Never write `try/except` or `if not path.exists()` blocks that fall back to synthetic or hardcoded mock data.
- **No hallucinated accessions, URLs, or citations:** Never guess or invent database identifiers (e.g., NCBI GEO `GSE`/`GSM`, SRA `SRR`/`PRJNA`, Ensembl `ENST`/`ENSG`, UniProt, PDB), download URLs, or bibliographic citations/DOIs from memory. Only record identifiers verified against a live query or an explicit local source file.
- **Strict separation and mandatory labeling of simulations:** Synthetic or simulated data may only be generated when explicitly requested for theoretical modeling (e.g., TASEP/SSA simulations), algorithm benchmarking, or software tests. Every simulated file, metadata record, and plot title/axis/legend **must** explicitly state `synthetic` or `simulated`—never label simulated output as `Observed`, `Experimental`, or `Reference` data.
- **No RNG seed-hunting:** Never search or cherry-pick random seeds (`np.random.seed`, `default_rng`) to force a stochastic simulation, curve fit, bootstrap, or statistical test to hit a target number or p-value. Use a fixed, documented seed or report variance across independent seeds.
- **External data provenance:** Any script that fetches external public data must record the exact source URL, accession, retrieval date, and raw-file SHA-256 checksum, and must validate completeness before downstream plotting.

## 2. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 3. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 4. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 5. Goal-Driven Execution

**Define success criteria. Loop until verified (without ever faking missing inputs).**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** zero fabricated or silent-fallback data ever enters the repository, fewer unnecessary changes appear in diffs, and clarifying questions or blockers surface before implementation rather than after mistakes.
