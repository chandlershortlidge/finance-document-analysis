# Decisions Log

## 2026-05-15 — Direct SDK over LangGraph or tool-use loop
Reason: MVP scope; want to validate the extraction pattern before adding orchestration.
Tradeoff: No multi-step reasoning or branching.
Revisit if: Single-call extraction quality is consistently poor on certain section types.

## 2026-05-15 — Single Pydantic schema, schema-driven extraction
Reason: Controllable, debuggable, easy to eval against. Model fills slots rather than deciding what to extract.
Tradeoff: Less flexible than open-ended extraction.
Revisit if: The fixed schema misses information that matters to the use case.

## 2026-05-15 — Start with 3 filings, not 10
Reason: Prove the pipeline before scaling the dataset.
Tradeoff: Limited industry coverage.
Revisit if: 3 work cleanly and there's time before Friday.

## 2026-05-15 — One file (extractor.py), not a package layout
Reason: v0. Refactor when there's a reason to.
Tradeoff: Will need restructuring if this grows.
Revisit if: File exceeds ~400 lines or multiple people would work on it.

## 2026-05-15 — No section splitting in v0
Reason: Send the whole document and let the model navigate. Cheaper to validate than to build.
Tradeoff: Higher token cost per call, possible quality degradation on long filings.
Revisit if: Eval shows specific section-related failures.

## 2026-05-15 — Manual file naming for v0
Reason: 3 files, takes seconds. Automated naming requires EDGAR metadata lookup or PDF parsing.
Tradeoff: Doesn't scale beyond ~20 files.
Revisit if: Ingesting filings programmatically or at volume.

## 2026-05-15 — No deployment
Reason: Local CLI is enough for the interview.
Tradeoff: Not demoable as a service.
Revisit if: Friday goes well and they want a live demo.

## 2026-05-15 — Schema enforces distinctiveness, not just structure
Reason: Loose field descriptions let the model satisfy the schema with boilerplate.
Required core_financials (with nulls allowed), required business_context, and risk
factor descriptions that explicitly call out boilerplate patterns. Eval also
penalizes generic risks rather than only rewarding correct ones.
Tradeoff: More verbose schema, longer prompts, slightly higher token cost.
Revisit if: Schema becomes prescriptive in ways that break on non-standard filings.

## 2026-05-15 — Core financials allow nulls with explanation
Reason: Banks, insurers, REITs report differently. Forcing values would cause hallucination.
Tradeoff: Need to check confidence_notes to understand why something is null.
Revisit if: Sector-specific schemas become necessary.

## 2026-05-15 — MD&A broken into structured sub-fields
Reason: A single paragraph collapses too much. Sub-fields force the model to address
results, liquidity, and notable changes separately.
Tradeoff: More fields to validate; some filings may have weak content for some sub-fields.
Revisit if: Sub-field structure feels artificial for certain industries.

## 2026-05-15 — Crude eval (keyword matching + boilerplate penalty)
Reason: Directional signal, not precision. Aligns with capstone's 0/1/2 rubric pattern.
The boilerplate penalty is the key innovation — rewards distinctive extraction
and punishes filling slots with generic content.
Tradeoff: Will produce some false positives and negatives.
Revisit if: Eval results don't match human judgment on inspection.

## 2026-05-15 — Project lives at repo root, not nested under ~/projects/10q-mvp
Reason: User chose to scaffold directly inside /Users/chandlershortlidge/finance-document-analysis
rather than create a separate project dir. Plan text references ~/projects/10q-mvp; that
path is not used here.
Tradeoff: Project name in pyproject.toml is `finance-document-analysis` (derived from dir),
not `10q-mvp`.
Revisit if: This dir is later repurposed for additional finance experiments.

## 2026-05-15 — Use claude-sonnet-4-6 instead of plan's claude-sonnet-4-5
Reason: Plan was written against Sonnet 4.5; current generation is 4.6. Pricing constants
in the plan ($3/$15 per Mtok) still match Sonnet 4.6. Better extraction quality at
the same cost.
Tradeoff: None at the moment. If 4.6 is later deprecated, bump to the then-current Sonnet.
Revisit if: Cost or quality differs materially from expectations, or a newer Sonnet ships.

## 2026-05-15 — Use uv's package layout, not plan's flat src/ layout
Reason: `uv init --package` created src/finance_document_analysis/ with a working
build-system + script entry. Fighting that to match the plan's `python -m src.extractor`
would mean removing pyproject.toml's [build-system] block — more friction than value
for an MVP. Placed extractor.py at src/finance_document_analysis/extractor.py and
re-pointed [project.scripts] from the placeholder `:main` to `extractor:main` so the
project still installs cleanly.
Tradeoff: CLI invocation differs from plan text. Plan says
`uv run python -m src.extractor extract <pdf>`; reality is
`uv run python -m finance_document_analysis.extractor extract <pdf>` or simply
`uv run extract <pdf>` via the script entry.
Revisit if: Switching to a non-package single-file layout (would also require dropping
the build-system).
