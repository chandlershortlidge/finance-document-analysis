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

---

# Findings (Phase 7 eval)

## Headline numbers
- 3 filings × 28 possible points = 84 max
- First eval pass: 71/84 (85%) — INTU 75%, KO 89%, NOW 89%
- After tightening truth files: 78/84 (93%) — all three docs at 93%
- Total API spend across all extractions: $0.75 (well under $10 dev budget)
- Per-doc cost: INTU $0.27, KO $0.19, NOW $0.15 — all under $0.30 target

## What the eval caught that's real
- **All 3 hit perfect 2/2 on `business_context`** — no generic descriptions slipped through.
  Schema's anti-boilerplate descriptions plus the explicit "would this equally describe a
  competitor?" framing in the system prompt did real work.
- **Risk distinctiveness was 12/15 keyword groups at 2/2 in the final pass** —
  the model genuinely picked filing-specific risks (NOW federal+DOJ, KO IRS transfer
  pricing, INTU FTC consent orders, etc.) over generic vocabulary.
- **Real model gaps**:
  - KO `[pillar, global minimum tax]` 0/2 — model never surfaced Pillar 2 / global
    minimum tax. Possibly a deliberate prioritization given the ~$14B IRS dispute is
    more material per quarter, but a real omission.
  - NOW `[self-hosted]` 0/2 — model picked FX hedging as its 5th risk instead.
    Same prompt, same model — across two runs the model picked different "5th risks",
    revealing temperature-driven variability when the model has more distinctive
    candidates than the schema allows (max 5).
- **INTU boilerplate penalty (-1 even after tightening)** — model used the literal word
  "macroeconomic" inside an otherwise-INTU-specific risk about QuickBooks Capital lending
  ("Adverse macroeconomic conditions, flawed credit-scoring models, or borrower fraud
  could cause losses to exceed the $120M allowance"). Penalty is arguably fair: the model
  *could* have phrased credit risk without invoking generic macro framing.

## What the first-pass eval flagged as model failures but were truth-file issues
Documenting these because the diagnostic itself is interview-relevant:
- **Universal -1 on `revenue_current_period`** (all 3 docs, first pass): truth files
  required substring `"million"`; model wrote `$4.651B`, `$12,472M`, `$3,407M` — all
  legitimate filing-style notations. Fix: relaxed to just `"$"`. +3 points across docs.
- **INTU `[tax, seasonal]` partial-match (1/2)**: model said "tax season" not "tax
  seasonal". Pure stemming brittleness. Fix: changed to `[tax, season]`. +1 point.
- **INTU `[small, mid-market]` partial-match (1/2)**: truth-file keyword came from the
  business overview ("small and mid-market businesses"), but the model's risk #3 talked
  about QuickBooks Capital small-business lending — a distinct INTU product. The model
  wasn't wrong; the truth file was looking for the wrong specific term. Fix: changed to
  `[quickbooks capital]`, which is what the risk actually is about. +1 point.
- **INTU `[credit karma, ftc]` partial-match (1/2)**: truth-file conflated two real but
  distinct INTU FTC matters — a 2014 Credit Karma data-security consent order AND a 2024
  TurboTax marketing consent order. Model picked the TurboTax one. Demanding both
  product+regulator keywords in one risk was unfair. Fix: changed to `[ftc, consent]`,
  which captures the distinctive INTU pattern (FTC consent orders) without locking to a
  specific product. +1 point.

## Limitations of substring-based scoring
- The boilerplate penalty fires on any substring presence, so it can't tell "this risk
  IS macroeconomic" (the bad case) from "this risk USES the word macroeconomic inside
  an otherwise-specific point" (the marginal case). An LLM-as-judge or sentence-level
  semantic similarity would distinguish these. For v0 the substring approach is good
  enough — the directional signal landed where intuition expected.
- Stemming/morphology (season vs seasonal, small-business vs small) requires either
  lemmatization or careful keyword authoring. Easy to forget, easy to miss real matches.
- Distinctive-risk keyword GROUPS demand all keywords in one risk. With max 5 risks per
  doc and ~5 expected groups, the model has no room to "trade" — picking a different
  legitimate distinctive risk costs 2 points even if the substitute is equally good.

## Things to revisit
- Add more filings (10+) to see if 93% holds across industries we haven't tested
  (financial services, energy, real estate).
- Try LLM-as-judge for the risk-factor distinctiveness check — would catch the
  "macroeconomic vocabulary inside specific risk" nuance the substring penalty misses.
- Consider whether the schema's `top_risk_factors` cap of 5 is too tight; expanding to
  7-10 would let the model surface multiple distinctive risks without the truth file
  having to pre-guess which 5 it'll pick.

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
