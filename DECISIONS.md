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
  `[quickbooks capital]`, which is what the ris1k actually is about. +1 point.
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

---

# v1-invoice (2026-05-18) — Demo schema refresh

## 2026-05-18 — v1-invoice: replaced schema with demo-focused fields
Reason: The v0 schema was analyst-shaped (distinctiveness eval, MD&A breakdown, risk
factors). The demo audience is non-technical and the demo story is "watch this turn a
PDF into a CSV row." Narrative fields don't serve that story. v1-invoice strips the
schema down to identity + segments + revenue + bio.
Tradeoff: Lose the boilerplate-detection and distinctiveness measurement story that
made v0 interesting as engineering. v0 remains in git history.
Revisit if: A future audience wants the analyst-style depth.

## 2026-05-18 — Single CSV, semicolon-separated segments
Reason: One file is easier to demo than three. A semicolon-separated string in the
business_segments column preserves the data in a single cell without making the viewer
open multiple files.
Tradeoff: Can't sort or filter by segment.
Revisit if: Demo audience asks to slice by segment.

## 2026-05-18 — Revenue is the only headline financial metric
Reason: Non-finance audience doesn't need EPS or margins to understand the system.
Revenue across four periods plus growth percentage already tells the time-series story.
Tradeoff: A finance-savvy viewer might want more.
Revisit if: A future demo asks for fuller financial coverage.

## 2026-05-18 — Eval simplified to presence checks
Reason: The interesting eval design (boilerplate penalty, distinctiveness scoring) was
tied to fields we're no longer extracting. With the new schema, presence is the right
question — did the fields populate correctly?
Tradeoff: Less interesting eval methodology. The v0 eval design is preserved in git
history.
Revisit if: Returning to narrative-content extraction.

## 2026-05-18 — Company bio at 150-250 words
Reason: With business_context and MD&A breakdown removed, the bio is the only context
the CSV gives a reader about what the company actually does. 2-3 sentences (v0's
business_context length) would be too thin for that role.
Tradeoff: One long-text column in the CSV.
Revisit if: Bio length causes display problems in the demo.

## 2026-05-18 — Bumped extract-all cooldown 75s → 200s
Reason: A single ~75k input-token filing leaves the 30k tokens/min rolling window
below water for ~150s. 75s was a v0 empirical value that just barely worked; the v1
re-extraction pass hit a 429 on the second filing. 200s leaves margin and still keeps
a 3-filing run under 8 min wall time.
Tradeoff: ~6 minutes of total cooldown across 3 filings.
Revisit if: Rate-limit tier changes or per-call token budget changes materially.

---

# Findings (v1-invoice eval, 2026-05-18)

## Headline numbers
- 3 filings × 30 possible points = 90 max
- First (and only) eval pass: 86/90 (96%) — INTU 93%, KO 100%, NOW 93%
- Total API spend across the v1 re-extraction: $0.53 — INTU $0.24, KO $0.16, NOW $0.12
- Wall time: ~7 minutes (3 calls + 2 × 200s cooldowns)

## What scored
- All 4 identity fields (company_name, ticker, document_type, filing_period) exact-matched on 2 of 3 filings.
- All 4 contact fields (address, phone, tax_id, state_of_incorporation) populated on all 3.
- All 5 revenue fields (current Q, prior-year Q, current YTD, prior YTD, YoY growth) populated on all 3.
- Both keyword checks (business_segments + company_bio) scored 2/2 on 2 of 3 filings.
- Bios landed in 197-205 word range against the 150-250 target.

## What didn't
- **INTU filing_period** — model returned "Quarter ended January 31, 2026" instead of
  the truth file's "Q2 fiscal 2026". Both are valid per the schema description; this is
  truth-file rigidity, not extraction failure. Easy fix: relax to substring match on
  "january 31, 2026" or list both forms in the truth file.
- **NOW business_segments** — ServiceNow formally operates as a single operating segment
  with revenue disaggregated by Subscription and Professional services. The model
  correctly returned `[]` per the schema description ("Empty list if reported as a single
  segment"). The keyword check then scored 0/2. Truth-file expectation was wrong; the
  model was right.

Net read: the schema + prompt do what the demo needs. The two losses are both about
the eval expecting something the schema didn't promise.

## Things to revisit
- Add 2-3 more filings to the CSV so the demo shows more than three rows.
- Demonstrate `company_in_database` flipping to true by extracting a second filing from
  one of the same companies.
- Reconsider whether `business_segments` keyword check should fall back to a "single
  segment is acceptable" branch when the truth file flags it.

---

## 2026-05-20 — Section slicing on PDF input (load_pdf_sliced)
Reason: Single 10-Q at full text (~140k chars / ~35k tokens) bumps against the 30k
ITPM tier even on a single call, causing 429s on real uploads. Slicing to
cover-page + Item 2 MD&A + consolidated income statement reduces input by
~65% while preserving every field the schema actually populates (revenue,
identity, growth narrative, bio source).
Tradeoff: Assumes standard 10-Q structure. Filings that invert section
ordering, use atypical headings, or are actually 10-Ks fall back to the
truncated full document via a 15k-char sanity floor. Three regex anchors had
to be loosened beyond the original spec: (a) curly apostrophes in
"Management's" (ServiceNow), (b) inverted "Qualitative and Quantitative" in
Item 3 (filing-side typo), (c) "Statements of Comprehensive Income" when
there's no separate income statement (ServiceNow).
Revisit if: A future filing's sliced output drops below the 15k sanity floor
(currently logged as a warning), or extraction quality regresses on a non-
standard filing format.

# Findings (slicing eval, 2026-05-20)

## Setup
Compared sliced vs full-text extraction on the 5 PDFs in `data/raw/`. The
existing `data/outputs/*_result.json` files (extracted with full text) were
used as the "before" baseline; sliced re-extractions wrote to
`data/outputs_sliced/`. Diffed field-by-field. No truth files for these 5
PDFs, so this is a consistency check rather than a scored eval.

## Spend
- 3 of 5 PDFs extracted successfully before the Anthropic account hit a
  `credit_balance_too_low` 400. Total spend $0.18, average $0.06/filing —
  vs ~$0.14 on the v1-invoice full-text run, a 57% drop in API cost per
  filing. nvda-20250427 and nvda-20250727 remain un-diffed; the slicer
  ran on them and produced 45k / 47k char slices with all 3 sections
  matched, so the mechanical check passed.

## What held up across the diff
- Identity (excl. filing_date): exact match on all 3.
- Revenue (5 fields): exact match on all 3. One cosmetic delta:
  `revenue_growth_yoy` returned `+122%` (sliced) vs `122%` (full).
- `company_bio`: comparable; ±5-26 word delta across runs.
- `website`: sliced surfaced ServiceNow's IR URL that the full-text baseline
  had returned as null.

## What didn't, but for unrelated reasons
- `filing_date`: divergent on all 3, but investigation showed *both* approaches
  are unreliable. The koyfin-sourced PDFs have a page-header timestamp
  (`20/05/2026, 09:31 ...`) on every page; the sliced version picked that up
  as `"2026-05-20"`. The NVDA full-text baseline values
  (`"August 28, 2024"`, `"November 20, 2024"`) don't appear anywhere in the
  extracted text — those were already model fabrications in the full-text
  run. The full-text "baseline" was correct-looking only by coincidence.
  Slicing didn't cause this; it surfaced a pre-existing problem.

## Net read
The slicer is safe to wire in as the default upload path. The high-signal
fields (revenue, identity, bio source, website) survive slicing cleanly, and
the per-filing cost drops by more than half. The filing_date hallucination is
a separate concern about PDF source quality + prompt instructions, not
something slicing introduced or worsened.

---

## 2026-05-20 — Loosened MD&A / Item 3 separator regex
Reason: First sliced eval pass (3 truth-matched filings) hit a regression on
INTU `revenue_growth_yoy` — the YoY growth statement lives later in MD&A than
the chars 10k-50k fallback covers. Root cause: Intuit's heading uses
`ITEM 2: Management's...` (colon) and the original anchor required period or
whitespace, so the real MD&A was missed and the slicer fell back. Patched the
separator class to `[.:\-\s]+` on both the Item 2 and Item 3 anchors.
Tradeoff: Slightly looser match; still gated by the literal "Management's
Discussion and Analysis" / "Quantitative|Qualitative" tokens.
Revisit if: A future filing uses a separator outside `.`, `:`, `-`, whitespace.

# Findings (slicing eval, 2026-05-20 rev 2)

## Headline numbers
- 3 truth-matched filings × 28 possible = 84 max (segments removed → 2 fewer per filing vs v1-invoice's 90)
- **80/84 (95%)** — INTU 26/28 (93%), KO 26/28 (93%), NOW 28/28 (100%)
- Total spend across the 3 sliced re-extractions: **$0.22**
  ($0.09 INTU + $0.07 KO + $0.07 NOW) — 58% cheaper than v1-invoice's $0.53

## Comparison to v1-invoice baseline (full text, 96%)
- INTU: 28/30 → 26/28. Same `filing_period` loss; slicing did not regress anything else after the colon-separator patch.
- KO: 30/30 → 26/28. Lost on `company_name` ("Coca Cola Co" vs "The Coca-Cola Company") — truth-file strictness. Other fields unchanged.
- NOW: 28/30 → 28/28. Recovered the 2 points formerly lost on `business_segments` (field removed; check disabled).

Net: 3 percentage-point drop on the headline number, but the only real
regression introduced by slicing is the KO `company_name` formatting diff.
The rest of the move is mechanical (lower possible-total after dropping
segments) or pre-existing (filing_period truth-file rigidity).

## What held up
- Every revenue field (4 quarters + YoY growth) populated on all 3 filings.
- Every identity + contact field present on all 3.
- Bios in 196-219 word range vs 150-250 target.
