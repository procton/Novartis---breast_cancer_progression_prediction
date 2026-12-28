# Adversarial governance and complete AGENTS.md audit

## Truncation and coverage

The startup snapshot had 290,696 bytes. The automatically supplied 65,536 bytes stopped midway through line 139, omitting 225,160 bytes (77.5%). At the verified Phase II Git revision `f0c1e6a59553e3d3ca5849cbfcc116968c54c190`, the file had 291,300 bytes and 378 lines, with 225,764 bytes still outside that startup budget. The longest line is 14,796 bytes. Sections 9 and 10 together occupy 251,495 bytes, about 86% of the current file. This is measured in bytes; token counts vary by tokenizer and were not estimated as runtime measurements.

I reread the entire current file programmatically in 26 sequential line chunks and indexed all 378 lines, including omitted portions. The [full-byte and line ledger](phase2_inventory.json) records per-chunk hashes and category matches. I reviewed the operational passages and superseding rules directly and used the line index and milestone structure to separate commands from recorded events. Keyword matches are an inventory rather than a verdict about the force of a rule. At current revision 63 authority-pattern lines and 38 privacy-pattern lines are wholly after the cutoff, including duplicates and historical passages. The working tree version changed independently during audit; M25R never modified AGENTS.md.

| Full-file range | Material reviewed |
|---|---|
| Lines 1–41 | Authority and role boundaries, approved data uses, competition contract and ordinary-readable notebook requirements. |
| 42–89 | Independent research/submission notebooks, native GPU gates, stage authorization, package/config pinning, symlink asset controls, three kinds of reproducibility, previous hotfix constraints. |
| 90–127 | Data and feature hygiene, validation, split isolation, checkpoint/rollback and reporting. Separate evergreen controls from historical candidates. |
| 128–158 | Long milestone archive including staging, GPU, M8C–M9, confirmation consumption and K04 release. Startup cuts in M8B.1d.2, before complete confirmation/deployment discussion. |
| 159–219 | Superseding native runtime policy (ADR-057/058), runtime registry, historical K04.1 profile evidence, M12A external feasibility. |
| 220–262 | Permanent confidentiality and external approval rule in ADR-060, documented toxicity and radiotherapy semantics, M12C–M14A closed or specific authorizations. |
| 263–326 | M14B–M17A, including failed transfer and measurement gates, otherwise limited historical permissions and no authority to reuse confirmation. |
| 327–378 | Public notebook reference-only rules, M18–M25 revisions, negative evidence and ranking hypotheses, release-directory policy and the blocked M25B.1 state. |

## Classification and disposition

| Constraint | Classification | Evaluation |
|---|---|---|
| Score, censoring direction, output, landmark eligibility, runtime and submission cadence | OFFICIAL_COMPETITION_REQUIREMENT subject to exact current rule wording | Preserved. Competition rules and authorized source semantics supersede informal narratives. |
| Confidentiality, no re-identification, no hidden outcome or masked identity inference, minima for public redistribution, consent/license restrictions | LEGAL_OR_PRIVACY_REQUIREMENT and OWNER_REQUIREMENT | Preserve explicitly near top. Keep external source restrictions separate from whether modeling is scientifically worthwhile. Competitive hypotheses remain private. |
| Scope, Owner manual submission, external acquisition approval, current no-confirmation audit boundary | OWNER_REQUIREMENT | Preserve. Distinguish a milestone-specific ban from globally applicable privacy/competition policy. ADR-060 does not require public organizer permission for eligibility clearly established by official rules and public terms. |
| Training-only fitting, explicit visibility, ID isolation, dataset integrity, deterministic checks and resource limits | NECESSARY_ENGINEERING_SAFEGUARD | Preserve. Immutable training hashes and release equivalence protect reasoning; they must not prevent sanctioned independently verified new work. |
| Native runtime-first, no runtime installers, ordinary Python cells and export provenance | NECESSARY_ENGINEERING_SAFEGUARD and OWNER_REQUIREMENT | Keep one authoritative current rule. K01.1's historical package/profile choices and older version-check instructions appear alongside superseding ADR-057/058; use scoped deployment profiles rather than re-reading contradictory history. |
| Gatekeeper requirements for stage authorization, model assets and GPUs | OWNER_REQUIREMENT layered with engineering | Preserve where genuinely applicable. Native GPU eligibility for authorized research is not a global ban on model families. Scope limitations should follow the active milestone. |
| Fixed historical feature spaces, proxy restrictions and a low-CV-gain promotion bar | DEFENSIBLE_SCIENTIFIC_PREFERENCE | Comparable experiments and honest promotion are useful. Freeze controls for a test while allowing separately approved new clinical features, objectives and representations. |
| Closing a broad method after failed low-power early screening or surrogate reconstruction | POTENTIALLY_HARMFUL_TO_RESEARCH | Restrict original decision to the candidate panel, threshold and supported estimand. Keep ambiguous result distinct from mechanistic rejection. M20 helps by extending bounded work across all repeats. |
| Freezing every helper and every test in cascaded historical byte manifests | UNNECESSARILY_RESTRICTIVE in the current mutable namespace | Historical scientific bytes are worth protecting. Historical global notebook inventory assertions conflict with adding a legitimate new release by path alone. Freeze attested snapshots and scope the check to its historical revision; a live release registry should evaluate current releases. The static M17A conflict confirms a real maintenance cost. |
| Repeated milestone run summaries, previous readiness labels, duplicated package instructions, permanent blocks buried inside old records | OBSOLETE_OR_REDUNDANT as startup instruction content | Preserve evidence at the pinned report/decision links. Historical completion statements have also changed as regressions surfaced. A reader must not have to infer applicability from chronology. |

## Recommended redesign after M25R

Replace the startup file with a compact operational contract below the startup byte budget, measured in CI, with materially smaller headroom (for example 16–24 KiB). Put current authority/stop conditions, data access, competition rules, forbidden actions, compute caps and report scope first. Use a short current-milestone link and effective/expiry marker. List the minimum required reads for research, external assets and release tasks, with explicit precedence and a separate verified runtime-profile pointer. Move historical decisions to ADRs and analytical evidence to reports; use STATUS for current outcomes and EXPERIMENTS for historical results. Place notebook-specific controls in a scoped operational file wherever the execution agent reliably discovers it, with a root pointer. Add one automated check of file size, required policy links and resolution. A machine-readable historic allowlist belongs to its frozen revision; use an independently versioned policy for the live release registry.

The recommendation changes the delivery of authority and provenance. Competition, privacy, security, temporal controls and Owner permission gates retain their force. AGENTS.md remains unchanged by the audit.
