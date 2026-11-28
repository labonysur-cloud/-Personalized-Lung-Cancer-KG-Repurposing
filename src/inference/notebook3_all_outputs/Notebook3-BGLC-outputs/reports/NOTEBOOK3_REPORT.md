# Notebook 3 — BGLC Patient-Aware Hypothesis Prioritization Report

Run UTC: 2026-11-28T21:48:38.707252+00:00

## Execution summary
- Final frozen checkpoints loaded: 3 (seeds [42, 43, 44])
- Drugs represented: 1066
- Target genes represented: 17
- Global Drug-Target pairs scored: 18,122
- Source-reported Open Targets mechanism pairs: 172
- Unreported pairs scored: 17,950
- Valid Morgan structures: 663/1066
- Patients with observed seed-panel mutation paths processed: 1,689
- Pseudonymized patient-drug ranking rows: 33,780

## Interpretation
This notebook combines observed AACR GENIE `Patient -> Sample -> Variant -> Target` paths with the frozen model's global, uncalibrated Drug-Target association scores. Novel hypothesis lists exclude exact Drug-Target pairs already reported by Open Targets. The patient-level ranking is a transparent post-hoc evidence integration layer; the GNN itself is not a patient response model.

## Non-claims
This output does not establish clinical efficacy, safety, treatment suitability, drug response, causal mutation dependence, pathway activation, or patient-specific treatment recommendations. The cohort is not a primary Bangladeshi patient cohort. Missing gene-panel records are not wild-type calls. External validation remains a separate future task.

## Privacy
Patient references are pseudonymized per execution. Patient-level results are still sensitive derived GENIE data. Keep all outputs private and verify applicable access terms before sharing.
