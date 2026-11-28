# Independent external validation — data requirements

External validation is not run by Notebook 2.2 because no independent benchmark was supplied. Do not create a synthetic benchmark or relabel missing graph edges as verified negatives.

Prepare a CSV with at least these columns:
- `drug_chembl_id` (preferred) or a resolvable canonical/isomeric SMILES field
- `target_gene` or UniProt accession that maps to the 17 evaluated targets
- `label` (0/1) with a documented biological meaning
- `evidence_source` and `source_version`
- `evidence_reference` or record identifier

Before evaluation, predefine duplicate/conflicting-label handling, ensure independent source provenance, report overlap with Open Targets training positives, and distinguish confirmed negatives from unknown/unreported pairs. External test examples must not be added to model training, feature selection, early stopping, or threshold setting.

A benchmark that contains only different database records but the same underlying Open Targets evidence is not independent. A compatible target set and stable drug identifiers are also required.
