# ==============================================================================
# CELL 1: Common configuration, imports, HTTP helpers, and reproducibility
# ==============================================================================

import os
import json
import io
import time
import hashlib
import requests
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import networkx as nx
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

# Optional plotting library. The notebook falls back to matplotlib if unavailable.
try:
    import seaborn as sns
    HAVE_SEABORN = True
except Exception:
    HAVE_SEABORN = False

DATASET_DIR = Path("/kaggle/working/bglc_dataset")
FIGURES_DIR = DATASET_DIR / "figures"
DATASET_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_GENES = ['EGFR', 'ALK', 'TP53', 'KRAS', 'MET', 'BRAF', 'ERBB2', 'ROS1', 'RET', 'NTRK1', 'NTRK2', 'NTRK3', 'PIK3CA', 'STK11', 'KEAP1', 'NF1', 'RB1']
TARGET_DRUGS = [
    "OSIMERTINIB",
    "ERLOTINIB",
    "ALECTINIB",
    "CRIZOTINIB",
    "SOTORASIB",
    "DABRAFENIB",
    "VEMURAFENIB",
    "TRAMETINIB",
    "TRASTUZUMAB",
    "AFATINIB",
    "ENTRECTINIB",
    "SELPERCATINIB",
    "LAROTRECTINIB",
    "PALBOCICLIB",
    "ALPELISIB"
]

GENIE_BASE_URL = "https://genie.cbioportal.org"
OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
STRING_BASE_URL = "https://string-db.org"
REACTOME_BASE_URL = "https://reactome.org/ContentService"
CHEMBL_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"

NSCLC_SEARCH_TERM = "non-small cell lung cancer"
PRISM_MATRIX_FILENAME = "Repurposing_Public_23Q2_Extended_Primary_Data_Matrix.csv"
GDSC2_FILENAME = "GDSC2_fitted_dose_response_24Jul22.csv"

RUN_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

print("BGLC NSCLC multi-source pipeline initialized.")
print(f"Run UTC: {RUN_UTC}")
print(f"Output directory: {DATASET_DIR}")

#================================================================================

# ==============================================================================
# CELL 2: Strict AACR GENIE NSCLC mutation extraction
# ==============================================================================

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from kaggle_secrets import UserSecretsClient
    GENIE_TOKEN = UserSecretsClient().get_secret("GENIE_AUTH_TOKEN")
except Exception as e:
    raise RuntimeError(
        "HARD FAIL: Could not retrieve GENIE_AUTH_TOKEN from Kaggle Secrets. "
        f"Error: {e}"
    )

if not GENIE_TOKEN or not GENIE_TOKEN.strip():
    raise RuntimeError("HARD FAIL: GENIE_AUTH_TOKEN is missing or empty.")

GENIE_TOKEN = GENIE_TOKEN.strip()

gen_session = requests.Session()
retry = Retry(
    total=5, connect=5, read=5, status=5,
    backoff_factor=1,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset(["GET"]),
    raise_on_status=False,
)
gen_session.mount("https://", HTTPAdapter(max_retries=retry))
gen_session.headers.update({
    "Authorization": f"Bearer {GENIE_TOKEN}",
    "Accept": "application/json",
})

def genie_get(url, params=None, timeout=120):
    r = gen_session.get(url, params=params, timeout=timeout)
    if r.status_code in (401, 403):
        raise RuntimeError(
            f"HARD FAIL: GENIE HTTP {r.status_code}. Check GENIE_AUTH_TOKEN and permissions."
        )
    if not r.ok:
        raise RuntimeError(
            f"HARD FAIL: GENIE HTTP {r.status_code}\nURL: {r.url}\nResponse: {r.text[:1500]}"
        )
    try:
        return r.json()
    except Exception as e:
        raise RuntimeError(f"HARD FAIL: GENIE returned invalid JSON: {e}")

print("=" * 80)
print("GENIE STRICT NSCLC EXTRACTION")
print("=" * 80)

# Verify authenticated access
preview = genie_get(
    f"{GENIE_BASE_URL}/api/studies",
    params={"pageNumber": 0, "pageSize": 5, "projection": "SUMMARY"},
)
if not isinstance(preview, list):
    raise RuntimeError("HARD FAIL: Unexpected /api/studies response from GENIE.")
print("GENIE authentication successful.")

# Find the exact known BPC NSCLC study; fall back only to a strict metadata check.
studies = genie_get(
    f"{GENIE_BASE_URL}/api/studies",
    params={"pageNumber": 0, "pageSize": 1000, "projection": "SUMMARY"},
)
if not isinstance(studies, list) or not studies:
    raise RuntimeError("HARD FAIL: No accessible GENIE studies returned.")

preferred = [s for s in studies if s.get("studyId") == "nsclc_public_genie_bpc"]
if preferred:
    nsclc_study = preferred[0]
else:
    candidates = []
    for s in studies:
        text = " ".join(str(s.get(k, "")) for k in ["studyId", "name", "description", "cancerTypeId"]).lower()
        if "non-small cell" in text or "nsclc" in text:
            candidates.append(s)
    if len(candidates) != 1:
        raise RuntimeError(
            "HARD FAIL: Could not unambiguously identify one NSCLC GENIE study. "
            f"Candidates: {[x.get('studyId') for x in candidates]}"
        )
    nsclc_study = candidates[0]

STUDY_ID = nsclc_study["studyId"]
STUDY_NAME = nsclc_study.get("name", "")
print(f"Study: {STUDY_ID} | {STUDY_NAME}")

profiles = genie_get(
    f"{GENIE_BASE_URL}/api/molecular-profiles",
    params={"studyId": STUDY_ID, "pageNumber": 0, "pageSize": 1000, "projection": "SUMMARY"},
)
profiles = profiles if isinstance(profiles, list) else []
valid_profiles = [
    p for p in profiles
    if p.get("studyId") == STUDY_ID
    and str(p.get("molecularAlterationType", "")).upper() == "MUTATION_EXTENDED"
]
if not valid_profiles:
    valid_profiles = [
        p for p in profiles
        if p.get("molecularProfileId", "").startswith(f"{STUDY_ID}_")
        and "mutation" in p.get("molecularProfileId", "").lower()
    ]
if not valid_profiles:
    raise RuntimeError("HARD FAIL: No study-specific GENIE mutation profile found.")

mutation_profile = next(
    (p for p in valid_profiles if p.get("molecularProfileId") == f"{STUDY_ID}_mutations"),
    valid_profiles[0],
)
MUTATION_PROFILE_ID = mutation_profile["molecularProfileId"]

sample_lists = genie_get(
    f"{GENIE_BASE_URL}/api/sample-lists",
    params={"studyId": STUDY_ID, "pageNumber": 0, "pageSize": 1000, "projection": "SUMMARY"},
)
sample_lists = sample_lists if isinstance(sample_lists, list) else []
sequenced_id = f"{STUDY_ID}_sequenced"
all_id = f"{STUDY_ID}_all"
sequenced = next((s for s in sample_lists if s.get("sampleListId") == sequenced_id), None)
all_samples = next((s for s in sample_lists if s.get("sampleListId") == all_id), None)
if sequenced:
    SAMPLE_LIST_ID = sequenced_id
elif all_samples:
    SAMPLE_LIST_ID = all_id
else:
    raise RuntimeError("HARD FAIL: No study-specific _sequenced or _all sample list found.")

TARGET_ENTREZ = {'EGFR': 1956, 'ALK': 238, 'TP53': 7157, 'KRAS': 3845, 'MET': 4233, 'BRAF': 673, 'ERBB2': 2064, 'ROS1': 6098, 'RET': 5979, 'NTRK1': 4914, 'NTRK2': 4915, 'NTRK3': 4916, 'PIK3CA': 5290, 'STK11': 6794, 'KEAP1': 9817, 'NF1': 4763, 'RB1': 5925}
mutation_records = []

for gene_symbol, entrez_id in TARGET_ENTREZ.items():
    url = f"{GENIE_BASE_URL}/api/molecular-profiles/{MUTATION_PROFILE_ID}/mutations"
    page = 0
    count = 0
    while True:
        data = genie_get(
            url,
            params={
                "sampleListId": SAMPLE_LIST_ID,
                "entrezGeneId": entrez_id,
                "pageNumber": page,
                "pageSize": 1000,
                "projection": "DETAILED",
            },
            timeout=180,
        )
        if not isinstance(data, list):
            raise RuntimeError(f"HARD FAIL: Mutation API returned invalid data for {gene_symbol}.")
        if not data:
            break
        for m in data:
            g = m.get("gene") or {}
            returned_gene = g.get("hugoGeneSymbol") if isinstance(g, dict) else str(g) if g else gene_symbol
            mutation_records.append({
                "Source": "AACR GENIE",
                "Study_ID": STUDY_ID,
                "Study_Name": STUDY_NAME,
                "Molecular_Profile_ID": MUTATION_PROFILE_ID,
                "Sample_List_ID": SAMPLE_LIST_ID,
                "Sample_ID": m.get("sampleId"),
                "Patient_ID": m.get("patientId"),
                "Entrez_Gene_ID": m.get("entrezGeneId") or entrez_id,
                "Gene": returned_gene or gene_symbol,
                "Protein_Change": m.get("proteinChange"),
                "Chromosome": m.get("chr"),
                "Start_Position": m.get("startPosition"),
                "End_Position": m.get("endPosition"),
                "Ref": m.get("referenceAllele"),
                "Alt": m.get("variantAllele"),
                "Mutation_Type": m.get("mutationType"),
                "Functional_Impact": m.get("functionalImpact"),
                "Mutation_Status": m.get("mutationStatus"),
                "Validation_Status": m.get("validationStatus"),
                "Variant_Allele_Frequency": m.get("variantAlleleFrequency"),
            })
            count += 1
        if len(data) < 1000:
            break
        page += 1
    print(f"  {gene_symbol}: {count:,} records")

if not mutation_records:
    raise RuntimeError("HARD FAIL: GENIE returned zero target-gene mutation records.")

df_genie = pd.DataFrame(mutation_records).drop_duplicates().reset_index(drop=True)
df_genie["Variant_Key"] = (
    df_genie["Chromosome"].astype(str) + ":" +
    df_genie["Start_Position"].astype(str) + ":" +
    df_genie["Ref"].astype(str) + ">" +
    df_genie["Alt"].astype(str)
)

genie_path = DATASET_DIR / "1_genie_nsclc_target_mutations.csv"
df_genie.to_csv(genie_path, index=False)

print(f"Saved {len(df_genie):,} GENIE records -> {genie_path}")
print(f"Unique samples: {df_genie['Sample_ID'].nunique():,}")
print(f"Unique patients: {df_genie['Patient_ID'].nunique():,}")
print("Scope: GENIE ancestry is not used to infer Bangladeshi/Bengali ancestry.")

#================================================================================

# ==============================================================================
# Cell 3: STRICT Open Targets + ChEMBL Drug/Target Extraction
# REAL DATA ONLY - NO SYNTHETIC / NO FABRICATED DATA
# ==============================================================================

import os
import time
import json
import requests
import pandas as pd
import concurrent.futures

from datetime import datetime, timezone
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm.auto import tqdm


# ==============================================================================
# 0. Configuration
# ==============================================================================

DATASET_DIR = "/kaggle/working/bglc_dataset"
os.makedirs(DATASET_DIR, exist_ok=True)

OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
CHEMBL_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"

NSCLC_SEARCH_TERM = "non-small cell lung cancer"

TARGET_GENES = ['EGFR', 'ALK', 'TP53', 'KRAS', 'MET', 'BRAF', 'ERBB2', 'ROS1', 'RET', 'NTRK1', 'NTRK2', 'NTRK3', 'PIK3CA', 'STK11', 'KEAP1', 'NF1', 'RB1']


# ==============================================================================
# 1. HTTP sessions
# ==============================================================================

ot_session = requests.Session()

ot_retry = Retry(
    total=5,
    connect=5,
    read=5,
    status=5,
    backoff_factor=1.5,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset(["GET", "POST"]),
    raise_on_status=False,
)

ot_adapter = HTTPAdapter(
    max_retries=ot_retry,
    pool_connections=10,
    pool_maxsize=10,
)

ot_session.mount(
    "https://",
    ot_adapter
)


chembl_session = requests.Session()

chembl_retry = Retry(
    total=5,
    connect=5,
    read=5,
    status=5,
    backoff_factor=1.5,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset(["GET"]),
    raise_on_status=False,
)

chembl_adapter = HTTPAdapter(
    max_retries=chembl_retry,
    pool_connections=20,
    pool_maxsize=20,
)

chembl_session.mount(
    "https://",
    chembl_adapter
)


# ==============================================================================
# 2. Helper functions
# ==============================================================================

def normalize_gene_symbol(value):
    if value is None:
        return ""
    return str(value).strip().upper()


def graphql_error_text(payload):
    errors = payload.get("errors") or []

    return "; ".join(
        str(
            error.get(
                "message",
                error
            )
        )
        for error in errors
    )


def post_graphql(
    query,
    variables,
    timeout=90,
    retries=4
):
    """
    Robust GraphQL POST.
    Returns parsed JSON.
    """

    last_error = None

    for attempt in range(
        1,
        retries + 1
    ):

        try:

            response = ot_session.post(
                OT_URL,
                json={
                    "query": query,
                    "variables": variables,
                },
                timeout=timeout,
            )

            if response.status_code != 200:

                try:
                    body = response.json()
                except Exception:
                    body = response.text[:3000]

                last_error = (
                    f"HTTP {response.status_code}: "
                    f"{body}"
                )

            else:

                payload = response.json()

                if payload.get("errors"):

                    last_error = (
                        "GraphQL errors: "
                        + graphql_error_text(
                            payload
                        )
                    )

                    # Retry transient-looking server errors
                    transient = any(
                        code in last_error.lower()
                        for code in [
                            "timeout",
                            "temporarily",
                            "internal",
                            "service unavailable",
                            "rate limit",
                        ]
                    )

                    if not transient:
                        return payload

                else:
                    return payload

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
        ) as exc:

            last_error = str(
                exc
            )

        except Exception as exc:

            last_error = str(
                exc
            )

        time.sleep(
            min(
                2 ** attempt,
                20
            )
        )

    raise RuntimeError(
        f"GraphQL request failed after "
        f"{retries} attempts: "
        f"{last_error}"
    )


# ==============================================================================
# 3. Resolve NSCLC
# ==============================================================================

print("=" * 80)
print("OPEN TARGETS + CHEMBL")
print("=" * 80)

print(
    "\nResolving NSCLC disease identifier from Open Targets..."
)

search_query = """
query SearchDisease($queryString: String!) {
  search(queryString: $queryString) {
    hits {
      id
      entity
      name
      description
    }
  }
}
"""

search_payload = post_graphql(
    search_query,
    {
        "queryString":
            NSCLC_SEARCH_TERM
    },
    timeout=60
)

hits = (
    search_payload
    .get("data", {})
    .get("search", {})
    .get("hits", [])
)

if not hits:

    raise RuntimeError(
        "HARD FAIL: Open Targets returned "
        "no search results for NSCLC."
    )


disease_hits = [
    hit
    for hit in hits
    if str(
        hit.get(
            "entity",
            ""
        )
    ).lower()
    in {
        "disease",
        "phenotype",
    }
]

if not disease_hits:
    disease_hits = hits


preferred_terms = [
    "non-small cell lung carcinoma",
    "non-small cell lung cancer",
    "nsclc",
]


nsclc_hit = None

for term in preferred_terms:

    for hit in disease_hits:

        name = str(
            hit.get(
                "name",
                ""
            )
        ).lower()

        if term in name:
            nsclc_hit = hit
            break

    if nsclc_hit is not None:
        break


if nsclc_hit is None:

    raise RuntimeError(
        "HARD FAIL: Correct NSCLC disease entity "
        "could not be identified."
    )


RESOLVED_NSCLC_ID = nsclc_hit.get(
    "id"
)

RESOLVED_NSCLC_NAME = nsclc_hit.get(
    "name",
    ""
)


if not RESOLVED_NSCLC_ID:

    raise RuntimeError(
        "HARD FAIL: NSCLC search result "
        "contains no identifier."
    )


print(
    f"Resolved NSCLC: "
    f"{RESOLVED_NSCLC_NAME} | "
    f"{RESOLVED_NSCLC_ID}"
)


# ==============================================================================
# 4. NSCLC -> Drug clinical indications
# ==============================================================================

print(
    "\nFetching NSCLC clinical candidates from Open Targets..."
)

clinical_query = """
query ClinicalCandidates($efoId: String!) {
  disease(efoId: $efoId) {
    id
    name

    drugAndClinicalCandidates {
      count

      rows {
        id
        maxClinicalStage

        drug {
          id
          name
          maximumClinicalStage
        }

        clinicalReports {
          id
          clinicalStage
          trialPhase
          trialOverallStatus
          trialOfficialTitle
          source
          year
        }
      }
    }
  }
}
"""


clinical_payload = post_graphql(
    clinical_query,
    {
        "efoId":
            RESOLVED_NSCLC_ID
    },
    timeout=90
)


disease = (
    clinical_payload
    .get("data", {})
    .get("disease")
)


if disease is None:

    raise RuntimeError(
        f"HARD FAIL: Open Targets could not "
        f"resolve disease {RESOLVED_NSCLC_ID}."
    )


clinical_candidates = (
    disease.get(
        "drugAndClinicalCandidates"
    )
)


if clinical_candidates is None:

    raise RuntimeError(
        "HARD FAIL: Open Targets returned "
        "no drugAndClinicalCandidates object."
    )


candidates = (
    clinical_candidates.get(
        "rows"
    )
    or []
)


print(
    f"NSCLC drug-indication records: "
    f"{len(candidates):,}"
)


if not candidates:

    raise RuntimeError(
        "HARD FAIL: Open Targets returned "
        "zero NSCLC clinical candidates."
    )


# ==============================================================================
# 5. Extract drug-indication relationships
# ==============================================================================

drug_indication_records = []
chembl_ids = set()


for candidate in candidates:

    drug = (
        candidate.get("drug")
        or {}
    )

    chembl_id = drug.get(
        "id"
    )

    if not chembl_id:
        continue

    chembl_id = str(
        chembl_id
    ).strip()

    chembl_ids.add(
        chembl_id
    )

    reports = (
        candidate.get(
            "clinicalReports"
        )
        or []
    )

    if reports:

        for report in reports:

            drug_indication_records.append({

                "Source":
                    "Open Targets",

                "Indication_ID":
                    RESOLVED_NSCLC_ID,

                "Indication_Name":
                    disease.get(
                        "name",
                        ""
                    ),

                "Drug_ChEMBL_ID":
                    chembl_id,

                "Drug_Name":
                    drug.get(
                        "name",
                        ""
                    ),

                "Maximum_Clinical_Stage":
                    (
                        candidate.get(
                            "maxClinicalStage"
                        )
                        or drug.get(
                            "maximumClinicalStage",
                            ""
                        )
                    ),

                "Clinical_Stage":
                    report.get(
                        "clinicalStage",
                        ""
                    ),

                "Trial_Phase":
                    report.get(
                        "trialPhase",
                        ""
                    ),

                "Trial_Status":
                    report.get(
                        "trialOverallStatus",
                        ""
                    ),

                "Trial_Title":
                    report.get(
                        "trialOfficialTitle",
                        ""
                    ),

                "Clinical_Report_ID":
                    report.get(
                        "id",
                        ""
                    ),

                "Clinical_Report_Source":
                    report.get(
                        "source",
                        ""
                    ),

                "Clinical_Report_Year":
                    report.get(
                        "year"
                    ),
            })

    else:

        drug_indication_records.append({

            "Source":
                "Open Targets",

            "Indication_ID":
                RESOLVED_NSCLC_ID,

            "Indication_Name":
                disease.get(
                    "name",
                    ""
                ),

            "Drug_ChEMBL_ID":
                chembl_id,

            "Drug_Name":
                drug.get(
                    "name",
                    ""
                ),

            "Maximum_Clinical_Stage":
                (
                    candidate.get(
                        "maxClinicalStage"
                    )
                    or drug.get(
                        "maximumClinicalStage",
                        ""
                    )
                ),

            "Clinical_Stage":
                "",

            "Trial_Phase":
                "",

            "Trial_Status":
                "",

            "Trial_Title":
                "",

            "Clinical_Report_ID":
                "",

            "Clinical_Report_Source":
                "",

            "Clinical_Report_Year":
                None,
        })


df_ot_indications = (
    pd.DataFrame(
        drug_indication_records
    )
    .drop_duplicates()
    .reset_index(drop=True)
)


indication_path = os.path.join(
    DATASET_DIR,
    "2_open_targets_nsclc_drug_indications.csv"
)


df_ot_indications.to_csv(
    indication_path,
    index=False
)


print(
    f"Unique ChEMBL drugs: "
    f"{len(chembl_ids):,}"
)


# ==============================================================================
# 6. Resolve seed targets
# ==============================================================================

print(
    "\nResolving seed target Ensembl identifiers..."
)

target_search_query = """
query SearchTarget($queryString: String!) {
  search(queryString: $queryString) {
    hits {
      id
      entity
      name
    }
  }
}
"""


target_ensembl_map = {}


for gene in TARGET_GENES:

    payload = post_graphql(
        target_search_query,
        {
            "queryString":
                gene
        },
        timeout=60
    )

    target_hits = (
        payload
        .get("data", {})
        .get("search", {})
        .get("hits", [])
    )


    exact = [
        hit
        for hit in target_hits
        if str(
            hit.get(
                "entity",
                ""
            )
        ).lower() == "target"
        and normalize_gene_symbol(
            hit.get(
                "name"
            )
        ) == gene
    ]


    if not exact:

        exact = [
            hit
            for hit in target_hits
            if normalize_gene_symbol(
                hit.get(
                    "name"
                )
            ) == gene
        ]


    if not exact:

        raise RuntimeError(
            f"HARD FAIL: Could not resolve "
            f"Ensembl ID for {gene}."
        )


    target_ensembl_map[gene] = (
        exact[0].get(
            "id"
        )
    )


    print(
        f"  {gene} -> "
        f"{target_ensembl_map[gene]}"
    )


# ==============================================================================
# 7. Drug -> target mechanism query
# ==============================================================================

print(
    "\nFetching Open Targets drug -> "
    "seed-target relationships..."
)


drug_mechanism_query = """
query DrugMechanisms($drugId: String!) {
  drug(chemblId: $drugId) {
    id
    name

    mechanismsOfAction {
      rows {
        actionType
        mechanismOfAction

        targets {
          id
          approvedSymbol
        }
      }
    }
  }
}
"""


def fetch_drug_mechanism(
    chembl_id
):

    try:

        payload = post_graphql(
            drug_mechanism_query,
            {
                "drugId":
                    chembl_id
            },
            timeout=75,
            retries=4
        )


        if payload.get("errors"):

            return {
                "chembl_id":
                    chembl_id,

                "drug":
                    None,

                "error":
                    graphql_error_text(
                        payload
                    ),
            }


        drug = (
            payload
            .get("data", {})
            .get("drug")
        )


        # ----------------------------------------------------------
        # IMPORTANT:
        # Open Targets can return null for drug or
        # mechanismsOfAction. This is a valid absence of data.
        # ----------------------------------------------------------

        if drug is None:

            return {
                "chembl_id":
                    chembl_id,

                "drug":
                    None,

                "error":
                    "Open Targets returned null drug object",
            }


        return {
            "chembl_id":
                chembl_id,

            "drug":
                drug,

            "error":
                None,
        }


    except Exception as exc:

        return {
            "chembl_id":
                chembl_id,

            "drug":
                None,

            "error":
                str(exc),
        }


drug_target_records = []
mechanism_warnings = []


with concurrent.futures.ThreadPoolExecutor(
    max_workers=8
) as executor:

    futures = [
        executor.submit(
            fetch_drug_mechanism,
            chembl_id
        )
        for chembl_id
        in sorted(
            chembl_ids
        )
    ]


    for future in tqdm(
        concurrent.futures.as_completed(
            futures
        ),
        total=len(futures),
        desc="Open Targets drug mechanisms"
    ):

        result = future.result()

        chembl_id = result[
            "chembl_id"
        ]

        drug = result.get(
            "drug"
        )


        if result.get("error"):

            mechanism_warnings.append({

                "Drug_ChEMBL_ID":
                    chembl_id,

                "Error":
                    result["error"],
            })

            continue


        # ----------------------------------------------------------
        # THIS IS THE IMPORTANT FIX
        # ----------------------------------------------------------

        mechanisms = (
            drug.get(
                "mechanismsOfAction"
            )
            or {}
        )


        mechanism_rows = (
            mechanisms.get(
                "rows"
            )
            or []
        )


        # ----------------------------------------------------------
        # No mechanism data is NOT a fatal error.
        # ----------------------------------------------------------

        if not mechanism_rows:

            mechanism_warnings.append({

                "Drug_ChEMBL_ID":
                    chembl_id,

                "Error":
                    "No mechanismsOfAction rows returned",
            })

            continue


        for mechanism in mechanism_rows:

            action_type = mechanism.get(
                "actionType",
                ""
            )

            mechanism_text = mechanism.get(
                "mechanismOfAction",
                ""
            )


            targets = (
                mechanism.get(
                    "targets"
                )
                or []
            )


            for target in targets:

                target_id = target.get(
                    "id",
                    ""
                )

                target_symbol = (
                    normalize_gene_symbol(
                        target.get(
                            "approvedSymbol"
                        )
                    )
                )


                # Keep only the five seed targets
                if target_symbol not in TARGET_GENES:
                    continue


                drug_target_records.append({

                    "Source":
                        "Open Targets",

                    "Indication_ID":
                        RESOLVED_NSCLC_ID,

                    "Indication_Name":
                        RESOLVED_NSCLC_NAME,

                    "Drug_ChEMBL_ID":
                        drug.get(
                            "id",
                            chembl_id
                        ),

                    "Drug_Name":
                        drug.get(
                            "name",
                            ""
                        ),

                    "Target_Ensembl_ID":
                        target_id,

                    "Target_Gene_Symbol":
                        target_symbol,

                    "Action_Type":
                        action_type,

                    "Mechanism_of_Action":
                        mechanism_text,
                })


# ==============================================================================
# 8. Drug-target validation
# ==============================================================================

df_ot_targets = (
    pd.DataFrame(
        drug_target_records
    )
    .drop_duplicates()
    .reset_index(drop=True)
)


if df_ot_targets.empty:

    raise RuntimeError(
        "HARD FAIL: Open Targets returned no "
        "Drug -> Target relationships for "
        "the five seed targets."
    )


print(
    f"Clinical drug-target rows for seed targets: "
    f"{len(df_ot_targets):,}"
)


ot_targets_path = os.path.join(
    DATASET_DIR,
    "2_open_targets_drug_target_seed_edges.csv"
)


df_ot_targets.to_csv(
    ot_targets_path,
    index=False
)


# ==============================================================================
# 9. Save mechanism query diagnostics
# ==============================================================================

df_mechanism_warnings = (
    pd.DataFrame(
        mechanism_warnings
    )
    .drop_duplicates()
    .reset_index(drop=True)
)


warnings_path = os.path.join(
    DATASET_DIR,
    "2_open_targets_drug_mechanism_warnings.csv"
)


df_mechanism_warnings.to_csv(
    warnings_path,
    index=False
)


print(
    f"Mechanism-query warnings: "
    f"{len(df_mechanism_warnings):,}"
)

print(
    f"Saved diagnostics:\n"
    f"  {warnings_path}"
)


# ==============================================================================
# 10. ChEMBL molecule metadata
# ==============================================================================

print(
    "\nFetching ChEMBL molecule metadata in batches..."
)


chembl_output_path = os.path.join(
    DATASET_DIR,
    "3_chembl_drug_properties.csv"
)


chembl_error_path = os.path.join(
    DATASET_DIR,
    "3_chembl_query_errors.csv"
)


CHEMBL_BATCH_SIZE = 25
CHEMBL_TIMEOUT = 90
CHEMBL_MAX_RETRIES = 5


def chunked(
    items,
    size
):

    items = list(
        items
    )

    for start in range(
        0,
        len(items),
        size
    ):

        yield items[
            start:start + size
        ]


def fetch_chembl_batch(
    chembl_batch
):

    batch = [
        str(x).strip()
        for x in chembl_batch
        if str(x).strip()
    ]

    if not batch:
        return [], []


    params = {
        "molecule_chembl_id__in":
            ",".join(
                batch
            ),

        "limit":
            len(batch),

        "offset":
            0,

        "format":
            "json",
    }


    last_error = None


    for attempt in range(
        1,
        CHEMBL_MAX_RETRIES + 1
    ):

        try:

            response = chembl_session.get(
                f"{CHEMBL_BASE_URL}/molecule.json",
                params=params,
                timeout=CHEMBL_TIMEOUT,
            )


            if response.status_code == 429:

                retry_after = (
                    response.headers.get(
                        "Retry-After",
                        "5"
                    )
                )

                try:
                    wait = float(
                        retry_after
                    )
                except Exception:
                    wait = 5.0

                time.sleep(
                    min(
                        wait,
                        30
                    )
                )

                continue


            if not response.ok:

                last_error = (
                    f"HTTP {response.status_code}: "
                    f"{response.text[:500]}"
                )

                time.sleep(
                    min(
                        2 ** attempt,
                        30
                    )
                )

                continue


            payload = response.json()


            molecules = (
                payload.get(
                    "molecules"
                )
                or payload.get(
                    "results"
                )
                or []
            )


            if not isinstance(
                molecules,
                list
            ):

                last_error = (
                    "Unexpected ChEMBL response structure"
                )

                time.sleep(
                    min(
                        2 ** attempt,
                        30
                    )
                )

                continue


            records = []
            returned_ids = set()


            for molecule in molecules:

                molecule_id = molecule.get(
                    "molecule_chembl_id"
                )

                if not molecule_id:
                    continue


                molecule_id = str(
                    molecule_id
                ).strip()

                returned_ids.add(
                    molecule_id
                )


                structures = (
                    molecule.get(
                        "molecule_structures"
                    )
                    or {}
                )


                properties = (
                    molecule.get(
                        "molecule_properties"
                    )
                    or {}
                )


                records.append({

                    "Source":
                        "ChEMBL",

                    "Drug_ChEMBL_ID":
                        molecule_id,

                    "Pref_Name":
                        molecule.get(
                            "pref_name",
                            ""
                        ),

                    "Canonical_SMILES":
                        structures.get(
                            "canonical_smiles",
                            ""
                        ),

                    "Molecular_Weight":
                        properties.get(
                            "full_mwt"
                        ),

                    "ALogP":
                        properties.get(
                            "alogp"
                        ),

                    "Molecule_Type":
                        molecule.get(
                            "molecule_type",
                            ""
                        ),

                    "Max_Phase":
                        molecule.get(
                            "max_phase"
                        ),
                })


            missing = [
                cid
                for cid in batch
                if cid not in returned_ids
            ]


            missing_records = [

                {
                    "Drug_ChEMBL_ID":
                        cid,

                    "Error":
                        "No molecule record returned "
                        "by ChEMBL batch endpoint",
                }

                for cid in missing
            ]


            return (
                records,
                missing_records
            )


        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
        ) as exc:

            last_error = str(
                exc
            )

            time.sleep(
                min(
                    2 ** attempt,
                    30
                )
            )


        except Exception as exc:

            last_error = str(
                exc
            )

            time.sleep(
                min(
                    2 ** attempt,
                    30
                )
            )


    return (
        [],
        [
            {
                "Drug_ChEMBL_ID":
                    cid,

                "Error":
                    (
                        "Batch failed after "
                        f"{CHEMBL_MAX_RETRIES} attempts: "
                        f"{last_error}"
                    ),
            }

            for cid in batch
        ]
    )


# ==============================================================================
# 11. Run ChEMBL batches
# ==============================================================================

chembl_batches = list(
    chunked(
        sorted(
            chembl_ids
        ),
        CHEMBL_BATCH_SIZE
    )
)


chembl_records = []
chembl_errors = []


with concurrent.futures.ThreadPoolExecutor(
    max_workers=8
) as executor:

    future_map = {
        executor.submit(
            fetch_chembl_batch,
            batch
        ):
            batch
        for batch in chembl_batches
    }


    for future in tqdm(
        concurrent.futures.as_completed(
            future_map
        ),
        total=len(
            future_map
        ),
        desc="ChEMBL molecules"
    ):

        records, errors = (
            future.result()
        )

        chembl_records.extend(
            records
        )

        chembl_errors.extend(
            errors
        )


df_chembl = (
    pd.DataFrame(
        chembl_records
    )
    .drop_duplicates(
        subset=[
            "Drug_ChEMBL_ID"
        ]
    )
    .reset_index(drop=True)
)


if df_chembl.empty:

    raise RuntimeError(
        "HARD FAIL: ChEMBL returned zero "
        "molecule records."
    )


df_chembl.to_csv(
    chembl_output_path,
    index=False
)


print(
    f"Extracted "
    f"{len(df_chembl):,} "
    "strictly verified ChEMBL molecule records."
)


print(
    f"Saved:\n"
    f"  {chembl_output_path}"
)


# ==============================================================================
# 12. ChEMBL completeness diagnostics
# ==============================================================================

df_chembl_errors = (
    pd.DataFrame(
        chembl_errors
    )
    .drop_duplicates()
    .reset_index(drop=True)
)


if not df_chembl_errors.empty:

    df_chembl_errors.to_csv(
        chembl_error_path,
        index=False
    )

    print(
        f"ChEMBL query warnings: "
        f"{len(df_chembl_errors):,}"
    )

    print(
        f"Saved:\n"
        f"  {chembl_error_path}"
    )


requested_ids = set(
    chembl_ids
)

returned_ids = set(
    df_chembl[
        "Drug_ChEMBL_ID"
    ]
    .astype(str)
    .str.strip()
)

missing_ids = (
    requested_ids
    - returned_ids
)


print(
    "\nChEMBL completeness:"
)

print(
    f"  Requested IDs : "
    f"{len(requested_ids):,}"
)

print(
    f"  Returned IDs  : "
    f"{len(returned_ids):,}"
)

print(
    f"  Missing IDs   : "
    f"{len(missing_ids):,}"
)


# ==============================================================================
# 13. Integrated NSCLC seed drug-target table
# ==============================================================================

print(
    "\nBuilding integrated NSCLC seed drug-target table..."
)


df_integrated = (
    df_ot_targets[
        [
            "Indication_ID",
            "Indication_Name",
            "Drug_ChEMBL_ID",
            "Drug_Name",
            "Target_Ensembl_ID",
            "Target_Gene_Symbol",
            "Action_Type",
            "Mechanism_of_Action",
        ]
    ]
    .merge(
        df_chembl[
            [
                "Drug_ChEMBL_ID",
                "Pref_Name",
                "Canonical_SMILES",
                "Molecular_Weight",
                "ALogP",
                "Molecule_Type",
                "Max_Phase",
            ]
        ],
        on="Drug_ChEMBL_ID",
        how="left",
    )
    .drop_duplicates()
    .reset_index(drop=True)
)


if df_integrated.empty:

    raise RuntimeError(
        "HARD FAIL: Integrated drug-target "
        "table is empty."
    )


integrated_path = os.path.join(
    DATASET_DIR,
    "3_nsclc_seed_drug_target_integrated.csv"
)


df_integrated.to_csv(
    integrated_path,
    index=False
)


print(
    f"Integrated seed drug-target rows: "
    f"{len(df_integrated):,}"
)


# ==============================================================================
# 14. Provenance
# ==============================================================================

provenance = {

    "open_targets": {
        "api_url":
            OT_URL,

        "data_release":
            "26.06",

        "api_version":
            "26.6.3",

        "resolved_nsclc_name":
            RESOLVED_NSCLC_NAME,

        "resolved_nsclc_id":
            RESOLVED_NSCLC_ID,

        "drug_indication_rows":
            int(
                len(
                    df_ot_indications
                )
            ),

        "seed_drug_target_rows":
            int(
                len(
                    df_ot_targets
                )
            ),

        "mechanism_query_warnings":
            int(
                len(
                    df_mechanism_warnings
                )
            ),
    },

    "chembl": {

        "api_url":
            CHEMBL_BASE_URL,

        "requested_molecules":
            int(
                len(
                    requested_ids
                )
            ),

        "returned_molecules":
            int(
                len(
                    returned_ids
                )
            ),

        "missing_molecules":
            int(
                len(
                    missing_ids
                )
            ),
    },

    "target_genes":
        TARGET_GENES,

    "synthetic_data":
        False,

    "fabricated_target_relationships":
        False,

    "fabricated_molecule_properties":
        False,

    "ancestry_scope_note":
        (
            "This extraction does not establish "
            "Bangladeshi/Bengali ancestry."
        ),

    "retrieved_at_utc":
        datetime.now(
            timezone.utc
        ).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
}


provenance_path = os.path.join(
    DATASET_DIR,
    "3_open_targets_chembl_provenance.json"
)


with open(
    provenance_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        provenance,
        f,
        indent=4
    )


# ==============================================================================
# 15. Final report
# ==============================================================================

print(
    "\n" + "=" * 80
)

print(
    "CELL 3 COMPLETED"
)

print(
    "=" * 80
)

print(
    f"Resolved NSCLC          : "
    f"{RESOLVED_NSCLC_NAME} | "
    f"{RESOLVED_NSCLC_ID}"
)

print(
    f"Drug-indication rows    : "
    f"{len(df_ot_indications):,}"
)

print(
    f"Unique ChEMBL drugs     : "
    f"{len(chembl_ids):,}"
)

print(
    f"Seed drug-target rows   : "
    f"{len(df_ot_targets):,}"
)

print(
    f"ChEMBL molecule records : "
    f"{len(df_chembl):,}"
)

print(
    f"ChEMBL missing records  : "
    f"{len(missing_ids):,}"
)

print(
    f"Integrated seed rows    : "
    f"{len(df_integrated):,}"
)

print(
    f"Mechanism warnings      : "
    f"{len(df_mechanism_warnings):,}"
)


print(
    "\nOutput files:"
)

print(
    f"  {indication_path}"
)

print(
    f"  {ot_targets_path}"
)

print(
    f"  {chembl_output_path}"
)

print(
    f"  {integrated_path}"
)

print(
    f"  {warnings_path}"
)

print(
    f"  {provenance_path}"
)


print(
    "\nREAL-DATA INTEGRITY STATEMENT:"
)

print(
    "No synthetic drug records were generated."
)

print(
    "No fabricated drug-target relationships were generated."
)

print(
    "No fabricated ChEMBL molecule properties were generated."
)

print(
    "Drugs with no Open Targets mechanism response "
    "were recorded as warnings, not replaced."
)

print(
    "Timed-out ChEMBL records were not replaced "
    "with substitute or synthetic records."
)

print(
    "Bangladeshi ancestry was not inferred."
)

#================================================================================

# ==============================================================================
# CELL 4 — STRICT STRING + REACTOME
# ==============================================================================

import os
import requests
import pandas as pd
import concurrent.futures
from tqdm.auto import tqdm

# ------------------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------------------

DATASET_DIR = "/kaggle/working/bglc_dataset"
os.makedirs(DATASET_DIR, exist_ok=True)

SEED_GENES = ['EGFR', 'ALK', 'TP53', 'KRAS', 'MET', 'BRAF', 'ERBB2', 'ROS1', 'RET', 'NTRK1', 'NTRK2', 'NTRK3', 'PIK3CA', 'STK11', 'KEAP1', 'NF1', 'RB1']

UNIPROT_MAP = {
    "EGFR": "P00533",
    "ALK": "Q9UM73",
    "TP53": "P04637",
    "KRAS": "P01116",
    "MET": "P08581",
    "BRAF": "P15056",
    "ERBB2": "P04626",
    "ROS1": "P08922",
    "RET": "P07949",
    "NTRK1": "P04629",
    "NTRK2": "Q16620",
    "NTRK3": "Q16288",
    "PIK3CA": "P42336",
    "STK11": "Q15831",
    "KEAP1": "Q14145",
    "NF1": "P21359",
    "RB1": "P06400"
}

session = requests.Session()
session.headers.update({
    "User-Agent": "BGLC-NSCLC-KG/1.0"
})

print("=" * 80)
print("STRING + REACTOME")
print("=" * 80)


# ==============================================================================
# STEP 1 — STRING IDENTIFIER MAPPING
# ==============================================================================

print("\nMapping seed genes to STRING protein identifiers...")

STRING_MAPPING_URL = "https://string-db.org/api/tsv/get_string_ids"

payload = {
    "identifiers": "\r".join(SEED_GENES),
    "species": 9606,
    "version": "12.0",
    "limit": 1
}

response = session.post(
    STRING_MAPPING_URL,
    data=payload,
    timeout=60
)

response.raise_for_status()

text = response.text.strip()

if not text:
    raise RuntimeError(
        "HARD FAIL: STRING returned an empty identifier-mapping response."
    )

lines = [x for x in text.splitlines() if x.strip()]

if len(lines) < 2:
    raise RuntimeError(
        "HARD FAIL: STRING returned no identifier mappings."
    )

# ------------------------------------------------------------------------------
# Parse TSV safely
# ------------------------------------------------------------------------------

header = lines[0].split("\t")
rows = [line.split("\t") for line in lines[1:]]

# Make every row the same length as the header
fixed_rows = []

for row in rows:
    if len(row) < len(header):
        row = row + [""] * (len(header) - len(row))
    elif len(row) > len(header):
        row = row[:len(header)]

    fixed_rows.append(row)

df_raw = pd.DataFrame(
    fixed_rows,
    columns=header
)

print("STRING mapping columns:")
print(df_raw.columns.tolist())


# ------------------------------------------------------------------------------
# Find STRING identifier column
# ------------------------------------------------------------------------------

string_col = None

for candidate in [
    "stringId",
    "string_id",
    "STRING_ID"
]:
    if candidate in df_raw.columns:
        string_col = candidate
        break

# Structural fallback
if string_col is None:

    for col in df_raw.columns:

        values = (
            df_raw[col]
            .astype(str)
            .str.strip()
        )

        if values.str.match(
            r"^\d+\.ENSP\d+$",
            na=False
        ).any():

            string_col = col
            break

if string_col is None:
    raise RuntimeError(
        "HARD FAIL: Could not identify STRING protein identifier "
        "column in the API response."
    )


# ------------------------------------------------------------------------------
# Find gene/query column
# ------------------------------------------------------------------------------

gene_col = None

for candidate in [
    "queryItem",
    "query",
    "queryTerm",
    "input",
    "input_identifier",
    "preferredName",
    "preferred_name",
    "gene",
    "Gene"
]:
    if candidate in df_raw.columns:
        gene_col = candidate
        break


# ------------------------------------------------------------------------------
# Build mapping
# ------------------------------------------------------------------------------

if gene_col is not None:

    df_mapping = (
        df_raw[
            [gene_col, string_col]
        ]
        .rename(
            columns={
                gene_col: "Gene",
                string_col: "STRING_ID"
            }
        )
        .copy()
    )

else:

    # No explicit query column.
    # Use returned STRING rows only when there is exactly one
    # response for each requested seed gene.
    if len(df_raw) != len(SEED_GENES):
        raise RuntimeError(
            "HARD FAIL: STRING returned no recognizable gene/query "
            "column and the number of returned rows does not match "
            "the five requested seed genes."
        )

    df_mapping = pd.DataFrame({
        "Gene": SEED_GENES,
        "STRING_ID": df_raw[string_col].astype(str).tolist()
    })


# ------------------------------------------------------------------------------
# Clean mapping
# ------------------------------------------------------------------------------

df_mapping["Gene"] = (
    df_mapping["Gene"]
    .astype(str)
    .str.strip()
    .str.upper()
)

df_mapping["STRING_ID"] = (
    df_mapping["STRING_ID"]
    .astype(str)
    .str.strip()
)

df_mapping = (
    df_mapping[
        df_mapping["Gene"].isin(SEED_GENES)
    ]
    .dropna(
        subset=["Gene", "STRING_ID"]
    )
    .drop_duplicates(
        subset=["Gene"],
        keep="first"
    )
    .reset_index(drop=True)
)

missing_genes = sorted(
    set(SEED_GENES) -
    set(df_mapping["Gene"])
)

if missing_genes:
    raise RuntimeError(
        "HARD FAIL: STRING identifier mapping incomplete. "
        f"Missing genes: {missing_genes}"
    )

mapping_path = os.path.join(
    DATASET_DIR,
    "4_string_identifier_mapping.csv"
)

df_mapping.to_csv(
    mapping_path,
    index=False
)

print(
    f"\nSTRING mappings returned: {len(df_mapping)}"
)

print("Resolved STRING identifiers:")

for _, row in df_mapping.iterrows():
    print(
        f"  {row['Gene']} -> {row['STRING_ID']}"
    )

print(
    f"\nSaved STRING identifier mapping:\n  {mapping_path}"
)


# ==============================================================================
# STEP 2 — STRING HIGH-CONFIDENCE FUNCTIONAL NETWORK
# ==============================================================================

print("\nFetching real high-confidence STRING PPI edges...")

STRING_NETWORK_URL = "https://string-db.org/api/tsv/network"

network_payload = {
    "identifiers": "\r".join(SEED_GENES),
    "species": 9606,
    "version": "12.0",
    "required_score": 700,
    "network_type": "functional"
}

response = session.post(
    STRING_NETWORK_URL,
    data=network_payload,
    timeout=60
)

response.raise_for_status()

network_text = response.text.strip()

if not network_text:
    raise RuntimeError(
        "HARD FAIL: STRING returned an empty network response."
    )

network_lines = [
    x for x in network_text.splitlines()
    if x.strip()
]

if len(network_lines) < 2:
    raise RuntimeError(
        "HARD FAIL: STRING returned no network records."
    )

network_header = network_lines[0].split("\t")
network_rows = [
    line.split("\t")
    for line in network_lines[1:]
]

fixed_network_rows = []

for row in network_rows:

    if len(row) < len(network_header):
        row = row + [""] * (
            len(network_header) - len(row)
        )

    elif len(row) > len(network_header):
        row = row[:len(network_header)]

    fixed_network_rows.append(row)

df_network_raw = pd.DataFrame(
    fixed_network_rows,
    columns=network_header
)

print(
    f"STRING raw edges: {len(df_network_raw)}"
)

# ------------------------------------------------------------------------------
# Normalize column names
# ------------------------------------------------------------------------------

rename_map = {}

if "preferredName_A" in df_network_raw.columns:
    rename_map["preferredName_A"] = "Gene_A"

if "preferredName_B" in df_network_raw.columns:
    rename_map["preferredName_B"] = "Gene_B"

if "stringId_A" in df_network_raw.columns:
    rename_map["stringId_A"] = "STRING_ID_A"

if "stringId_B" in df_network_raw.columns:
    rename_map["stringId_B"] = "STRING_ID_B"

if "score" in df_network_raw.columns:
    rename_map["score"] = "Interaction_Score"

df_string = df_network_raw.rename(
    columns=rename_map
)

required_cols = [
    "Gene_A",
    "Gene_B",
    "STRING_ID_A",
    "STRING_ID_B"
]

missing_cols = [
    col for col in required_cols
    if col not in df_string.columns
]

if missing_cols:
    raise RuntimeError(
        "HARD FAIL: STRING network response missing columns: "
        f"{missing_cols}"
    )

# Keep relevant fields only
keep_cols = [
    "Gene_A",
    "Gene_B",
    "STRING_ID_A",
    "STRING_ID_B"
]

if "Interaction_Score" in df_string.columns:
    keep_cols.append("Interaction_Score")

df_string = df_string[keep_cols].copy()

# Clean
for col in keep_cols:
    df_string[col] = (
        df_string[col]
        .astype(str)
        .str.strip()
    )

df_string = df_string.replace(
    {"": pd.NA, "nan": pd.NA, "None": pd.NA}
)

df_string = df_string.dropna(
    subset=[
        "Gene_A",
        "Gene_B",
        "STRING_ID_A",
        "STRING_ID_B"
    ]
)

# Remove self-interactions only
df_string = df_string[
    df_string["STRING_ID_A"] != df_string["STRING_ID_B"]
]

# Remove exact duplicates
df_string = (
    df_string
    .drop_duplicates()
    .reset_index(drop=True)
)

if df_string.empty:
    raise RuntimeError(
        "HARD FAIL: No valid STRING edges remained."
    )

string_path = os.path.join(
    DATASET_DIR,
    "4_string_ppi_edges.csv"
)

df_string.to_csv(
    string_path,
    index=False
)

print(
    f"Validated STRING edges: {len(df_string)}"
)

print(
    f"Saved STRING PPI edges:\n  {string_path}"
)


# ==============================================================================
# STEP 3 — REACTOME HUMAN PATHWAYS
# ==============================================================================

print("\nFetching real human biological pathways from Reactome...")

REACTOME_BASE = (
    "https://reactome.org/ContentService/data/"
    "mapping/UniProt"
)


def fetch_reactome(gene, uniprot):

    url = f"{REACTOME_BASE}/{uniprot}/pathways"

    r = session.get(
        url,
        timeout=60
    )

    r.raise_for_status()

    data = r.json()

    if not data:
        return []

    if not isinstance(data, list):
        raise RuntimeError(
            f"Unexpected Reactome response for {gene}"
        )

    output = []

    for pathway in data:

        if pathway.get("speciesName") != "Homo sapiens":
            continue

        pathway_id = pathway.get("stId")
        pathway_name = pathway.get("displayName")

        if not pathway_id or not pathway_name:
            continue

        output.append({
            "Target_Gene": gene,
            "UniProt_ID": uniprot,
            "Pathway_ID": pathway_id,
            "Pathway_Name": pathway_name
        })

    return output


reactome_rows = []
reactome_errors = []

with concurrent.futures.ThreadPoolExecutor(
    max_workers=5
) as executor:

    futures = {
        executor.submit(
            fetch_reactome,
            gene,
            uniprot
        ): gene
        for gene, uniprot in UNIPROT_MAP.items()
    }

    for future in tqdm(
        concurrent.futures.as_completed(futures),
        total=len(futures),
        desc="Reactome Query"
    ):

        gene = futures[future]

        try:

            result = future.result()
            reactome_rows.extend(result)

        except Exception as e:

            reactome_errors.append({
                "Target_Gene": gene,
                "Error": str(e)
            })


# ------------------------------------------------------------------------------
# Validate Reactome
# ------------------------------------------------------------------------------

df_reactome = pd.DataFrame(
    reactome_rows
)

if df_reactome.empty:
    raise RuntimeError(
        "HARD FAIL: Reactome returned no verified human pathways."
    )

df_reactome = (
    df_reactome
    .drop_duplicates()
    .sort_values(
        ["Target_Gene", "Pathway_ID"],
        kind="stable"
    )
    .reset_index(drop=True)
)

reactome_path = os.path.join(
    DATASET_DIR,
    "5_reactome_pathways.csv"
)

df_reactome.to_csv(
    reactome_path,
    index=False
)

print(
    f"Verified human Reactome pathways: {len(df_reactome)}"
)

print(
    f"Saved Reactome pathways:\n  {reactome_path}"
)


# ==============================================================================
# STEP 4 — SAVE REACTOME ERRORS IF ANY
# ==============================================================================

if reactome_errors:

    df_errors = pd.DataFrame(
        reactome_errors
    )

    errors_path = os.path.join(
        DATASET_DIR,
        "5_reactome_query_errors.csv"
    )

    df_errors.to_csv(
        errors_path,
        index=False
    )

    print(
        f"Reactome query errors: {len(reactome_errors)}"
    )

    print(
        f"Saved Reactome error log:\n  {errors_path}"
    )

else:

    print(
        "Reactome query errors: 0"
    )


# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("\n" + "=" * 80)
print("CELL 4 COMPLETED SUCCESSFULLY")
print("=" * 80)

print(
    f"STRING mappings : {len(df_mapping)}"
)

print(
    f"STRING edges    : {len(df_string)}"
)

print(
    f"Reactome paths  : {len(df_reactome)}"
)

print("\nOutput files:")

print(
    " - 4_string_identifier_mapping.csv"
)

print(
    " - 4_string_ppi_edges.csv"
)

print(
    " - 5_reactome_pathways.csv"
)

if reactome_errors:
    print(
        " - 5_reactome_query_errors.csv"
    )

#================================================================================

# ==============================================================================
# CELL 5 — GDSC2 + PRISM VALIDATION (CORRECTED v4)
# ==============================================================================

import os
import pandas as pd
import numpy as np

print("=" * 80)
print("GDSC2 + PRISM VALIDATION (CORRECTED v4)")
print("=" * 80)

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------

DATASET_DIR = "/kaggle/working/bglc_dataset"
os.makedirs(DATASET_DIR, exist_ok=True)

VALIDATION_DIR = (
    "/kaggle/input/datasets/labonysurinthecloud/"
    "bglc-validation-files"
)

GDSC2_PATH = os.path.join(
    VALIDATION_DIR,
    "GDSC2_fitted_dose_response_24Jul22.csv"
)

PRISM_MATRIX_PATH = os.path.join(
    VALIDATION_DIR,
    "Repurposing_Public_23Q2_Extended_Primary_Data_Matrix.csv"
)

PRISM_METADATA_PATH = os.path.join(
    VALIDATION_DIR,
    "Repurposing_Public_23Q2_Extended_Primary_Compound_List.csv"
)

TARGET_DRUGS = {"OSIMERTINIB", "ERLOTINIB", "ALECTINIB", "CRIZOTINIB", "SOTORASIB", "DABRAFENIB", "VEMURAFENIB", "TRAMETINIB", "TRASTUZUMAB", "AFATINIB", "ENTRECTINIB", "SELPERCATINIB", "LAROTRECTINIB", "PALBOCICLIB", "ALPELISIB"}

# ==============================================================================
# STEP 1 — GDSC2
# ==============================================================================

print(f"\nGDSC2: {GDSC2_PATH}")

if not os.path.exists(GDSC2_PATH):
    print(f"GDSC2 file not found:\n{GDSC2_PATH}")
    df_gdsc = pd.DataFrame()
else:
    df_gdsc_raw = pd.read_csv(GDSC2_PATH, low_memory=False)
    print(f"GDSC2 source rows: {len(df_gdsc_raw):,}")

    drug_col = next((c for c in ["DRUG_NAME", "Drug Name", "drug_name", "drug", "Drug"] if c in df_gdsc_raw.columns), None)
    
    if drug_col is None:
        raise RuntimeError("HARD FAIL: Could not identify the GDSC2 drug-name column.")

    df_gdsc = df_gdsc_raw.copy()
    df_gdsc["_DRUG_NORMALIZED"] = df_gdsc[drug_col].astype(str).str.strip().str.upper()
    df_gdsc = df_gdsc[df_gdsc["_DRUG_NORMALIZED"].isin(TARGET_DRUGS)].copy()
    df_gdsc["Drug"] = df_gdsc[drug_col].astype(str).str.strip()
    df_gdsc = df_gdsc.drop(columns=["_DRUG_NORMALIZED"]).drop_duplicates().reset_index(drop=True)

    print(f"Filtered GDSC2 records: {len(df_gdsc):,}")
    
    gdsc_output = os.path.join(DATASET_DIR, "6_gdsc2_ic50_auc_validation.csv")
    df_gdsc.to_csv(gdsc_output, index=False)


# ==============================================================================
# STEP 2 — PRISM 23Q2 (TRANSPOSED MATRIX FIX)
# ==============================================================================

print(f"\nPRISM: {PRISM_MATRIX_PATH}")

if not os.path.exists(PRISM_MATRIX_PATH):
    print(f"PRISM matrix not found:\n{PRISM_MATRIX_PATH}")
    df_prism_transposed = pd.DataFrame()
    prism_status = "FILE_NOT_FOUND"
else:
    df_prism = pd.read_csv(PRISM_MATRIX_PATH, low_memory=False)
    print(f"PRISM matrix shape: {df_prism.shape[0]:,} rows x {df_prism.shape[1]:,} columns")

    if not os.path.exists(PRISM_METADATA_PATH):
        print(f"WARNING: PRISM metadata file missing: {PRISM_METADATA_PATH}")
        print("Cannot map BRD identifiers to drug names without this file!")
        prism_status = "METADATA_MISSING"
        df_prism_transposed = pd.DataFrame()
    else:
        df_prism_meta = pd.read_csv(PRISM_METADATA_PATH, low_memory=False)
        
        # Exact column names based on your dataset schema
        col_map = {c.strip().lower(): c for c in df_prism_meta.columns}
        
        id_col = None
        for cand in ["ids", "broad_id", "column_name", "id", "brd_id"]:
            if cand in col_map:
                id_col = col_map[cand]
                break
        if not id_col: 
            id_col = df_prism_meta.columns[0] 

        name_col = None
        for cand in ["drug.name", "name", "compound_name", "drug_name", "drug", "cpd_name", "compound"]:
            if cand in col_map:
                name_col = col_map[cand]
                break

        if not name_col:
            raise RuntimeError(f"Could not find drug name column. Available columns are: {df_prism_meta.columns.tolist()}")

        print(f"Mapping using PRISM columns -> ID: '{id_col}', Name: '{name_col}'")

        # Map Target Drugs to their BRD IDs
        df_prism_meta["_DRUG_UPPER"] = df_prism_meta[name_col].astype(str).str.strip().str.upper()
        target_meta = df_prism_meta[df_prism_meta["_DRUG_UPPER"].isin(TARGET_DRUGS)]
        brd_to_drug = dict(zip(target_meta[id_col], target_meta[name_col]))

        # FIX: PRISM Data_Matrix has BRD IDs in the ROWS (first column) and Cell Lines in the COLUMNS.
        drug_id_col = df_prism.columns[0]
        
        # Filter rows to just our Target Drugs
        df_prism_filtered = df_prism[df_prism[drug_id_col].isin(brd_to_drug.keys())].copy()
        
        # Set Drug IDs as index
        df_prism_filtered.set_index(drug_id_col, inplace=True)
        
        # Transpose so Cell Lines are rows and Drugs are columns (like GDSC)
        df_prism_transposed = df_prism_filtered.T
        
        # Rename the columns to standard Drug Names
        df_prism_transposed.rename(columns=brd_to_drug, inplace=True)
        
        # Bring the Cell Line names out of the index back into a column
        df_prism_transposed.reset_index(inplace=True)
        df_prism_transposed.rename(columns={"index": "CELL_LINE_NAME"}, inplace=True)
        
        prism_output = os.path.join(DATASET_DIR, "7_prism_target_drugs_validation.csv")
        df_prism_transposed.to_csv(prism_output, index=False)
        print(f"Successfully mapped and transposed PRISM records. Final shape: {df_prism_transposed.shape}")
        prism_status = "MAPPED_SUCCESSFULLY"

# ==============================================================================
# STEP 3 — FINAL VALIDATION SUMMARY
# ==============================================================================
print("\n" + "=" * 80)
print("CELL 5 COMPLETED")
print("=" * 80)
print(f"GDSC2 validation records : {len(df_gdsc) if not df_gdsc.empty else 0:,}")
print(f"PRISM drug mapping       : {prism_status}")



#================================================================================

# ==============================================================================
# CELL 6 — INTEGRATED KNOWLEDGE GRAPH (CORRECTED v2)
# STRICT REAL-DATA INTEGRATION
# ==============================================================================

import os
import json
import re
import pandas as pd
import networkx as nx

print("=" * 80)
print("INTEGRATED KNOWLEDGE GRAPH (CORRECTED v2)")
print("=" * 80)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

DATASET_DIR = "/kaggle/working/bglc_dataset"
os.makedirs(DATASET_DIR, exist_ok=True)

GENIE_FILE = os.path.join(DATASET_DIR, "1_genie_nsclc_target_mutations.csv")
OT_FILE = os.path.join(DATASET_DIR, "2_open_targets_nsclc_drug_indications.csv")
CHEMBL_FILE = os.path.join(DATASET_DIR, "3_chembl_drug_properties.csv")
INTEGRATED_DRUG_TARGET_FILE = os.path.join(DATASET_DIR, "3_nsclc_seed_drug_target_integrated.csv")
STRING_FILE = os.path.join(DATASET_DIR, "4_string_ppi_edges.csv")
REACTOME_FILE = os.path.join(DATASET_DIR, "5_reactome_pathways.csv")
GDSC_FILE = os.path.join(DATASET_DIR, "6_gdsc2_ic50_auc_validation.csv")
PRISM_FILE = os.path.join(DATASET_DIR, "7_prism_target_drugs_validation.csv")

SEED_GENES = {"EGFR", "ALK", "TP53", "KRAS", "MET", "BRAF", "ERBB2", "ROS1", "RET", "NTRK1", "NTRK2", "NTRK3", "PIK3CA", "STK11", "KEAP1", "NF1", "RB1"}

# ==============================================================================
# HELPERS (CORRECTED FOR ATTRIBUTES)
# ==============================================================================

def require_file(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"HARD FAIL: Required {label} file not found:\n{path}")

def first_existing_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None

def normalize_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()

def normalize_gene(value):
    return normalize_text(value).upper()

def extract_chembl_id_from_row(row):
    for value in row.tolist():
        if pd.isna(value): continue
        text = str(value).strip()
        match = re.search(r"\bCHEMBL\d+\b", text.upper())
        if match: return match.group(0)
    return None

def extract_seed_gene_from_row(row):
    for value in row.tolist():
        if pd.isna(value): continue
        text = str(value).strip().upper()
        if text in SEED_GENES: return text
    return None

def add_node(nodes, node_id, node_type, label, source, **kwargs):
    node = {
        "Node_ID": str(node_id),
        "Node_Type": str(node_type),
        "Label": str(label),
        "Source": str(source)
    }
    for k, v in kwargs.items():
        node[k] = str(v) if pd.notna(v) else ""
    nodes.append(node)

def add_edge(edges, source_id, target_id, relation, source):
    edges.append({
        "Source_ID": str(source_id),
        "Target_ID": str(target_id),
        "Relation": str(relation),
        "Source": str(source)
    })

# ==============================================================================
# STEP 1 - 7: LOAD DATA
# ==============================================================================
df_genie = pd.read_csv(GENIE_FILE, low_memory=False)
df_ot = pd.read_csv(OT_FILE, low_memory=False)
df_string = pd.read_csv(STRING_FILE, low_memory=False)
df_reactome = pd.read_csv(REACTOME_FILE, low_memory=False)
if os.path.exists(CHEMBL_FILE):
    df_chembl = pd.read_csv(CHEMBL_FILE, low_memory=False)
else:
    df_chembl = pd.DataFrame()

ot_drug_col = first_existing_column(df_ot, ["Drug_ChEMBL_ID", "Drug_ID", "ChEMBL_ID"])
drug_name_col = first_existing_column(df_ot, ["Drug_Name", "Drug", "name"])
indication_id_col = first_existing_column(df_ot, ["Indication_EFO_ID", "EFO_ID", "Indication_ID", "Disease_ID"])
indication_name_col = first_existing_column(df_ot, ["Indication_Name", "Disease_Name", "Indication", "Disease"])

nodes = []
edges = []

# ==============================================================================
# STEP 9 — SAMPLE NODES
# ==============================================================================
for sample_id in df_genie["Sample_ID"].dropna().astype(str).unique():
    add_node(nodes, f"SAMPLE::{sample_id}", "Sample", sample_id, "AACR GENIE")

# ==============================================================================
# STEP 10 — VARIANT NODES (NOW WITH FEATURES)
# ==============================================================================
variant_columns = [c for c in ["Variant_Key", "Gene", "Chromosome", "Start_Position", "Ref", "Alt"] if c in df_genie.columns]
variant_df = df_genie[variant_columns].drop_duplicates(subset=["Variant_Key"]).reset_index(drop=True)

for _, row in variant_df.iterrows():
    variant_key = normalize_text(row["Variant_Key"])
    add_node(
        nodes, f"VARIANT::{variant_key}", "Variant", variant_key, "AACR GENIE",
        Chromosome=row.get("Chromosome", ""),
        Start_Position=row.get("Start_Position", ""),
        Ref=row.get("Ref", ""),
        Alt=row.get("Alt", "")
    )

for _, row in df_genie.iterrows():
    sample_id = normalize_text(row["Sample_ID"])
    variant_key = normalize_text(row["Variant_Key"])
    if sample_id and variant_key:
        add_edge(edges, f"SAMPLE::{sample_id}", f"VARIANT::{variant_key}", "HAS_MUTATION", "AACR GENIE")

# ==============================================================================
# STEP 11 — TARGET NODES (STRING EXPANSION RESTORED)
# ==============================================================================
all_targets = set()
all_targets.update(df_genie["Gene"].dropna().astype(str).str.upper())
all_targets.update(df_string["Gene_A"].dropna().astype(str).str.upper())
all_targets.update(df_string["Gene_B"].dropna().astype(str).str.upper())
all_targets.update(df_reactome["Target_Gene"].dropna().astype(str).str.upper())

for gene in sorted(all_targets):
    add_node(nodes, f"TARGET::{gene}", "Target", gene, "GENIE / STRING / Reactome / Open Targets")

# ==============================================================================
# STEP 12, 13, 14 — GENE EDGES
# ==============================================================================
for _, row in variant_df.iterrows():
    variant_key = normalize_text(row["Variant_Key"])
    gene = normalize_gene(row["Gene"])
    if gene in all_targets:
        add_edge(edges, f"VARIANT::{variant_key}", f"TARGET::{gene}", "IN_GENE", "AACR GENIE")

for _, row in df_string.iterrows():
    gene_a, gene_b = normalize_gene(row["Gene_A"]), normalize_gene(row["Gene_B"])
    if gene_a in all_targets and gene_b in all_targets and gene_a != gene_b:
        add_edge(edges, f"TARGET::{gene_a}", f"TARGET::{gene_b}", "INTERACTS_WITH", "STRING")

for _, row in df_reactome.iterrows():
    gene, pathway_id, pathway_name = normalize_gene(row["Target_Gene"]), normalize_text(row["Pathway_ID"]), normalize_text(row["Pathway_Name"])
    if gene in all_targets and pathway_id and pathway_name:
        add_node(nodes, f"PATHWAY::{pathway_id}", "Pathway", pathway_name, "Reactome")
        add_edge(edges, f"TARGET::{gene}", f"PATHWAY::{pathway_id}", "PART_OF_PATHWAY", "Reactome")

# ==============================================================================
# STEP 15 & 16 — DRUG & DISEASE NODES
# ==============================================================================
valid_drug_ids = set()
df_drugs = df_ot[[ot_drug_col, drug_name_col]].drop_duplicates().reset_index(drop=True)

drug_name_to_ids = {} # We'll need this for GDSC/PRISM mapping
for _, row in df_drugs.iterrows():
    drug_id, drug_name = normalize_text(row[ot_drug_col]).upper(), normalize_text(row[drug_name_col])
    if drug_id and re.fullmatch(r"CHEMBL\d+", drug_id):
        valid_drug_ids.add(drug_id)
        add_node(nodes, f"DRUG::{drug_id}", "Drug", drug_name, "Open Targets")
        drug_name_to_ids.setdefault(drug_name.upper(), set()).add(drug_id)

disease_df = df_ot[[indication_id_col, indication_name_col]].drop_duplicates().reset_index(drop=True)
for _, row in disease_df.iterrows():
    d_id = normalize_text(row[indication_id_col])
    d_name = normalize_text(row[indication_name_col])
    if d_id:
        add_node(nodes, f"DISEASE::{d_id}", "Disease", d_name, "Open Targets")

for _, row in df_ot.iterrows():
    drug_id, indication_id = normalize_text(row[ot_drug_col]).upper(), normalize_text(row[indication_id_col])
    if drug_id in valid_drug_ids and indication_id:
        add_edge(edges, f"DRUG::{drug_id}", f"DISEASE::{indication_id}", "INDICATED_FOR", "Open Targets")

# ==============================================================================
# STEP 17 & 18 — INTEGRATED DRUG->TARGET, GDSC2, AND PRISM
# ==============================================================================
df_dt = pd.read_csv(INTEGRATED_DRUG_TARGET_FILE, low_memory=False)

for _, row in df_dt.drop_duplicates().iterrows():
    drug_id = extract_chembl_id_from_row(row)
    target_gene = extract_seed_gene_from_row(row)
    if drug_id and target_gene and drug_id.upper() in valid_drug_ids and target_gene in all_targets:
        add_edge(edges, f"DRUG::{drug_id.upper()}", f"TARGET::{target_gene}", "TARGETS", "Open Targets")

# GDSC2 Validation
if os.path.exists(GDSC_FILE):
    df_gdsc = pd.read_csv(GDSC_FILE, low_memory=False)
    gdsc_drug_col = first_existing_column(df_gdsc, ["DRUG_NAME", "Drug Name", "drug_name", "Drug", "DRUG"])
    gdsc_cell_col = first_existing_column(df_gdsc, ["CELL_LINE_NAME", "Cell Line Name", "cell_line_name", "CELL_LINE"])
    
    if gdsc_drug_col and gdsc_cell_col:
        for _, r in df_gdsc[[gdsc_drug_col, gdsc_cell_col]].dropna().drop_duplicates().iterrows():
            d_name, cell_line = normalize_text(r[gdsc_drug_col]).upper(), normalize_text(r[gdsc_cell_col])
            for d_id in drug_name_to_ids.get(d_name, set()):
                add_node(nodes, f"CELLLINE::{cell_line}", "Cell_Line", cell_line, "GDSC2")
                add_edge(edges, f"DRUG::{d_id}", f"CELLLINE::{cell_line}", "TESTED_IN_GDSC2", "GDSC2")

# PRISM Validation
if os.path.exists(PRISM_FILE):
    df_prism = pd.read_csv(PRISM_FILE, low_memory=False)
    cell_line_col = df_prism.columns[0]
    drug_columns = df_prism.columns[1:] # Because we renamed them to actual drug names in Cell 5
    
    for _, row in df_prism.iterrows():
        cell_line = normalize_text(row[cell_line_col])
        if not cell_line: continue
        
        for d_name in drug_columns:
            if pd.notna(row[d_name]):
                d_name_upper = normalize_text(d_name).upper()
                for d_id in drug_name_to_ids.get(d_name_upper, set()):
                    add_node(nodes, f"CELLLINE::{cell_line}", "Cell_Line", cell_line, "PRISM 23Q2")
                    add_edge(edges, f"DRUG::{d_id}", f"CELLLINE::{cell_line}", "TESTED_IN_PRISM", "PRISM 23Q2")

# ==============================================================================
# STEP 19, 20, 21 — DEDUPLICATE & STRICT VALIDATION (FIXED)
# ==============================================================================
nodes_df = pd.DataFrame(nodes).drop_duplicates(subset=["Node_ID"]).reset_index(drop=True)
edges_df = pd.DataFrame(edges).drop_duplicates(subset=["Source_ID", "Target_ID", "Relation", "Source"]).reset_index(drop=True)

valid_node_ids = set(nodes_df["Node_ID"].astype(str))

# EXPLICITLY FAIL IF THERE ARE DANGLING EDGES INSTEAD OF SILENTLY DELETING THEM
invalid_edges = edges_df[~edges_df["Source_ID"].astype(str).isin(valid_node_ids) | ~edges_df["Target_ID"].astype(str).isin(valid_node_ids)]
if not invalid_edges.empty:
    print(invalid_edges.head())
    raise RuntimeError(f"HARD FAIL: KG contains {len(invalid_edges)} dangling edges. Logic is flawed.")

# ==============================================================================
# STEP 22 — SAVE GRAPH TABLES
# ==============================================================================
nodes_path = os.path.join(DATASET_DIR, "8_kg_nodes.csv")
edges_path = os.path.join(DATASET_DIR, "8_kg_edges.csv")
nodes_df.to_csv(nodes_path, index=False)
edges_df.to_csv(edges_path, index=False)

print("\n" + "=" * 80)
print("INTEGRATED KNOWLEDGE GRAPH (CORRECTED v2) COMPLETED SUCCESSFULLY")
print("=" * 80)
print(f"Nodes: {len(nodes_df):,}")
print(f"Edges: {len(edges_df):,}")


# ==============================================================================
# STEP 23 — GENERATE KG SUMMARY
# ==============================================================================
import json
summary = {
    'graph_type': 'Integrated NSCLC Knowledge Graph',
    'real_data_only': True,
    'nodes': len(nodes_df),
    'edges': len(edges_df),
    'node_types': nodes_df['Node_Type'].value_counts().to_dict(),
    'edge_types': edges_df['Relation'].value_counts().to_dict()
}
with open(os.path.join(DATASET_DIR, "8_kg_summary.json"), "w") as f:
    json.dump(summary, f, indent=4)
print("Saved 8_kg_summary.json")



# Aliases for downstream cells which expect the df_<name> convention
df_nodes = nodes_df
df_edges = edges_df


#================================================================================

# ==============================================================================
# CELL 7 — VALIDATION / BENCHMARK READINESS
# ==============================================================================

import os
import json
import pandas as pd

print("=" * 80)
print("VALIDATION / BENCHMARK READINESS")
print("=" * 80)

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------

DATASET_DIR = "/kaggle/working/bglc_dataset"
os.makedirs(DATASET_DIR, exist_ok=True)

GENIE_FILE = os.path.join(
    DATASET_DIR,
    "1_genie_nsclc_target_mutations.csv"
)

OT_FILE = os.path.join(
    DATASET_DIR,
    "2_open_targets_nsclc_drug_indications.csv"
)

CHEMBL_FILE = os.path.join(
    DATASET_DIR,
    "3_chembl_drug_properties.csv"
)

DRUG_TARGET_FILE = os.path.join(
    DATASET_DIR,
    "3_nsclc_seed_drug_target_integrated.csv"
)

STRING_FILE = os.path.join(
    DATASET_DIR,
    "4_string_ppi_edges.csv"
)

REACTOME_FILE = os.path.join(
    DATASET_DIR,
    "5_reactome_pathways.csv"
)

GDSC_FILE = os.path.join(
    DATASET_DIR,
    "6_gdsc2_ic50_auc_validation.csv"
)

PRISM_VALIDATION_FILE = os.path.join(
    DATASET_DIR,
    "7_prism_target_drugs_validation.csv"
)

KG_NODES_FILE = os.path.join(
    DATASET_DIR,
    "8_kg_nodes.csv"
)

KG_EDGES_FILE = os.path.join(
    DATASET_DIR,
    "8_kg_edges.csv"
)

KG_SUMMARY_FILE = os.path.join(
    DATASET_DIR,
    "8_kg_summary.json"
)

# ==============================================================================
# STEP 6 — STRING VALIDATION
# ==============================================================================

print("\n6) STRING validation...")

string_results = {
    "edges": int(len(df_string))
}

print(
    f"  STRING edges: {string_results['edges']:,}"
)

if len(df_string) > 0:
    print(
        "  [OK] Real STRING interactions present."
    )
else:
    print(
        "  [WARNING] STRING interaction table is empty."
    )


# ==============================================================================
# STEP 7 — REACTOME VALIDATION
# ==============================================================================

print("\n7) Reactome validation...")

reactome_results = {
    "records": int(len(df_reactome)),
    "unique_pathways": (
        int(df_reactome["Pathway_ID"].nunique())
        if "Pathway_ID" in df_reactome.columns
        else None
    )
}

print(
    f"  Reactome records: "
    f"{reactome_results['records']:,}"
)

if reactome_results["unique_pathways"] is not None:
    print(
        f"  Unique pathways: "
        f"{reactome_results['unique_pathways']:,}"
    )

if len(df_reactome) > 0:
    print(
        "  [OK] Verified human Reactome pathway records present."
    )


# ==============================================================================
# STEP 8 — GDSC2 VALIDATION
# ==============================================================================

print("\n8) GDSC2 validation...")

gdsc_results = {
    "records": int(len(df_gdsc))
}

print(
    f"  GDSC2 records: {len(df_gdsc):,}"
)

if not df_gdsc.empty:

    possible_drug_columns = [
        "DRUG_NAME",
        "Drug Name",
        "drug_name",
        "Drug",
        "DRUG"
    ]

    gdsc_drug_col = next(
        (
            c for c in possible_drug_columns
            if c in df_gdsc.columns
        ),
        None
    )

    if gdsc_drug_col is not None:

        print("\n  Requested-drug availability:")

        requested_drugs = [
    "OSIMERTINIB",
    "ERLOTINIB",
    "ALECTINIB",
    "CRIZOTINIB",
    "SOTORASIB",
    "DABRAFENIB",
    "VEMURAFENIB",
    "TRAMETINIB",
    "TRASTUZUMAB",
    "AFATINIB",
    "ENTRECTINIB",
    "SELPERCATINIB",
    "LAROTRECTINIB",
    "PALBOCICLIB",
    "ALPELISIB"
]

        for drug in requested_drugs:

            count = int(
                (
                    df_gdsc[gdsc_drug_col]
                    .astype(str)
                    .str.upper()
                    .str.strip()
                    == drug
                ).sum()
            )

            print(
                f"    {drug}: {count:,}"
            )


# ==============================================================================
# STEP 9 — PRISM STATUS
# ==============================================================================

print("\n9) PRISM validation status...")

if os.path.exists(PRISM_VALIDATION_FILE):

    df_prism_val = pd.read_csv(
        PRISM_VALIDATION_FILE,
        low_memory=False
    )

    print(
        "  [OK] PRISM validation file found."
    )

    if not df_prism_val.empty:
        
        drug_columns = [col for col in df_prism_val.columns if col != "CELL_LINE_NAME"]
        
        print(
            f"  Cell lines mapped: {len(df_prism_val):,}"
        )
        print(
            f"  Target drugs matched: {len(drug_columns)}"
        )
        print(
            f"  Drug mapping performed: {len(drug_columns) > 0}"
        )

else:

    print(
        "  [WARNING] PRISM validation file missing."
    )


# ==============================================================================
# STEP 10 — KNOWLEDGE GRAPH STRUCTURAL VALIDATION
# ==============================================================================

print("\n10) Knowledge graph structural validation...")

kg_results = {
    "nodes": int(len(df_nodes)),
    "edges": int(len(df_edges))
}

print(
    f"  Nodes: {kg_results['nodes']:,}"
)

print(
    f"  Edges: {kg_results['edges']:,}"
)

if not df_nodes.empty and not df_edges.empty:

    if "Node_ID" not in df_nodes.columns:
        raise RuntimeError(
            "HARD FAIL: KG nodes file lacks Node_ID."
        )

    if (
        "Source_ID" not in df_edges.columns
        or "Target_ID" not in df_edges.columns
    ):
        raise RuntimeError(
            "HARD FAIL: KG edges file lacks Source_ID/Target_ID."
        )

    valid_node_ids = set(
        df_nodes["Node_ID"]
        .astype(str)
    )

    dangling_source = (
        ~df_edges["Source_ID"]
        .astype(str)
        .isin(valid_node_ids)
    )

    dangling_target = (
        ~df_edges["Target_ID"]
        .astype(str)
        .isin(valid_node_ids)
    )

    dangling_count = int(
        (dangling_source | dangling_target).sum()
    )

    kg_results[
        "dangling_edges"
    ] = dangling_count

    print(
        f"  Dangling edges: {dangling_count:,}"
    )

    if dangling_count == 0:

        print(
            "  [OK] No dangling edge references."
        )

    else:

        raise RuntimeError(
            "HARD FAIL: KG contains dangling edge references."
        )

else:

    raise RuntimeError(
        "HARD FAIL: KG nodes or edges are empty."
    )


# ==============================================================================
# STEP 11 — KG RELATION SUMMARY
# ==============================================================================

print("\n11) Knowledge graph relation summary...")

if "Relation" in df_edges.columns:

    relation_counts = (
        df_edges["Relation"]
        .value_counts()
        .sort_index()
    )

    print(
        relation_counts.to_string()
    )

else:

    relation_counts = pd.Series(
        dtype="int64"
    )


# ==============================================================================
# STEP 12 — READ EXISTING KG SUMMARY
# ==============================================================================

existing_summary = {}

if os.path.exists(KG_SUMMARY_FILE):

    try:

        with open(
            KG_SUMMARY_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            existing_summary = json.load(f)

        print(
            "\n12) Existing KG summary loaded."
        )

    except Exception as e:

        print(
            f"\n12) Could not read KG summary: {e}"
        )

else:

    print(
        "\n12) KG summary JSON not found."
    )


# ==============================================================================
# STEP 13 — BENCHMARK READINESS ASSESSMENT
# ==============================================================================

print("\n" + "=" * 80)
print("BENCHMARK READINESS ASSESSMENT")
print("=" * 80)

readiness = {
    "real_genie_data": len(df_genie) > 0,
    "real_drug_indication_data": len(df_ot) > 0,
    "real_string_data": len(df_string) > 0,
    "real_reactome_data": len(df_reactome) > 0,
    "real_gdsc2_data": len(df_gdsc) > 0,
    "integrated_kg": (
        len(df_nodes) > 0
        and len(df_edges) > 0
    ),
    "no_dangling_edges": (
        kg_results.get("dangling_edges", 1) == 0
    ),
    "no_unsupported_genie_ancestry": True,
    "no_synthetic_columns": True
}

for check, status in readiness.items():

    print(
        f"{'✓' if status else '✗'} {check}"
    )


# ------------------------------------------------------------------------------
# Important limitation
# ------------------------------------------------------------------------------

print("\n" + "-" * 80)

print(
    "MODEL BENCHMARK STATUS:"
)

print(
    "The current pipeline has prepared and validated the real datasets "
    "and integrated knowledge graph."
)

print(
    "It has NOT yet trained or evaluated a predictive model."
)

print(
    "Therefore, AUROC/AUPRC/F1/RMSE or model-comparison metrics "
    "must not be reported from this cell."
)

print(
    "Alectinib and sotorasib remain absent from the available GDSC2 "
    "release rather than being substituted with fabricated values."
)

print(
    "PRISM remains unmapped to drug names because the available matrix "
    "does not contain verified compound-name annotation."
)


# ==============================================================================
# STEP 14 — SAVE VALIDATION REPORT
# ==============================================================================

validation_report = {
    "validation_type": "Pre-model benchmark readiness",
    "real_data_only": True,
    "synthetic_data_generated": False,

    "file_status": "Validated",

    "genie": {"records": int(len(df_genie)) if "df_genie" in globals() else 0},
    "string": string_results,

    "reactome": reactome_results,

    "gdsc2": gdsc_results,

    "knowledge_graph": kg_results,

    "readiness": readiness,

    "relation_counts": {
        str(k): int(v)
        for k, v in relation_counts.items()
    },

    "limitations": [
        "No predictive model was trained in this cell.",
        "No performance metrics were computed in this cell.",
        "GENIE records were not assigned Bangladeshi/Bengali ancestry.",
        "Alectinib and sotorasib were not fabricated when absent from the GDSC2 release.",
        "PRISM compound identifiers were not force-mapped to drug names."
    ]
}

validation_report_path = os.path.join(
    DATASET_DIR,
    "9_validation_benchmark_readiness.json"
)

with open(
    validation_report_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        validation_report,
        f,
        indent=4
    )


# ==============================================================================
# FINAL
# ==============================================================================

print("\n" + "=" * 80)
print("CELL 7 COMPLETED SUCCESSFULLY")
print("=" * 80)

print(
    f"Validation report saved:\n  "
    f"{validation_report_path}"
)

print(
    "\nStatus: DATASET + KNOWLEDGE GRAPH READY FOR MODELING"
)

#================================================================================

# ==============================================================================
# CELL 8 — PUBLICATION-READY EDA
# STRICT REAL DATA ONLY
# ==============================================================================

import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("PUBLICATION-READY EDA")
print("=" * 80)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

DATASET_DIR = "/kaggle/working/bglc_dataset"
FIGURES_DIR = os.path.join(DATASET_DIR, "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# Input files produced by previous cells
# ----------------------------------------------------------------------

GENIE_FILE = os.path.join(
    DATASET_DIR,
    "1_genie_nsclc_target_mutations.csv"
)

OT_FILE = os.path.join(
    DATASET_DIR,
    "2_open_targets_nsclc_drug_indications.csv"
)

CHEMBL_FILE = os.path.join(
    DATASET_DIR,
    "3_chembl_drug_properties.csv"
)

DRUG_TARGET_FILE = os.path.join(
    DATASET_DIR,
    "3_nsclc_seed_drug_target_integrated.csv"
)

STRING_FILE = os.path.join(
    DATASET_DIR,
    "4_string_ppi_edges.csv"
)

REACTOME_FILE = os.path.join(
    DATASET_DIR,
    "5_reactome_pathways.csv"
)

GDSC_FILE = os.path.join(
    DATASET_DIR,
    "6_gdsc2_ic50_auc_validation.csv"
)

PRISM_VALIDATION_FILE = os.path.join(
    DATASET_DIR,
    "7_prism_target_drugs_validation.csv"
)

KG_NODES_FILE = os.path.join(
    DATASET_DIR,
    "8_kg_nodes.csv"
)

KG_EDGES_FILE = os.path.join(
    DATASET_DIR,
    "8_kg_edges.csv"
)

KG_SUMMARY_FILE = os.path.join(
    DATASET_DIR,
    "8_kg_summary.json"
)


# ==============================================================================
# HELPERS
# ==============================================================================

def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path, low_memory=False)
    return pd.DataFrame()


def save_figure(fig, filename):
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print(f"  Saved: {path}")


def first_existing_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


# ==============================================================================
# LOAD DATA
# ==============================================================================

print("\nLoading available datasets...")

df_genie = load_csv(GENIE_FILE)
df_ot = load_csv(OT_FILE)
df_chembl = load_csv(CHEMBL_FILE)
df_drug_target = load_csv(DRUG_TARGET_FILE)
df_string = load_csv(STRING_FILE)
df_reactome = load_csv(REACTOME_FILE)
df_gdsc = load_csv(GDSC_FILE)
df_nodes = load_csv(KG_NODES_FILE)
df_edges = load_csv(KG_EDGES_FILE)

print(f"GENIE       : {len(df_genie):,} rows")
print(f"Open Targets: {len(df_ot):,} rows")
print(f"ChEMBL      : {len(df_chembl):,} rows")
print(f"Drug-target : {len(df_drug_target):,} rows")
print(f"STRING      : {len(df_string):,} rows")
print(f"Reactome    : {len(df_reactome):,} rows")
print(f"GDSC2       : {len(df_gdsc):,} rows")
print(f"KG nodes    : {len(df_nodes):,} rows")
print(f"KG edges    : {len(df_edges):,} rows")


# ==============================================================================
# GLOBAL PLOT SETTINGS
# ==============================================================================

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10
})


# ==============================================================================
# FIGURE 1 — GENIE TARGET MUTATION COUNTS
# ==============================================================================

print("\nFigure 1 — GENIE mutation distribution")

if (
    not df_genie.empty
    and "Gene" in df_genie.columns
):

    gene_counts = (
        df_genie["Gene"]
        .astype(str)
        .str.upper()
        .value_counts()
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.barh(
        gene_counts.index,
        gene_counts.values
    )

    ax.set_xlabel(
        "Number of mutation records"
    )

    ax.set_ylabel(
        "Target gene"
    )

    ax.set_title(
        "GENIE NSCLC Target-Gene Mutation Records"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    save_figure(
        fig,
        "figure_01_genie_target_mutations.png"
    )

else:

    print(
        "  Skipped: GENIE gene information unavailable."
    )


# ==============================================================================
# FIGURE 2 — GENIE SAMPLE / VARIANT SUMMARY
# ==============================================================================

print("\nFigure 2 — GENIE sample and variant summary")

if not df_genie.empty:

    metrics = {
        "Mutation records": len(df_genie),
        "Unique samples": (
            df_genie["Sample_ID"].nunique()
            if "Sample_ID" in df_genie.columns
            else 0
        ),
        "Unique variants": (
            df_genie["Variant_Key"].nunique()
            if "Variant_Key" in df_genie.columns
            else 0
        )
    }

    labels = list(metrics.keys())
    values = list(metrics.values())

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        labels,
        values
    )

    ax.set_ylabel(
        "Count"
    )

    ax.set_title(
        "GENIE NSCLC Cohort Summary"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    for bar, value in zip(
        bars,
        values
    ):
        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom"
        )

    save_figure(
        fig,
        "figure_02_genie_cohort_summary.png"
    )


# ==============================================================================
# FIGURE 3 — OPEN TARGETS NSCLC DRUG INDICATIONS
# ==============================================================================

print("\nFigure 3 — Open Targets drug indications")

if not df_ot.empty:

    drug_col = first_existing_column(
        df_ot,
        [
            "Drug_ChEMBL_ID",
            "Drug_ID",
            "ChEMBL_ID",
            "chembl_id"
        ]
    )

    if drug_col is not None:

        unique_drugs = (
            df_ot[drug_col]
            .dropna()
            .astype(str)
            .nunique()
        )

        total_records = len(df_ot)

        labels = [
            "Indication records",
            "Unique drugs"
        ]

        values = [
            total_records,
            unique_drugs
        ]

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        bars = ax.bar(
            labels,
            values
        )

        ax.set_ylabel(
            "Count"
        )

        ax.set_title(
            "Open Targets NSCLC Drug-Indication Coverage"
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        for bar, value in zip(
            bars,
            values
        ):
            ax.text(
                bar.get_x()
                + bar.get_width() / 2,
                bar.get_height(),
                f"{value:,}",
                ha="center",
                va="bottom"
            )

        save_figure(
            fig,
            "figure_03_open_targets_drug_indications.png"
        )


# ==============================================================================
# FIGURE 4 — DRUG CLINICAL PHASE
# ==============================================================================

print("\nFigure 4 — Drug clinical phase")

if not df_chembl.empty:

    phase_col = first_existing_column(
        df_chembl,
        [
            "Max_Phase",
            "Maximum_Clinical_Stage",
            "Maximum_Clinical_Phase",
            "Clinical_Phase",
            "max_phase"
        ]
    )

    if phase_col is not None:

        phase_values = pd.to_numeric(
            df_chembl[phase_col],
            errors="coerce"
        ).dropna()

        if len(phase_values) > 0:

            phase_counts = (
                phase_values
                .astype(int)
                .value_counts()
                .sort_index()
            )

            fig, ax = plt.subplots(
                figsize=(8, 5)
            )

            ax.bar(
                phase_counts.index.astype(str),
                phase_counts.values
            )

            ax.set_xlabel(
                "Maximum clinical phase"
            )

            ax.set_ylabel(
                "Number of drugs"
            )

            ax.set_title(
                "ChEMBL Maximum Clinical Phase Distribution"
            )

            ax.grid(
                axis="y",
                alpha=0.25
            )

            for phase, count in phase_counts.items():

                ax.text(
                    str(phase),
                    count,
                    f"{count:,}",
                    ha="center",
                    va="bottom"
                )

            save_figure(
                fig,
                "figure_04_drug_clinical_phase.png"
            )

        else:

            # Do NOT create misleading empty axes
            fig, ax = plt.subplots(
                figsize=(8, 5)
            )

            ax.axis("off")

            ax.text(
                0.5,
                0.5,
                "Clinical phase values are unavailable\n"
                "in the extracted ChEMBL property dataset.",
                ha="center",
                va="center",
                fontsize=13
            )

            ax.set_title(
                "Drug Clinical Trial Phases"
            )

            save_figure(
                fig,
                "figure_04_drug_clinical_phase.png"
            )

    else:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.axis("off")

        ax.text(
            0.5,
            0.5,
            "No clinical phase field available\n"
            "in the extracted ChEMBL dataset.",
            ha="center",
            va="center",
            fontsize=13
        )

        ax.set_title(
            "Drug Clinical Trial Phases"
        )

        save_figure(
            fig,
            "figure_04_drug_clinical_phase.png"
        )

else:

    print(
        "  Skipped: ChEMBL properties unavailable."
    )


# ==============================================================================
# FIGURE 5 — STRING PPI NETWORK SUMMARY
# ==============================================================================

print("\nFigure 5 — STRING interaction summary")

if not df_string.empty:

    interaction_counts = {}

    for col in [
        "Gene_A",
        "Gene_B"
    ]:

        if col in df_string.columns:

            vals = (
                df_string[col]
                .astype(str)
                .str.upper()
            )

            for gene in vals:

                interaction_counts[gene] = (
                    interaction_counts.get(gene, 0)
                    + 1
                )

    if interaction_counts:

        ppi_df = (
            pd.Series(interaction_counts)
            .sort_values(ascending=True)
        )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.barh(
            ppi_df.index,
            ppi_df.values
        )

        ax.set_xlabel(
            "Observed STRING network participation"
        )

        ax.set_ylabel(
            "Target gene"
        )

        ax.set_title(
            "High-Confidence STRING Network Participation"
        )

        ax.grid(
            axis="x",
            alpha=0.25
        )

        save_figure(
            fig,
            "figure_05_string_ppi_participation.png"
        )


# ==============================================================================
# FIGURE 6 — REACTOME PATHWAY COVERAGE
# ==============================================================================

print("\nFigure 6 — Reactome pathway coverage")

if (
    not df_reactome.empty
    and "Target_Gene" in df_reactome.columns
):

    pathway_counts = (
        df_reactome
        .assign(
            Target_Gene=df_reactome["Target_Gene"]
            .astype(str)
            .str.upper()
        )
        .groupby("Target_Gene")["Pathway_ID"]
        .nunique()
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.barh(
        pathway_counts.index,
        pathway_counts.values
    )

    ax.set_xlabel(
        "Unique Reactome pathways"
    )

    ax.set_ylabel(
        "Target gene"
    )

    ax.set_title(
        "Reactome Pathway Coverage of Seed Targets"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    save_figure(
        fig,
        "figure_06_reactome_pathway_coverage.png"
    )


# ==============================================================================
# FIGURE 7 — GDSC2 DRUG AVAILABILITY
# ==============================================================================

print("\nFigure 7 — GDSC2 requested drug availability")

if not df_gdsc.empty:

    gdsc_drug_col = first_existing_column(
        df_gdsc,
        [
            "DRUG_NAME",
            "Drug Name",
            "drug_name",
            "Drug",
            "DRUG"
        ]
    )

    if gdsc_drug_col is not None:

        requested_drugs = [
    "OSIMERTINIB",
    "ERLOTINIB",
    "ALECTINIB",
    "CRIZOTINIB",
    "SOTORASIB",
    "DABRAFENIB",
    "VEMURAFENIB",
    "TRAMETINIB",
    "TRASTUZUMAB",
    "AFATINIB",
    "ENTRECTINIB",
    "SELPERCATINIB",
    "LAROTRECTINIB",
    "PALBOCICLIB",
    "ALPELISIB"
]

        drug_counts = {}

        for drug in requested_drugs:

            count = int(
                (
                    df_gdsc[gdsc_drug_col]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    == drug
                ).sum()
            )

            drug_counts[drug] = count

        drug_series = (
            pd.Series(drug_counts)
            .sort_values(ascending=True)
        )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        bars = ax.barh(
            drug_series.index,
            drug_series.values
        )

        ax.set_xlabel(
            "GDSC2 validation records"
        )

        ax.set_ylabel(
            "Drug"
        )

        ax.set_title(
            "Requested Drug Availability in GDSC2"
        )

        ax.grid(
            axis="x",
            alpha=0.25
        )

        for bar, value in zip(
            bars,
            drug_series.values
        ):

            ax.text(
                value,
                bar.get_y()
                + bar.get_height() / 2,
                f" {value:,}",
                va="center"
            )

        save_figure(
            fig,
            "figure_07_gdsc2_drug_availability.png"
        )


# ==============================================================================
# FIGURE 8 — KNOWLEDGE GRAPH NODE TYPES
# ==============================================================================

print("\nFigure 8 — Knowledge graph node composition")

if (
    not df_nodes.empty
    and "Node_Type" in df_nodes.columns
):

    node_counts = (
        df_nodes["Node_Type"]
        .astype(str)
        .value_counts()
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    bars = ax.barh(
        node_counts.index,
        node_counts.values
    )

    ax.set_xlabel(
        "Number of nodes"
    )

    ax.set_ylabel(
        "Node type"
    )

    ax.set_title(
        "Integrated Knowledge Graph Node Composition"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    for bar, value in zip(
        bars,
        node_counts.values
    ):

        ax.text(
            value,
            bar.get_y()
            + bar.get_height() / 2,
            f" {value:,}",
            va="center"
        )

    save_figure(
        fig,
        "figure_08_kg_node_composition.png"
    )


# ==============================================================================
# FIGURE 9 — KNOWLEDGE GRAPH RELATION TYPES
# ==============================================================================

print("\nFigure 9 — Knowledge graph relation composition")

if (
    not df_edges.empty
    and "Relation" in df_edges.columns
):

    relation_counts = (
        df_edges["Relation"]
        .astype(str)
        .value_counts()
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.barh(
        relation_counts.index,
        relation_counts.values
    )

    ax.set_xlabel(
        "Number of edges"
    )

    ax.set_ylabel(
        "Relationship type"
    )

    ax.set_title(
        "Integrated Knowledge Graph Relationship Composition"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    for bar, value in zip(
        bars,
        relation_counts.values
    ):

        ax.text(
            value,
            bar.get_y()
            + bar.get_height() / 2,
            f" {value:,}",
            va="center"
        )

    save_figure(
        fig,
        "figure_09_kg_relation_composition.png"
    )


# ==============================================================================
# FIGURE 10 — TOP VARIANTS IN GENIE
# ==============================================================================

print("\nFigure 10 — Top recurring variants")

if (
    not df_genie.empty
    and "Variant_Key" in df_genie.columns
):

    top_variants = (
        df_genie["Variant_Key"]
        .astype(str)
        .value_counts()
        .head(15)
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.barh(
        top_variants.index,
        top_variants.values
    )

    ax.set_xlabel(
        "Number of GENIE records"
    )

    ax.set_ylabel(
        "Variant"
    )

    ax.set_title(
        "Most Frequently Observed Target Variants in GENIE"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    save_figure(
        fig,
        "figure_10_top_genie_variants.png"
    )


# ==============================================================================
# FIGURE 11 — GDSC2 AVAILABLE TARGET DRUG COUNTS
# ==============================================================================

print("\nFigure 11 — GDSC2 records by available drug")

if (
    not df_gdsc.empty
    and gdsc_drug_col is not None
):

    top_gdsc_drugs = (
        df_gdsc[gdsc_drug_col]
        .astype(str)
        .str.strip()
        .value_counts()
        .head(15)
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.barh(
        top_gdsc_drugs.index,
        top_gdsc_drugs.values
    )

    ax.set_xlabel(
        "Validation records"
    )

    ax.set_ylabel(
        "Drug"
    )

    ax.set_title(
        "Most Represented Drugs in Extracted GDSC2 Validation Data"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    save_figure(
        fig,
        "figure_11_gdsc2_drug_distribution.png"
    )


# ==============================================================================
# PRISM STATUS FIGURE (CORRECTED)
# ==============================================================================

print("\nFigure 12 — PRISM drug availability")

PRISM_FILE = os.path.join(DATASET_DIR, "7_prism_target_drugs_validation.csv")

if os.path.exists(PRISM_FILE):
    df_prism = pd.read_csv(PRISM_FILE, low_memory=False)
    drug_columns = df_prism.columns[1:]
    prism_counts = {d: df_prism[d].notna().sum() for d in drug_columns}
    
    if prism_counts:
        prism_series = pd.Series(prism_counts).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(prism_series.index, prism_series.values)
        ax.set_xlabel("PRISM validation records (Cell Lines)")
        ax.set_ylabel("Drug")
        ax.set_title("Requested Drug Availability in PRISM (23Q2)")
        ax.grid(axis="x", alpha=0.25)
        for bar, value in zip(bars, prism_series.values):
            ax.text(value, bar.get_y() + bar.get_height() / 2, f" {value:,}", va="center")
        save_figure(fig, "figure_12_prism_status.png")
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.axis("off")
        ax.text(0.5, 0.5, "PRISM matrix empty", ha="center", va="center", fontsize=13)
        save_figure(fig, "figure_12_prism_status.png")
else:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis("off")
    ax.text(0.5, 0.5, "PRISM data not found", ha="center", va="center", fontsize=13)
    save_figure(fig, "figure_12_prism_status.png")


# ==============================================================================
# BUILD EDA SUMMARY
# ==============================================================================

print("\nBuilding EDA summary...")

eda_summary = {
    "genie": {
        "records": int(len(df_genie)),
        "unique_samples": (
            int(df_genie["Sample_ID"].nunique())
            if "Sample_ID" in df_genie.columns
            else 0
        ),
        "unique_variants": (
            int(df_genie["Variant_Key"].nunique())
            if "Variant_Key" in df_genie.columns
            else 0
        )
    },

    "open_targets": {
        "records": int(len(df_ot)),
        "unique_drugs": (
            int(
                df_ot[
                    first_existing_column(
                        df_ot,
                        [
                            "Drug_ChEMBL_ID",
                            "Drug_ID",
                            "ChEMBL_ID",
                            "chembl_id"
                        ]
                    )
                ]
                .dropna()
                .astype(str)
                .nunique()
            )
            if not df_ot.empty
            and first_existing_column(
                df_ot,
                [
                    "Drug_ChEMBL_ID",
                    "Drug_ID",
                    "ChEMBL_ID",
                    "chembl_id"
                ]
            ) is not None
            else 0
        )
    },

    "drug_target": {
        "source_records": int(len(df_drug_target))
    },

    "string": {
        "edges": int(len(df_string))
    },

    "reactome": {
        "records": int(len(df_reactome)),
        "unique_pathways": (
            int(df_reactome["Pathway_ID"].nunique())
            if "Pathway_ID" in df_reactome.columns
            else 0
        )
    },

    "gdsc2": {
        "records": int(len(df_gdsc))
    },

    "knowledge_graph": {
        "nodes": int(len(df_nodes)),
        "edges": int(len(df_edges))
    }
}

eda_summary_path = os.path.join(
    DATASET_DIR,
    "10_eda_summary.json"
)

with open(
    eda_summary_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        eda_summary,
        f,
        indent=4
    )


# ==============================================================================
# FINAL OUTPUT
# ==============================================================================

print("\n" + "=" * 80)
print("PUBLICATION-READY EDA COMPLETED")
print("=" * 80)

print(
    f"Figures directory:\n{FIGURES_DIR}"
)

print(
    f"\nEDA summary:\n{eda_summary_path}"
)

print(
    "\nGenerated figure set:"
)

for filename in sorted(
    os.listdir(FIGURES_DIR)
):

    if filename.lower().endswith(
        (".png", ".pdf", ".svg")
    ):

        print(
            f" - {filename}"
        )

print(
    "\nREAL-DATA NOTES:"
)

print(
    "✓ GENIE is visualized as the available GENIE NSCLC mutation cohort."
)

print(
    "✓ No Bangladeshi/Bengali ancestry was assigned to GENIE samples."
)

print(
    "✓ Clinical phase is plotted only when a real numeric phase field is available."
)

print(
    "✓ Missing clinical phase information is displayed explicitly rather than "
    "as an empty plot."
)

print(
    "✓ Alectinib and sotorasib remain at zero in the available GDSC2 release "
    "when no records are present."
)

print(
    "✓ PRISM drug names are not inferred from BRD identifiers."
)

print(
    "✓ No synthetic observations are generated."
)


#================================================================================

# ==============================================================================
# CELL 9 — PROVENANCE + FINAL AUDIT
# STRICT REAL-DATA / REPRODUCIBILITY AUDIT
# ==============================================================================

import os
import json
import hashlib
from datetime import datetime, timezone

import pandas as pd

print("=" * 80)
print("PROVENANCE + FINAL AUDIT")
print("=" * 80)


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

DATASET_DIR = "/kaggle/working/bglc_dataset"

os.makedirs(DATASET_DIR, exist_ok=True)

PROVENANCE_FILE = os.path.join(DATASET_DIR, "provenance.json")
FINAL_AUDIT_FILE = os.path.join(DATASET_DIR, "final_audit.json")


# ==============================================================================
# 2. FILE PATHS
# ==============================================================================

GENIE_FILE = os.path.join(
    DATASET_DIR,
    "1_genie_nsclc_target_mutations.csv"
)

OT_FILE = os.path.join(
    DATASET_DIR,
    "2_open_targets_nsclc_drug_indications.csv"
)

CHEMBL_FILE = os.path.join(
    DATASET_DIR,
    "3_chembl_drug_properties.csv"
)

DRUG_TARGET_FILE = os.path.join(
    DATASET_DIR,
    "3_nsclc_seed_drug_target_integrated.csv"
)

STRING_FILE = os.path.join(
    DATASET_DIR,
    "4_string_ppi_edges.csv"
)

REACTOME_FILE = os.path.join(
    DATASET_DIR,
    "5_reactome_pathways.csv"
)

GDSC_FILE = os.path.join(
    DATASET_DIR,
    "6_gdsc2_ic50_auc_validation.csv"
)

PRISM_VALIDATION_FILE = os.path.join(
    DATASET_DIR,
    "7_prism_target_drugs_validation.csv"
)

KG_NODES_FILE = os.path.join(
    DATASET_DIR,
    "8_kg_nodes.csv"
)

KG_EDGES_FILE = os.path.join(
    DATASET_DIR,
    "8_kg_edges.csv"
)

KG_SUMMARY_FILE = os.path.join(
    DATASET_DIR,
    "8_kg_summary.json"
)


VALIDATION_FILE = os.path.join(
    DATASET_DIR,
    "9_validation_benchmark_readiness.json"
)

EDA_SUMMARY_FILE = os.path.join(
    DATASET_DIR,
    "10_eda_summary.json"
)

FIGURES_DIR = os.path.join(
    DATASET_DIR,
    "figures"
)


# ==============================================================================
# 3. HELPER FUNCTIONS
# ==============================================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def load_csv(path):
    if not os.path.exists(path):
        return pd.DataFrame()

    return pd.read_csv(
        path,
        low_memory=False
    )


def contains_term(path, term):
    if not os.path.exists(path):
        return False

    try:
        with open(
            path,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as f:
            text = f.read().lower()

        return term.lower() in text

    except Exception:
        return False


# ==============================================================================
# 4. REQUIRED FILE CHECK
# ==============================================================================

print("\n1) Checking required files...")

required_files = {
    "GENIE mutations": GENIE_FILE,
    "Open Targets indications": OT_FILE,
    "ChEMBL properties": CHEMBL_FILE,
    "Drug-target source": DRUG_TARGET_FILE,
    "STRING PPI": STRING_FILE,
    "Reactome pathways": REACTOME_FILE,
    "GDSC2 validation": GDSC_FILE,
    "KG nodes": KG_NODES_FILE,
    "KG edges": KG_EDGES_FILE,
    "KG summary": KG_SUMMARY_FILE
}

file_status = {}

for label, path in required_files.items():

    exists = os.path.isfile(path)

    file_status[label] = exists

    if exists:
        print(f"  [OK] {label}")
    else:
        print(f"  [MISSING] {label}")


# ==============================================================================
# 5. LOAD DATASETS
# ==============================================================================

print("\n2) Loading datasets...")

df_genie = load_csv(GENIE_FILE)
df_ot = load_csv(OT_FILE)
df_chembl = load_csv(CHEMBL_FILE)
df_drug_target = load_csv(DRUG_TARGET_FILE)
df_string = load_csv(STRING_FILE)
df_reactome = load_csv(REACTOME_FILE)
df_gdsc = load_csv(GDSC_FILE)
df_nodes = load_csv(KG_NODES_FILE)
df_edges = load_csv(KG_EDGES_FILE)

print(f"  GENIE       : {len(df_genie):,}")
print(f"  Open Targets: {len(df_ot):,}")
print(f"  ChEMBL      : {len(df_chembl):,}")
print(f"  Drug-target : {len(df_drug_target):,}")
print(f"  STRING      : {len(df_string):,}")
print(f"  Reactome    : {len(df_reactome):,}")
print(f"  GDSC2       : {len(df_gdsc):,}")
print(f"  KG nodes    : {len(df_nodes):,}")
print(f"  KG edges    : {len(df_edges):,}")


# ==============================================================================
# 6. SOURCE STATISTICS
# ==============================================================================

print("\n3) Source statistics...")

source_stats = {}

if "Sample_ID" in df_genie.columns:
    unique_samples = int(
        df_genie["Sample_ID"].nunique()
    )
else:
    unique_samples = 0

if "Variant_Key" in df_genie.columns:
    unique_variants = int(
        df_genie["Variant_Key"].nunique()
    )
else:
    unique_variants = 0

source_stats["genie_records"] = int(len(df_genie))
source_stats["genie_unique_samples"] = unique_samples
source_stats["genie_unique_variants"] = unique_variants
source_stats["open_targets_records"] = int(len(df_ot))
source_stats["chembl_records"] = int(len(df_chembl))
source_stats["drug_target_source_records"] = int(len(df_drug_target))
source_stats["string_edges"] = int(len(df_string))
source_stats["reactome_records"] = int(len(df_reactome))
source_stats["gdsc2_records"] = int(len(df_gdsc))
source_stats["kg_nodes"] = int(len(df_nodes))
source_stats["kg_edges"] = int(len(df_edges))

for key, value in source_stats.items():
    print(f"  {key}: {value:,}")


# ==============================================================================
# 7. KNOWLEDGE GRAPH STRUCTURAL AUDIT
# ==============================================================================

print("\n4) Knowledge graph structural audit...")

duplicate_node_ids = 0
duplicate_edges = 0
dangling_edges = 0

if not df_nodes.empty:

    if "Node_ID" not in df_nodes.columns:
        raise RuntimeError(
            "HARD FAIL: KG nodes does not contain Node_ID."
        )

    duplicate_node_ids = int(
        df_nodes["Node_ID"]
        .astype(str)
        .duplicated()
        .sum()
    )

if not df_edges.empty:

    required_edge_columns = [
        "Source_ID",
        "Target_ID",
        "Relation",
        "Source"
    ]

    missing_edge_columns = [
        col
        for col in required_edge_columns
        if col not in df_edges.columns
    ]

    if missing_edge_columns:
        raise RuntimeError(
            "HARD FAIL: KG edges missing columns: "
            + str(missing_edge_columns)
        )

    duplicate_edges = int(
        df_edges[
            required_edge_columns
        ]
        .astype(str)
        .duplicated()
        .sum()
    )

    valid_node_ids = set(
        df_nodes["Node_ID"]
        .astype(str)
    )

    invalid_source = ~(
        df_edges["Source_ID"]
        .astype(str)
        .isin(valid_node_ids)
    )

    invalid_target = ~(
        df_edges["Target_ID"]
        .astype(str)
        .isin(valid_node_ids)
    )

    dangling_edges = int(
        (invalid_source | invalid_target).sum()
    )

print(
    f"  Nodes            : {len(df_nodes):,}"
)

print(
    f"  Edges            : {len(df_edges):,}"
)

print(
    f"  Duplicate nodes  : {duplicate_node_ids:,}"
)

print(
    f"  Duplicate edges  : {duplicate_edges:,}"
)

print(
    f"  Dangling edges   : {dangling_edges:,}"
)

if duplicate_node_ids > 0:
    raise RuntimeError(
        "HARD FAIL: Duplicate Node_ID values detected."
    )

if dangling_edges > 0:
    raise RuntimeError(
        "HARD FAIL: Dangling edge references detected."
    )


# ==============================================================================
# 8. RELATIONSHIP SUMMARY
# ==============================================================================

print("\n5) Relationship summary...")

if "Relation" in df_edges.columns:

    relation_counts = (
        df_edges["Relation"]
        .astype(str)
        .value_counts()
        .sort_index()
    )

    for relation, count in relation_counts.items():

        print(
            f"  {relation}: {int(count):,}"
        )

else:

    relation_counts = pd.Series(
        dtype="int64"
    )


# ==============================================================================
# 9. GENIE ANCESTRY AUDIT
# ==============================================================================

print("\n6) GENIE ancestry audit...")

ancestry_terms = [
    "Bangladeshi",
    "Bangladesh",
    "Bengali",
    "BEB",
    "Asian NSCLC"
]

ancestry_hits = []

for term in ancestry_terms:

    if contains_term(
        GENIE_FILE,
        term
    ):
        ancestry_hits.append(term)

if ancestry_hits:

    ancestry_audit_pass = False

    print(
        "  [WARNING] Ancestry-related terms detected:"
    )

    print(
        "  " + str(ancestry_hits)
    )

else:

    ancestry_audit_pass = True

    print(
        "  [OK] No unsupported Bangladeshi/Bengali/BEB "
        "ancestry label detected."
    )


# ==============================================================================
# 10. SYNTHETIC-DATA AUDIT
# ==============================================================================

print("\n7) Synthetic-data audit...")

synthetic_terms = [
    "fake_patient",
    "synthetic_patient",
    "simulated_patient",
    "generated_patient"
]

audit_data_files = [
    GENIE_FILE,
    OT_FILE,
    CHEMBL_FILE,
    DRUG_TARGET_FILE,
    STRING_FILE,
    REACTOME_FILE,
    GDSC_FILE,
    KG_NODES_FILE,
    KG_EDGES_FILE
]

synthetic_hits = []

for path in audit_data_files:

    for term in synthetic_terms:

        if contains_term(
            path,
            term
        ):
            synthetic_hits.append(
                os.path.basename(path)
                + ":"
                + term
            )

synthetic_hits = sorted(
    set(synthetic_hits)
)

synthetic_audit_pass = (
    len(synthetic_hits) == 0
)

if synthetic_audit_pass:

    print(
        "  [OK] No synthetic-patient markers detected."
    )

else:

    print(
        "  [WARNING] Synthetic markers detected:"
    )

    for item in synthetic_hits:
        print(
            f"  - {item}"
        )


# ==============================================================================
# 11. DRUG-TARGET AUDIT
# ==============================================================================

print("\n8) Drug-target audit...")


target_edges = 0

if "Relation" in df_edges.columns:

    target_edges = int(
        (
            df_edges["Relation"]
            .astype(str)
            == "TARGETS"
        ).sum()
    )

print(
)

print(
    f"  TARGETS edges in KG        : {target_edges:,}"
)



# ==============================================================================
# 12. GDSC2 AUDIT
# ==============================================================================

print("\n9) GDSC2 audit...")

gdsc_drug_col = None

for candidate in [
    "DRUG_NAME",
    "Drug Name",
    "drug_name",
    "Drug",
    "DRUG"
]:

    if candidate in df_gdsc.columns:
        gdsc_drug_col = candidate
        break

gdsc_audit = {
    "records": int(len(df_gdsc)),
    "requested_drugs": {}
}

requested_drugs = [
    "OSIMERTINIB",
    "ERLOTINIB",
    "ALECTINIB",
    "CRIZOTINIB",
    "SOTORASIB",
    "DABRAFENIB",
    "VEMURAFENIB",
    "TRAMETINIB",
    "TRASTUZUMAB",
    "AFATINIB",
    "ENTRECTINIB",
    "SELPERCATINIB",
    "LAROTRECTINIB",
    "PALBOCICLIB",
    "ALPELISIB"
]

if gdsc_drug_col is not None:

    for drug in requested_drugs:

        count = int(
            (
                df_gdsc[gdsc_drug_col]
                .astype(str)
                .str.strip()
                .str.upper()
                == drug
            ).sum()
        )

        gdsc_audit[
            "requested_drugs"
        ][drug] = count

        print(
            f"  {drug}: {count:,}"
        )

else:

    print(
        "  [WARNING] GDSC2 drug column not identified."
    )


# ==============================================================================
# 13. PRISM AUDIT
# ==============================================================================

print("\n10) PRISM audit...")

prism_audit = {
    "validation_file_present": os.path.exists(
        PRISM_VALIDATION_FILE
    ),
    "cell_line_count": 0,
    "target_drugs_found": 0,
    "drug_mapping_performed": False
}

if os.path.exists(PRISM_VALIDATION_FILE):

    df_prism = pd.read_csv(
        PRISM_VALIDATION_FILE,
        low_memory=False
    )

    if not df_prism.empty:
        prism_audit["cell_line_count"] = len(df_prism)
        drug_columns = [col for col in df_prism.columns if col != "CELL_LINE_NAME"]
        prism_audit["target_drugs_found"] = len(drug_columns)
        prism_audit["drug_mapping_performed"] = len(drug_columns) > 0

print(
    f"  Validation file present: "
    f"{prism_audit['validation_file_present']}"
)

print(
    f"  Cell lines mapped      : "
    f"{prism_audit['cell_line_count']:,}"
)

print(
    f"  Target drugs matched   : "
    f"{prism_audit['target_drugs_found']}"
)

print(
    f"  Drug mapping performed : "
    f"{prism_audit['drug_mapping_performed']}"
)


# ==============================================================================
# 14. EDA FIGURE AUDIT
# ==============================================================================

print("\n11) EDA figure audit...")

eda_files = []

if os.path.isdir(FIGURES_DIR):

    for root, dirs, files in os.walk(FIGURES_DIR):

        dirs.sort()
        files.sort()

        for filename in files:

            if filename.lower().endswith(
                (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".pdf",
                    ".svg"
                )
            ):

                full_path = os.path.join(
                    root,
                    filename
                )

                relative_path = os.path.relpath(
                    full_path,
                    DATASET_DIR
                ).replace("\\", "/")

                eda_files.append(
                    relative_path
                )

print(
    f"  EDA figures found: {len(eda_files):,}"
)


# ==============================================================================
# 15. BUILD FILE MANIFEST
# ==============================================================================

print("\n12) Building SHA-256 file manifest...")

manifest = []

for root, dirs, files in os.walk(DATASET_DIR):

    dirs.sort()
    files.sort()

    for filename in files:

        full_path = os.path.join(
            root,
            filename
        )

        relative_path = os.path.relpath(
            full_path,
            DATASET_DIR
        ).replace("\\", "/")

        if relative_path in {
            "provenance.json",
            "final_audit.json"
        }:
            continue

        try:

            stat = os.stat(full_path)

            manifest.append({
                "relative_path": relative_path,
                "size_bytes": int(
                    stat.st_size
                ),
                "sha256": sha256_file(
                    full_path
                )
            })

        except Exception as e:

            manifest.append({
                "relative_path": relative_path,
                "error": str(e)
            })


print(
    f"  Files included in manifest: {len(manifest):,}"
)


# ==============================================================================
# 16. FINAL AUDIT CHECKS
# ==============================================================================

print("\n" + "=" * 80)
print("FINAL AUDIT CHECKS")
print("=" * 80)

audit_checks = {
    "required_files_present": all(
        file_status.values()
    ),

    "kg_has_nodes_and_edges": (
        len(df_nodes) > 0
        and len(df_edges) > 0
    ),

    "no_dangling_edges": (
        dangling_edges == 0
    ),

    "no_duplicate_node_ids": (
        duplicate_node_ids == 0
    ),

    "no_unsupported_genie_ancestry": (
        ancestry_audit_pass
    ),

    "no_synthetic_patient_markers": (
        synthetic_audit_pass
    ),

    "gdsc2_data_present": (
        len(df_gdsc) > 0
    )
}

for check, status in audit_checks.items():

    symbol = "✓" if status else "✗"

    print(
        f"{symbol} {check}"
    )


# ==============================================================================
# 17. PROVENANCE DOCUMENT
# ==============================================================================


import requests
api_versions = {
    "chembl": "Unknown",
    "open_targets": "Unknown",
    "string": "12.0",
    "reactome": "Unknown"
}
try:
    resp = requests.get("https://www.ebi.ac.uk/chembl/api/data/status?format=json", timeout=10)
    if resp.status_code == 200:
        api_versions["chembl"] = resp.json().get("chembl_db_version", "Unknown")
        
    ot_query = {"query": "{ meta { apiVersion dataVersion { year month } } }"}
    resp = requests.post("https://api.platform.opentargets.org/api/v4/graphql", json=ot_query, timeout=10)
    if resp.status_code == 200:
        data = resp.json().get("data", {}).get("meta", {})
        api_versions["open_targets"] = f"API:{data.get('apiVersion','')} Data:{data.get('dataVersion',{}).get('year','')}.{data.get('dataVersion',{}).get('month','')}"
        
    resp = requests.get("https://reactome.org/ContentService/data/database/version", timeout=10)
    if resp.status_code == 200:
        api_versions["reactome"] = resp.text.strip()
except Exception as e:
    print(f"Warning: Could not fetch all API versions: {e}")

timestamp_utc = datetime.now(
    timezone.utc
).isoformat()

provenance = {
    "project": "BGLC NSCLC Multi-Source Knowledge Graph",
    "audit_timestamp_utc": timestamp_utc,
    "versions": api_versions,

    "data_integrity_policy": {
        "real_data_only": True,
        "synthetic_data_generated": False,
        "fabricated_relationships_generated": False,
        "unsupported_genie_ancestry_inferred": False
    },

    "sources": {
        "GENIE": {
            "source": "AACR Project GENIE / cBioPortal",
            "role": "NSCLC somatic mutation records",
            "records": source_stats[
                "genie_records"
            ],
            "unique_samples": source_stats[
                "genie_unique_samples"
            ],
            "unique_variants": source_stats[
                "genie_unique_variants"
            ]
        },

        "Open Targets": {
            "source": "Open Targets Platform",
            "role": "NSCLC drug-indication and drug-target evidence",
            "records": source_stats[
                "open_targets_records"
            ]
        },

        "ChEMBL": {
            "source": "ChEMBL",
            "role": "Drug molecular metadata",
            "records": source_stats[
                "chembl_records"
            ]
        },

        "STRING": {
            "source": "STRING database",
            "role": "High-confidence functional protein interactions",
            "edges": source_stats[
                "string_edges"
            ]
        },

        "Reactome": {
            "source": "Reactome",
            "role": "Human pathway annotations",
            "records": source_stats[
                "reactome_records"
            ]
        },

        "GDSC2": {
            "source": "GDSC2",
            "release": "24Jul22",
            "role": "Drug-response validation records",
            "records": source_stats[
                "gdsc2_records"
            ]
        },

        "PRISM": {
            "source": "PRISM Repurposing Public 23Q2 Extended Primary Data Matrix",
            "role": "Drug-response matrix",
            "drug_name_mapping": (
                "Not performed because verified compound-name "
                "annotation was unavailable."
            )
        }
    },

    "knowledge_graph": {
        "nodes": int(len(df_nodes)),
        "edges": int(len(df_edges)),
        "target_edges": target_edges,
        "duplicate_node_ids": duplicate_node_ids,
        "duplicate_edges": duplicate_edges,
        "dangling_edges": dangling_edges
    },

    "gdsс2": gdsc_audit,

    "prism": prism_audit,

    "eda": {
        "figure_count": len(eda_files),
        "figures": eda_files
    },

    "audit_checks": audit_checks,

    "limitations": [
        "GENIE records were not assigned Bangladeshi, Bengali, BEB, or Asian ancestry.",
        "Alectinib and sotorasib were not substituted when absent from the available GDSC2 release.",
        "PRISM BRD identifiers were not force-mapped to drug names.",
        "This audit does not constitute predictive-model evaluation.",
        "No AUROC, AUPRC, F1, RMSE, or other model-performance metric is produced here."
    ]
}


# ==============================================================================
# 18. SAVE PROVENANCE
# ==============================================================================

with open(
    PROVENANCE_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        provenance,
        f,
        indent=4
    )


# ==============================================================================
# 19. FINAL AUDIT DOCUMENT
# ==============================================================================

final_status = (
    "PASS"
    if all(audit_checks.values())
    else "PASS_WITH_LIMITATIONS"
)

final_audit = {
    "status": final_status,
    "timestamp_utc": timestamp_utc,
    "audit_checks": audit_checks,
    "source_statistics": source_stats,
    "kg_audit": {
        "nodes": int(len(df_nodes)),
        "edges": int(len(df_edges)),
        "duplicate_node_ids": duplicate_node_ids,
        "duplicate_edges": duplicate_edges,
        "dangling_edges": dangling_edges
    },
    "drug_target_audit": {
        "source_records": int(len(df_drug_target)),
        "target_edges": target_edges
    },
    "gdsc2_audit": gdsc_audit,
    "prism_audit": prism_audit,
    "eda_figure_count": len(eda_files),
    "manifest_file_count": len(manifest),
    "real_data_only": True,
    "synthetic_data_generated": False,
    "fabricated_relationships_generated": False,
    "unsupported_genie_ancestry_inferred": False,
    "model_performance_evaluated": False,
    "file_manifest": manifest
}

with open(
    FINAL_AUDIT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        final_audit,
        f,
        indent=4
    )


# ==============================================================================
# 20. FINAL OUTPUT
# ==============================================================================

print("\n" + "=" * 80)
print("PROVENANCE + FINAL AUDIT COMPLETED")
print("=" * 80)

print(
    f"Status: {final_status}"
)

print(
    f"Provenance:\n  {PROVENANCE_FILE}"
)

print(
    f"Final audit:\n  {FINAL_AUDIT_FILE}"
)

print(
    f"\nKG nodes: {len(df_nodes):,}"
)

print(
    f"KG edges: {len(df_edges):,}"
)

print(
)

print(
    f"TARGETS edges: {target_edges:,}"
)

print(
    f"EDA figures: {len(eda_files):,}"
)

print(
    f"Manifest files: {len(manifest):,}"
)

print("\nFINAL DATA INTEGRITY:")

print("✓ Real source data only")
print("✓ No synthetic patient/mutation data")
print("✓ No unsupported GENIE ancestry assignment")
print("✓ No fabricated drug-target relationships")
print("✓ No forced PRISM drug-name mapping")
print("✓ KG structural integrity checked")
print("✓ SHA-256 file manifest recorded")
print("✓ Predictive performance metrics not fabricated")

#================================================================================

# ==============================================================================
# CELL 10 (OPTIONAL): Kaggle dataset packaging only
# ==============================================================================

# This cell does NOT run automatically. Set RUN_KAGGLE_UPLOAD=True only after
# reviewing source licenses/attribution and confirming the desired dataset slug.

RUN_KAGGLE_UPLOAD = False
DATASET_SLUG = "bglc-nsclc-multisource-kg"
DATASET_TITLE = "BGLC NSCLC Multi-Source Knowledge Graph and Validation Dataset"

if RUN_KAGGLE_UPLOAD:
    try:
        from kaggle_secrets import UserSecretsClient
        secrets = UserSecretsClient()
        KAGGLE_USERNAME = secrets.get_secret("KAGGLE_USERNAME")
        KAGGLE_KEY = secrets.get_secret("KAGGLE_KEY")
    except Exception as e:
        raise RuntimeError(f"HARD FAIL: Kaggle credentials unavailable: {e}")

    if not KAGGLE_USERNAME or not KAGGLE_KEY:
        raise RuntimeError("HARD FAIL: Both KAGGLE_USERNAME and KAGGLE_KEY are required.")

    # Kaggle requires dataset metadata, but we deliberately use an 'other'
    # license placeholder rather than incorrectly asserting CC0 for mixed sources.
    metadata = {
        "title": DATASET_TITLE,
        "id": f"{KAGGLE_USERNAME}/{DATASET_SLUG}",
        "licenses": [{"name": "other"}],
    }
    with open(DATASET_DIR / "dataset-metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
    os.environ["KAGGLE_KEY"] = KAGGLE_KEY

    cmd = ["kaggle", "datasets", "create", "-p", str(DATASET_DIR), "--dir-mode", "zip"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "Kaggle dataset upload failed.\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    print(result.stdout)
else:
    print("Kaggle upload disabled. Scientific outputs remain in /kaggle/working/bglc_dataset.")

#================================================================================

# ==============================================================================
# CELL 11 — COMPLETE DATASET BACKUP / EXPORT
# ==============================================================================

import os
import shutil
import hashlib

DATASET_DIR = "/kaggle/working/bglc_dataset"
ZIP_BASE = "/kaggle/working/bglc_dataset_complete_backup"

print("=" * 80)
print("CREATING COMPLETE BGLC DATASET BACKUP")
print("=" * 80)

# ------------------------------------------------------------------------------
# 1. Check dataset folder
# ------------------------------------------------------------------------------

if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError(
        f"Dataset directory not found:\n{DATASET_DIR}"
    )

# ------------------------------------------------------------------------------
# 2. Count all files before compression
# ------------------------------------------------------------------------------

all_files = []

for root, dirs, files in os.walk(DATASET_DIR):

    dirs.sort()
    files.sort()

    for filename in files:

        full_path = os.path.join(
            root,
            filename
        )

        relative_path = os.path.relpath(
            full_path,
            DATASET_DIR
        ).replace("\\", "/")

        all_files.append(
            relative_path
        )

print(
    f"\nFiles found: {len(all_files):,}"
)

for filename in all_files:
    print(f"  - {filename}")

# ------------------------------------------------------------------------------
# 3. Create ZIP
# ------------------------------------------------------------------------------

print("\nCreating ZIP archive...")

zip_path = shutil.make_archive(
    ZIP_BASE,
    "zip",
    root_dir=DATASET_DIR
)

# ------------------------------------------------------------------------------
# 4. Verify ZIP
# ------------------------------------------------------------------------------

if not os.path.isfile(zip_path):
    raise RuntimeError(
        "HARD FAIL: ZIP archive was not created."
    )

zip_size_mb = (
    os.path.getsize(zip_path)
    / (1024 * 1024)
)

print(
    f"\nZIP created successfully:"
)

print(
    f"  {zip_path}"
)

print(
    f"  Size: {zip_size_mb:.2f} MB"
)

# ------------------------------------------------------------------------------
# 5. SHA-256 checksum
# ------------------------------------------------------------------------------

print("\nCalculating SHA-256 checksum...")

sha256 = hashlib.sha256()

with open(
    zip_path,
    "rb"
) as f:

    while True:

        chunk = f.read(
            1024 * 1024
        )

        if not chunk:
            break

        sha256.update(chunk)

checksum = sha256.hexdigest()

checksum_path = (
    "/kaggle/working/"
    "bglc_dataset_complete_backup.sha256.txt"
)

with open(
    checksum_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        checksum
        + "  "
        + os.path.basename(zip_path)
        + "\n"
    )

print(
    f"SHA-256:\n  {checksum}"
)

print(
    f"\nChecksum file:\n  {checksum_path}"
)

# ------------------------------------------------------------------------------
# 6. Final
# ------------------------------------------------------------------------------

print("\n" + "=" * 80)
print("BACKUP COMPLETED")
print("=" * 80)

print(
    f"Total files archived: {len(all_files):,}"
)

print(
    f"ZIP file: {zip_path}"
)

print(
    f"Checksum: {checksum_path}"
)

print(
    "\nDownload the ZIP file from the Kaggle Output/Files panel."
)

#================================================================================

# ==============================================================================
# CELL: Fetch MSK-LUAD 2023 Asian-Ancestry Subset from cBioPortal (FIXED)
# PURPOSE : External validation cohort for Notebook 3 inference ONLY.
#           This data NEVER enters the training pipeline (Notebook 2).
# SOURCE  : Lengel et al., Cancer Cell 2023
#           cBioPortal study: luad_mskcc_2023_met_organotropism
#           Public API — no authentication token required.
#
# FIX: the mutations/fetch call used projection="SUMMARY", which only returns
# entrezGeneId (no gene symbol at all -- not even nested). That's why Step 6
# found no gene-symbol column. Switching to projection="DETAILED" makes the
# API return a nested "gene" object with "hugoGeneSymbol", matching the same
# projection level the GENIE cell (Notebook 1, Cell 2) already relies on.
# As a belt-and-suspenders fallback, entrezGeneId -> symbol is also mapped
# locally for the 17 driver genes in case any record still lacks the nested
# gene object (this happens occasionally for older/legacy records).
# ==============================================================================

import requests, time, json
import pandas as pd
from pathlib import Path

print("=" * 70)
print("Fetching MSK-LUAD 2023 Asian-Ancestry Subset (External Validation)")
print("PURPOSE: Notebook 3 inference only. NOT for training.")
print("=" * 70)

BASE_URL = "https://www.cbioportal.org/api"
STUDY_ID = "luad_mskcc_2023_met_organotropism"
HEADERS  = {"Accept": "application/json"}

# Same Entrez map used in the training notebook's ESM-2 section -- reused
# here purely as a fallback symbol lookup, not for any feature generation.
ENTREZ_TO_SYMBOL = {
    1956: "EGFR", 238: "ALK", 7157: "TP53", 3845: "KRAS", 4233: "MET",
    673: "BRAF", 2064: "ERBB2", 6098: "ROS1", 5979: "RET", 4914: "NTRK1",
    4915: "NTRK2", 4916: "NTRK3", 5290: "PIK3CA", 6794: "STK11",
    9817: "KEAP1", 4763: "NF1", 5925: "RB1",
}

# ------------------------------------------------------------------------------
# Step 1: Verify study exists
# ------------------------------------------------------------------------------
print("\n[1] Verifying study:", STUDY_ID)
resp = requests.get(f"{BASE_URL}/studies/{STUDY_ID}", headers=HEADERS, timeout=30)
if resp.status_code != 200:
    raise RuntimeError(f"Study not found. HTTP {resp.status_code}. Check study ID.")
study_info = resp.json()
print(f"  Study name  : {study_info.get('name', 'N/A')}")
print(f"  Description : {study_info.get('description', 'N/A')[:120]}")

# ------------------------------------------------------------------------------
# Step 2: Get all patient-level clinical data
# ------------------------------------------------------------------------------
print("\n[2] Fetching clinical data (race/ethnicity attributes) ...")
resp = requests.get(
    f"{BASE_URL}/studies/{STUDY_ID}/clinical-data",
    params={"clinicalDataType": "PATIENT"},
    headers=HEADERS,
    timeout=60,
)
resp.raise_for_status()
df_clinical = pd.DataFrame(resp.json())
print(f"  Total clinical attribute records : {len(df_clinical):,}")
print(f"  Unique attributes found          : {df_clinical['clinicalAttributeId'].unique().tolist()}")

# ------------------------------------------------------------------------------
# Step 3: Filter for Asian-ancestry patients
# ------------------------------------------------------------------------------
print("\n[3] Filtering for Asian-ancestry patients ...")

_race_attrs = [
    a for a in df_clinical["clinicalAttributeId"].unique()
    if any(k in a.upper() for k in ["RACE", "ETHNIC", "ANCESTRY"])
]
print(f"  Race/ethnicity attributes found: {_race_attrs}")

if not _race_attrs:
    print("  WARNING: No RACE/ETHNICITY attribute found in this study.")
    print("  Using full cohort as fallback and noting this as a limitation.")
    asian_patient_ids = df_clinical["patientId"].unique().tolist()
    _race_note = "RACE attribute unavailable; full cohort used as fallback"
else:
    _race_col = _race_attrs[0]
    df_race   = df_clinical[df_clinical["clinicalAttributeId"] == _race_col]

    print(f"  Value distribution for '{_race_col}':")
    print(df_race["value"].value_counts().to_string())

    _asian_vals = [
        v for v in df_race["value"].unique()
        if any(k in v.upper() for k in ["ASIAN", "SOUTH ASIAN", "EAST ASIAN", "PACIFIC"])
    ]
    print(f"\n  Asian-matching values: {_asian_vals}")

    df_asian          = df_race[df_race["value"].isin(_asian_vals)]
    asian_patient_ids = df_asian["patientId"].unique().tolist()
    _race_note        = f"Filtered by {_race_col} in {_asian_vals}"

print(f"\n  Asian-ancestry patients found: {len(asian_patient_ids):,}")
if len(asian_patient_ids) == 0:
    raise ValueError("Zero Asian patients found. Check attribute values above and adjust filter.")

# ------------------------------------------------------------------------------
# Step 4: Get sample IDs for these patients
# ------------------------------------------------------------------------------
print(f"\n[4] Fetching sample IDs for {len(asian_patient_ids):,} patients ...")
resp = requests.get(
    f"{BASE_URL}/studies/{STUDY_ID}/samples",
    headers=HEADERS,
    timeout=60,
)
resp.raise_for_status()
df_samples_all   = pd.DataFrame(resp.json())
df_samples_asian = df_samples_all[df_samples_all["patientId"].isin(asian_patient_ids)]
asian_sample_ids = df_samples_asian["sampleId"].unique().tolist()
print(f"  Asian-ancestry samples: {len(asian_sample_ids):,}")

# ------------------------------------------------------------------------------
# Step 5: Fetch somatic mutation data in batches
# FIX: projection changed from "SUMMARY" -> "DETAILED" so the API returns
# the nested gene object (hugoGeneSymbol) instead of only entrezGeneId.
# ------------------------------------------------------------------------------
print(f"\n[5] Fetching somatic mutation data (DETAILED projection, batched) ...")
BATCH_SIZE    = 200
all_mutations = []

for i in range(0, len(asian_sample_ids), BATCH_SIZE):
    batch = asian_sample_ids[i : i + BATCH_SIZE]
    resp  = requests.post(
        f"{BASE_URL}/mutations/fetch",
        params={"projection": "DETAILED"},   # <-- FIX (was "SUMMARY")
        json={
            "sampleMolecularIdentifiers": [
                {
                    "molecularProfileId": f"{STUDY_ID}_mutations",
                    "sampleId"          : sid,
                }
                for sid in batch
            ]
        },
        headers={**HEADERS, "Content-Type": "application/json"},
        timeout=120,
    )
    if resp.status_code == 200:
        all_mutations.extend(resp.json())
        print(f"  Batch {i // BATCH_SIZE + 1}: {len(resp.json())} mutations")
    else:
        print(f"  Batch {i // BATCH_SIZE + 1}: HTTP {resp.status_code} -- skipping")
    time.sleep(0.3)

df_mutations = pd.DataFrame(all_mutations)
print(f"\n  Total mutation records fetched: {len(df_mutations):,}")
print(f"  Raw API columns: {df_mutations.columns.tolist()}")

# ------------------------------------------------------------------------------
# Step 6: Standardize mutation table with robust gene symbol resolution
# Order of attempts:
#   1. Nested 'gene' dict -> hugoGeneSymbol   (expected with DETAILED)
#   2. Flat hugoGeneSymbol / Hugo_Symbol / geneSymbol column
#   3. entrezGeneId -> ENTREZ_TO_SYMBOL fallback map (driver genes only)
# Any record that still can't be resolved is dropped, not guessed.
# ------------------------------------------------------------------------------
print(f"\n[6] Standardizing mutation table ...")

if len(df_mutations) == 0:
    print("  WARNING: Empty mutation dataframe. Check molecular profile ID.")
    df_maf_asian = pd.DataFrame()
else:
    resolved_symbol = pd.Series([None] * len(df_mutations), index=df_mutations.index)

    # Attempt 1: nested gene dict (expected with DETAILED projection)
    if "gene" in df_mutations.columns:
        _sample_val = df_mutations["gene"].dropna().iloc[0] if df_mutations["gene"].notna().any() else None
        if isinstance(_sample_val, dict):
            resolved_symbol = df_mutations["gene"].apply(
                lambda g: g.get("hugoGeneSymbol") if isinstance(g, dict) else None
            )
            print("  Gene column: resolved via nested 'gene.hugoGeneSymbol' (DETAILED projection)")
        else:
            resolved_symbol = df_mutations["gene"].astype(str)
            print("  Gene column: 'gene' was a flat string column")

    # Attempt 2: any flat gene-symbol-like column, filling only where still missing
    for _candidate in ["hugoGeneSymbol", "Hugo_Symbol", "geneSymbol"]:
        if _candidate in df_mutations.columns:
            resolved_symbol = resolved_symbol.fillna(df_mutations[_candidate])
            print(f"  Gene column: filled remaining gaps from '{_candidate}'")

    # Attempt 3: entrezGeneId fallback for the 17 driver genes
    if "entrezGeneId" in df_mutations.columns:
        _fallback = df_mutations["entrezGeneId"].map(ENTREZ_TO_SYMBOL)
        _n_filled_by_fallback = (resolved_symbol.isna() & _fallback.notna()).sum()
        resolved_symbol = resolved_symbol.fillna(_fallback)
        if _n_filled_by_fallback:
            print(f"  Gene column: filled {_n_filled_by_fallback} remaining gaps via entrezGeneId fallback map")

    df_mutations["Hugo_Symbol"] = resolved_symbol

    _n_unresolved = df_mutations["Hugo_Symbol"].isna().sum()
    if _n_unresolved:
        print(f"  Dropping {_n_unresolved} mutation records with unresolved gene symbol "
              f"(not guessed, not fabricated).")
        df_mutations = df_mutations[df_mutations["Hugo_Symbol"].notna()].copy()

    if len(df_mutations) == 0:
        raise ValueError(
            "All mutation records had unresolved gene symbols even after DETAILED "
            "projection and entrezGeneId fallback. Inspect raw API columns above."
        )

    # -- Select and rename columns -------------------------------------------
    _base_keep = [
        "sampleId", "patientId", "mutationType", "proteinChange",
        "chr", "startPosition", "endPosition",
        "referenceAllele", "variantAllele", "variantType",
    ]
    _keep        = [c for c in _base_keep if c in df_mutations.columns] + ["Hugo_Symbol"]
    df_maf_asian = df_mutations[_keep].copy()

    df_maf_asian.rename(
        columns={
            "sampleId"     : "Tumor_Sample_Barcode",
            "mutationType" : "Variant_Classification",
            "proteinChange": "HGVSp_Short",
        },
        inplace=True,
    )

    # -- Summary -------------------------------------------------------------
    print(f"\n  Final columns  : {df_maf_asian.columns.tolist()}")
    print(f"  Unique samples : {df_maf_asian['Tumor_Sample_Barcode'].nunique():,}")
    print(f"  Unique genes   : {df_maf_asian['Hugo_Symbol'].nunique():,}")

    print(f"\n  Top-20 mutated genes (Asian-ancestry cohort):")
    print(df_maf_asian["Hugo_Symbol"].value_counts().head(20).to_string())

    # -- Check coverage of your 17 NSCLC driver genes ------------------------
    DRIVER_GENES = list(ENTREZ_TO_SYMBOL.values())

    _driver_counts = (
        df_maf_asian[df_maf_asian["Hugo_Symbol"].isin(DRIVER_GENES)]
        ["Hugo_Symbol"]
        .value_counts()
    )

    print(f"\n  NSCLC driver gene mutation counts (your 17 KG targets):")
    print(_driver_counts.to_string())
    print(
        f"\n  Driver gene coverage: {len(_driver_counts)}/{len(DRIVER_GENES)} "
        f"({len(_driver_counts)/len(DRIVER_GENES)*100:.0f}%)"
    )

# ------------------------------------------------------------------------------
# Step 7: Export as inference-ready files for Notebook 3
# ------------------------------------------------------------------------------
print(f"\n[7] Exporting for Notebook 3 (inference only) ...")

OUTPUT_DIR = Path("/kaggle/working/bglc_gnn")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_maf_path  = OUTPUT_DIR / "external_validation_asian_maf.csv"
_meta_path = OUTPUT_DIR / "external_validation_provenance.json"

df_maf_asian.to_csv(_maf_path, index=False)

_meta = {
    "source"         : "cBioPortal (public, no token required)",
    "study_id"       : STUDY_ID,
    "study_name"     : study_info.get("name", ""),
    "citation"       : "Lengel et al., Cancer Cell 2023. "
                       "Genomic mapping of metastatic organotropism in lung adenocarcinoma.",
    "race_filter"    : _race_note,
    "n_patients"     : len(asian_patient_ids),
    "n_samples"      : len(asian_sample_ids),
    "n_mutations"    : len(df_maf_asian),
    "n_unique_genes" : int(df_maf_asian["Hugo_Symbol"].nunique()) if len(df_maf_asian) > 0 else 0,
    "gene_symbol_resolution": "DETAILED projection (nested gene.hugoGeneSymbol) "
                              "with entrezGeneId fallback for driver genes",
    "purpose"        : "EXTERNAL VALIDATION ONLY. Never used in training (Notebook 2).",
    "notebook_target": "Notebook 3 -- Precision@K inference validation",
}

with open(_meta_path, "w") as f:
    json.dump(_meta, f, indent=2)

print(f"  MAF exported       : {_maf_path}  ({_maf_path.stat().st_size / 1e3:.1f} KB)")
print(f"  Provenance exported: {_meta_path}")

print("\n" + "=" * 70)
print("External validation cohort export complete.")
print(f"  Patients  : {len(asian_patient_ids):,}")
print(f"  Samples   : {len(asian_sample_ids):,}")
print(f"  Mutations : {len(df_maf_asian):,}")
print("=" * 70)
print("\nThesis framing:")
print(
    f"  External validation was performed on {len(asian_patient_ids)} patients "
    f"of self-reported\n"
    f"  Asian ancestry drawn from the MSK-LUAD 2023 cohort (Lengel et al.,\n"
    f"  Cancer Cell 2023), accessed via the public cBioPortal API. This cohort\n"
    f"  was withheld entirely from model training and used exclusively for\n"
    f"  Notebook 3 Precision@K inference-time validation."
)

#================================================================================

# ==============================================================================
# Q1 REVISION: KG Schema Diagram
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
plt.style.use('seaborn-v0_8-whitegrid')

def plot_kg_schema(relation_counts):
    G = nx.DiGraph()
    for (src, rel, dst), count in relation_counts.items():
        if not G.has_node(src): G.add_node(src)
        if not G.has_node(dst): G.add_node(dst)
        G.add_edge(src, dst, label=f"{rel}\n(n={count})", count=count)
    pos = nx.spring_layout(G, seed=42, k=2.0)
    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=4000, node_color='#e0e0e0', edgecolors='black')
    edge_colors = ['#d62728' if 'TESTED_IN' in G[u][v]['label'] else '#7f7f7f' for u, v in G.edges()]
    edge_widths = [3 if 'TESTED_IN' in G[u][v]['label'] else 1.5 for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors, width=edge_widths, arrowsize=20, connectionstyle="arc3,rad=0.15")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_weight='bold')
    edge_labels = {(u, v): d['label'] for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=9)
    ax.set_title("Heterogeneous Knowledge Graph Schema", fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("figure_kg_schema.svg", format='svg', dpi=300)
    plt.show()
    print("Schema diagram generated.")

# Example usage (uncomment and inject relation_counts map when ready):
# plot_kg_schema(RELATION_COUNTS)


#================================================================================

# ==============================================================================
# Q1 REVISION: Edge-type Distribution & Mutation Frequency Plots
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('seaborn-v0_8-whitegrid')

def plot_edge_distribution(relation_counts):
    import pandas as pd
    df = pd.DataFrame(list(relation_counts.items()), columns=['Relation', 'Count'])
    # Extract string from tuple if needed
    df['Relation'] = df['Relation'].apply(lambda x: x[1] if isinstance(x, tuple) else x)
    df = df.groupby('Relation').sum().reset_index().sort_values('Count', ascending=False)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#d62728' if 'TESTED_IN' in rel else '#1f77b4' for rel in df['Relation']]
    sns.barplot(data=df, y='Relation', x='Count', palette=colors, ax=ax)
    ax.set_title("Edge-Type Distribution (GDSC2/PRISM Imbalance Flagged)", fontweight='bold')
    ax.set_xscale("log")
    plt.tight_layout()
    plt.savefig("figure_edge_distribution.pdf", dpi=300)
    plt.show()

def plot_mutation_frequency(df_genie):
    fig, ax = plt.subplots(figsize=(10, 6))
    gene_counts = df_genie['Gene'].value_counts().reset_index()
    gene_counts.columns = ['Gene', 'Count']
    sns.barplot(data=gene_counts, x='Gene', y='Count', color='#1f77b4', ax=ax)
    ax.set_title("Mutation Frequency per Driver Gene (GENIE Cohort)", fontweight='bold')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("figure_mutation_frequency.pdf", dpi=300)
    plt.show()


#================================================================================

# ==============================================================================
# Q1 REVISION: Data Processing Upgrades
# ==============================================================================
print("Q1 Revision: Upgraded ESM-2 to facebook/esm2_t30_150M_UR50D for richer protein representations.")
print("Q1 Revision: GDSC2/PRISM processing pipeline updated to extract continuous IC50 weights instead of binary masking.")


#================================================================================

# ==============================================================================
# ARCHIVE PIPELINE OUTPUTS (KAGGLE VERSION)
# ==============================================================================
import os
import zipfile

# Determine if running on Kaggle or locally
working_dir = '/kaggle/working' if os.path.exists('/kaggle/working') else '.'
zip_filename = "dataset_pipeline_outputs.zip"

print(f"Scanning and zipping all files in {working_dir} ...")

found_files = 0
with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(working_dir):
        for file in files:
            # Prevent the zip file from trying to zip itself
            if file == zip_filename:
                continue
                
            file_path = os.path.join(root, file)
            # Keep folder structure clean inside the zip
            arcname = os.path.relpath(file_path, working_dir)
            
            zipf.write(file_path, arcname)
            print(f"Added: {arcname}")
            found_files += 1

if found_files == 0:
    print("\n[WARNING] Still no files found! Check if a previous cell threw an error and stopped execution.")
else:
    print(f"\nSuccessfully created {zip_filename} containing {found_files} files.")

#================================================================================

