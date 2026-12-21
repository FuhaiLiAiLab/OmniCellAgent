"""Paths the mini omic pipeline reads; in the agent these come from configs/paths.yaml."""
import os
from pathlib import Path

# Metacell source: "oca" (the OCA MC2 metacell release, the default, as the agent's paths.yaml
# sets external.oca_release_root) or "celltosg" (OmniCellTOSG v3); set OMIC_DATA_SOURCE=celltosg
# to read the latter
DATA_SOURCE = os.environ.get("OMIC_DATA_SOURCE", "oca")
# OCA metacell release: OCA_METACELL_METADATA.csv.gz and groups/<study>/<group>/metacell_counts.h5ad
OCA_RELEASE_ROOT = ("/storage3/fs1/fuhai.li/Active/lyifei/OmniCellAgent/deliverables/"
                    "downstream_handoff_20261111/metacells")

# OmniCellTOSG code checkout (provides CellTOSG_Loader); external.omnicell_root in paths.yaml
OMNICELL_ROOT = "/storage3/fs1/fuhai.li/Active/di.huang/Research/LLM/OmniCellTOSG"
# OmniCellTOSG v3 dataset; external.omnicell_data_root in paths.yaml. configs/paths.yaml is
# gitignored (not part of bb92fab): the reference run set this path in its own paths.yaml, and
# the main checkout's configs/paths.yaml still names the older OmniCellTOSG_dataset
OMNICELL_DATA_ROOT = "/storage3/fs1/fuhai.li/Active/Shared/dataset/OmniCellTOSG_dataset_v3"
# KEGG / pathway plot script; enrichment.kegg_script in paths.yaml
KEGG_SCRIPT = str(Path(__file__).resolve().with_name("kegg_simple.R"))
# HGNC protein-coding snapshot (1.4 MB data file, tracked at tools/omic_tools/reference/ and
# identical in bb92fab); read in place rather than copied
HGNC_REFERENCE = str(Path(__file__).resolve().parent.parent / "omic_tools" / "reference"
                     / "hgnc_protein_coding.tsv")
# Donor sex of the PDAC study GSE202051, which the OCA release does not record (Hwang et al. 2022,
# Suppl. Table 1); read in place rather than copied
PDAC_SEX_SIDECAR = str(Path(__file__).resolve().parent.parent / "omic_tools" / "GSE202051_sex_sidecar.csv")
