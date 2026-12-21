# Data kept outside this repository

| File | Size | Put it in | Source |
|---|---|---|---|
| `tm_game_lineups.csv.gz`, `tm_appearances.csv.gz`, `tm_game_events.csv.gz` | 216 MB | `1_Source_Code/data/external/2026-10-26_round3/` | Transfermarkt datasets (github.com/dcaribou/transfermarkt-datasets); `scripts/download_availability_round3.py` re-downloads the snapshot recorded in `download_audit.json` |
| `availability/` | 22 MB | `1_Source_Code/data/external/2026-10-26_round3/availability/` | github.com/withqwerty/availability-data (licence unclear; used only in an ablation) |
| `tabpfn_weights/v2/` | 28 MB | `1_Source_Code/data/external/tabpfn_weights/v2/` | TabPFN v2 classifier weights, Prior Labs on Hugging Face |

A copy of all three is kept on Google Drive and shared on request. The complete project, with these files included,
is packaged separately for Moodle.

## Running in Google Colab

Open `1_Source_Code/COMP3057_demo.ipynb` in Colab from this repository, add a first cell that clones the repository,
installs `requirements.txt` and changes into `1_Source_Code/`, then run all cells (CPU is enough). Plan E's training
notebook, `1_Source_Code/colab/COMP3057_plan_e.ipynb`, reads a data bundle from Google Drive that
`tools/make_colab_bundle.py` builds.
