# Sourced by every job script. Fill in CONDA_ENV (or pass it: CONDA_ENV=bkms sbatch ... / bash ...).
CONDA_ENV="${CONDA_ENV:-}"     # conda env name, e.g. bkms (required)

: "${CONDA_ENV:?set CONDA_ENV in setup/env.sh or pass CONDA_ENV=<env>}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
