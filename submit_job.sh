#!/bin/bash
#SBATCH -J potency_prediction             # Job name.
#SBATCH -A coc                            # PACE account.
#SBATCH -N 1                              # 1 node per target.
#SBATCH --gres=gpu:1                      # 1 GPU.
#SBATCH -t 16:00:00                       # 16-hour wall time limit.
#SBATCH --mem=1024G                       # 1 TB memory maximum.
#SBATCH --array=0-51                      # Array index of 52 target/threshold pairs.
#SBATCH -o logs/target_%a.out             # Per-task log file.

# All target/threshold pairs; index corresponds to SLURM array task ID.
JOBS=( "p53 5.5" "p53 5.6" "p53 5.8" "p53 6.0" "ACE2 9.5" "ACE2 9.58" "ACE2 9.82" "Mtb_DprE1 5.8" "Mtb_DprE1 6.0" "Mtb_DprE1 6.94" "Mtb_DprE1 7.0" "Mtb_DprE1 7.73" "Mtb_DprE1 8.0" "PCSK9 5.51" "PCSK9 5.67" "PCSK9 5.9" "PCSK9 6.0" "PCSK9 7.0" "Pf_DHODH 5.5" "Pf_DHODH 5.65" "Pf_DHODH 5.9" "Pf_DHODH 6.0" "Pf_DHODH 7.0" "neuraminidase 6.0" "neuraminidase 6.07" "neuraminidase 6.88" "neuraminidase 7.0" "neuraminidase 7.6" "neuraminidase 8.0" "insulin_receptor 5.62" "insulin_receptor 6.0" "insulin_receptor 6.53" "insulin_receptor 7.0" "insulin_receptor 7.47" "insulin_receptor 8.0" "reverse_transcriptase 5.4" "reverse_transcriptase 5.5" "reverse_transcriptase 5.65" "reverse_transcriptase 6.0" "reverse_transcriptase 7.0" "reverse_transcriptase 8.0" "BACE1 5.39" "BACE1 6.0" "BACE1 6.43" "BACE1 7.0" "BACE1 7.49" "BACE1 8.0" "NPC1 5.45" "NPC1 6.0" "NPC1 7.0" "NPC1 7.04" "NPC1 8.0" )

# Extract target and threshold for this array task.
CURRENT_JOB=${JOBS[$SLURM_ARRAY_TASK_ID]}
read -r TARGET THRESH <<< "$CURRENT_JOB"

# --- 1. CONDA INITIALIZATION ---
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate qiskit_env

# --- 2. LOAD SYSTEM CUDA ---
module load cuda/12.1

# --- 3. DEFINE ABSOLUTE PATHS ---
MY_ENV="/home/hice1/sgarg349/.conda/envs/potency_prediction_research"
NV_LINK_LIB="$MY_ENV/lib/python3.10/site-packages/nvidia/nvjitlink/lib"
CUSPARSE_LIB="$MY_ENV/lib/python3.10/site-packages/nvidia/cusparse/lib"
CUBLAS_LIB="$MY_ENV/lib/python3.10/site-packages/nvidia/cublas/lib"
CUSOLVER_LIB="$MY_ENV/lib/python3.10/site-packages/nvidia/cusolver/lib"

# --- 4. OVERRIDE LIBRARY PATH ---
# Conda env paths prepended to ensure correct nvjitlink version is used over PACE's system version.
export LD_LIBRARY_PATH="$NV_LINK_LIB:$CUSPARSE_LIB:$CUBLAS_LIB:$CUSOLVER_LIB:$LD_LIBRARY_PATH"

# --- 5. EXECUTION ---
echo "Processing Target: $TARGET at Threshold: $THRESH"
echo "Using Library Path: $LD_LIBRARY_PATH"
python -u main.py "$TARGET" "$THRESH"