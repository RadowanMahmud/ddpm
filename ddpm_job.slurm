#!/bin/bash
#SBATCH --job-name=ddpm-sysu
#SBATCH --account=mlia
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=ddpm_%j.out
#SBATCH --error=ddpm_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=snf4za@virginia.edu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load miniforge
eval "$(conda shell.bash hook)"
set +u; conda activate ddpm; set -u
export PYTHONNOUSERSITE=1

which python
python -c "import sys, PIL, torch; print(sys.prefix, torch.__version__, torch.cuda.is_available())"

nvidia-smi
bash run_all.sh
