#!/bin/bash
#PBS -N egcg_final
#PBS -q cpu
#PBS -l select=1:ncpus=32:mem=48gb:feature=cpu
#PBS -l walltime=48:00:00
#PBS -o /home/fulopj/drx-run/DrugEx/.worktrees/egcg/tutorial/advanced/rocs/egcg/logs/
#PBS -e /home/fulopj/drx-run/DrugEx/.worktrees/egcg/tutorial/advanced/rocs/egcg/logs/

# Final EGCG configuration. One arm per submission; EGCG_EPSILON selects it.
#   qsub -v EGCG_EPSILON=0.1 submit_final.sh
#
# 32 cores: measured scaling showed no gain beyond ~16 workers (64 molecules at
# n_jobs 16/64/190 took 172.5/170.6/171.7 s), because conformer generation is
# serial across molecules and is ~86% of the runtime.

set -euo pipefail
WORKTREE=/home/fulopj/drx-run/DrugEx/.worktrees/egcg
EXPDIR="$WORKTREE/tutorial/advanced/rocs/egcg"
mkdir -p "$EXPDIR/logs"

export PYTHONPATH="$WORKTREE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EGCG_EPSILON="${EGCG_EPSILON:-0.2}"
export EGCG_ARM="eps${EGCG_EPSILON}"
export TMPDIR="/scratch/$USER/egcg_final.${PBS_JOBID:-local}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT

cd "$EXPDIR"
echo "host $(hostname) | arm $EGCG_ARM | epsilon $EGCG_EPSILON | commit $(git -C "$WORKTREE" rev-parse --short HEAD)"
mkdir -p "final_out/$EGCG_ARM"

/home/fulopj/miniconda3/envs/drugex/bin/python -m jupyter nbconvert \
    --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=egcg-drugex \
    --output "executed_${EGCG_ARM}.ipynb" \
    --output-dir "$EXPDIR/final_out/$EGCG_ARM" \
    egcg_final.ipynb

echo "done: final_out/$EGCG_ARM/executed_${EGCG_ARM}.ipynb"
