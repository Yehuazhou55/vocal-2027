#!/bin/bash

# Unload MPI modules to avoid library conflicts
module unload openmpi 2>/dev/null || true
module unload hpcx 2>/dev/null || true

# Clear library paths
export LD_PRELOAD=
unset LD_LIBRARY_PATH

# Run the experiment
cd /opt/data/private/projects
source /opt/data/private/projects/venv/bin/activate
cd javed/paper4/code

set -euo pipefail
cd "$(dirname "$0")"
WORKERS=${WORKERS:-4}
mkdir -p logs

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 1. OULAD cache (skipped if cache/oulad_base.npz is present)
[ -f cache/oulad_base.npz ] || python prep_oulad.py 2>&1 | tee logs/prep_oulad.log

# 2. classical OULAD baselines (CPU)
python -W ignore baselines_oulad.py 2>&1 | tee logs/baselines_oulad.log

# 3. ProFuse, ablations, robustness, neural baselines: 13 variants x 6 weeks x 5 seeds
python -W ignore train_oulad.py --workers "$WORKERS" 2>&1 | tee logs/train_oulad.log

# 4. learner profiles at weeks 12 and 25
for w in 12 25; do
  python -W ignore profiles_oulad.py --week "$w" 2>&1 | tee "logs/profiles_w$w.log"
done

# 5. ASSISTments skill-level competency (knowledge tracing)
python -W ignore run_assist.py 2>&1 | tee logs/assist.log

# 6. xAPI generalisation check (CPU)
[ -f results/xapi/xapi_folds.csv ] || python -W ignore run_xapi.py 2>&1 | tee logs/xapi.log

# 7. tables and figures
python -W ignore make_tables.py 2>&1 | tee logs/tables.log
python -W ignore make_figures.py 2>&1 | tee logs/figures.log

# 8. pack the results to bring back
tar czf results_bundle.tgz results logs ../paper/figs ../paper/tables
echo "done -> results_bundle.tgz"
