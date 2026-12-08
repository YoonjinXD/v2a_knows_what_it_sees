# Shared by the pipeline steps. Sourced, not executed.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
# The Python to run with: $PYTHON if set, else the repo's .venv (00_setup.sh), else python3 on the PATH.
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi
# Parallel workers for decoding media (default: the CPU count, at most 8).
WORKERS="${WORKERS:-$("$PYTHON" -c 'import os; print(min(8, os.cpu_count() or 1))')}"

# train <script> <name> [key=value ...]: train a run unless this machine already has its checkpoint
# (outputs/stage1/<name>/best.pt). The repo ships every run's results in evaluation/results/; training here
# replaces them (--overwrite). To train a run again, delete its outputs/stage1/<name>/.
train() {
    local script="$1" name="$2"
    shift 2
    if [[ -f "outputs/stage1/$name/best.pt" ]]; then
        echo "skip $name: outputs/stage1/$name/best.pt exists"
        return 0
    fi
    "$PYTHON" "method_b/scripts/$script" --name "$name" --overwrite "$@"
}
