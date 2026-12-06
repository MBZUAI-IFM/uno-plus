# Roots for the evaluation harness. Source this, or export the two variables.
#
#   UNO_REPO       the repository checkout; `evaluation` is imported from here
#   UNO_EVAL_ROOT  where runs, logs and caches are written — never $HOME
#
# UNO_EVAL_ROOT defaults to $TMPDIR because a full home kills a running job
# mid-write; point it at shared storage for real runs.
UNO_REPO=${UNO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
UNO_EVAL_ROOT=${UNO_EVAL_ROOT:-${TMPDIR:-/tmp}/uno-eval}
export UNO_REPO UNO_EVAL_ROOT
export PYTHONPATH="$UNO_REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$UNO_EVAL_ROOT"/{runs/logs,cache,nltk_data}
