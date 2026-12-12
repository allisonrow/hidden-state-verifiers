#!/bin/bash
# Stream a Kaggle notebook's live log to a file (Ctrl-C to stop).
# Usage: scripts/kaggle_logs.sh <owner>/<notebook>
# If ~/.kaggle/accounts/<owner>.token exists, it is used and the log goes to
# artifacts/kaggle/accounts/<owner>/logs/<notebook>.log, as the driver's
# --account does. Otherwise the default token is used and the log goes to
# artifacts/kaggle/logs/<notebook>.log.
set -u
cd "$(dirname "$0")/.."
kernel=$1
owner=${kernel%%/*}
token=$HOME/.kaggle/accounts/$owner.token
if [ -f "$token" ]; then
    export KAGGLE_API_TOKEN=$token
    logs=artifacts/kaggle/accounts/$owner/logs
else
    unset KAGGLE_API_TOKEN
    logs=artifacts/kaggle/logs
fi
log=$logs/$(basename "$kernel").log
mkdir -p "$logs"
echo "streaming $kernel to $log"
.tools/kaggle-cli/bin/kaggle kernels logs -f "$kernel" | tee "$log"
