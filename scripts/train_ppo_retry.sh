#!/usr/bin/env bash

set -u

run_name="$1"
shift

state="results/$run_name/training_state.json"

trap 'exit 130' INT
trap 'exit 143' TERM

while true; do

    resume_args=()

    if [[ -f "$state" ]]; then
        resume_args=(--resume)
    elif [[ -f "results/$run_name/config.json" ]]; then
        echo "No committed checkpoint available."
        exit 1
    fi

    PYTHONFAULTHANDLER=1 uv run python scripts/train_ppo.py \
        --run-name "$run_name" \
        "$@" \
        "${resume_args[@]}"

    exit_code=$?

    if [[ "$exit_code" -eq 0 ]]; then
        echo "Training completed successfully."
        exit 0
    fi

    if [[ "$exit_code" -eq 130 || "$exit_code" -eq 143 ]]; then
        exit "$exit_code"
    fi

    if [[ ! -f "$state" ]]; then
        echo "Training crashed before first checkpoint."
        exit "$exit_code"
    fi

    echo "Training crashed (exit code: $exit_code)."
    echo "Restarting in 60 seconds..."

    sleep 60

done