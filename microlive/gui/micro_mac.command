#!/bin/bash
# MicroLive GUI Launcher (macOS)

cd "$HOME" || true

# Find conda even when Finder launches bash without sourcing ~/.zshrc
CONDA_BASE=$(conda info --base 2>/dev/null)
if [ -z "$CONDA_BASE" ]; then
    for candidate in \
        "$HOME/miniconda3" \
        "$HOME/anaconda3" \
        "$HOME/miniforge3" \
        "$HOME/mambaforge" \
        "/opt/anaconda3" \
        "/opt/miniconda3" \
        "/opt/homebrew/Caskroom/miniconda/base" \
        "/opt/homebrew/Caskroom/miniforge/base" \
        "/usr/local/Caskroom/miniconda/base" \
        "/usr/local/anaconda3" \
        "/usr/local/miniconda3"
    do
        if [ -f "$candidate/etc/profile.d/conda.sh" ]; then
            CONDA_BASE="$candidate"
            break
        fi
    done
fi

if [ -z "$CONDA_BASE" ] || [ ! -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    echo "Conda does not appear to be installed or could not be located."
    exit 1
fi

# Source conda shell functions
source "$CONDA_BASE/etc/profile.d/conda.sh"

# Activate the microlive environment
conda activate microlive || {
    echo "Failed to activate the microlive conda environment."
    exit 1
}

if ! command -v microlive >/dev/null 2>&1; then
    echo "The microlive command was not found in the active environment."
    exit 1
fi

# Launch MicroLive using the pip-installed entry point
microlive
