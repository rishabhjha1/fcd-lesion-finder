#!/bin/bash
# Install FCD Lesion Finder with FreeSurfer 7.4.1 and FastSurfer 2.5.4 on Linux.
#
#   sudo apt install -y tcsh bc curl git libgomp1 dcm2niix
#   bash scripts/install.sh [PREFIX]            (default PREFIX: ~/fcdfinder)
#
# Tested setup: Ubuntu 22.04/24.04, NVIDIA driver for CUDA 12. About 20 GB and 30-60 minutes.
# Running it again skips whatever is already installed.
set -eo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="${1:-$HOME/fcdfinder}"
CUDA="${TORCH_BACKEND:-cu126}"          # set TORCH_BACKEND=cpu for a machine without a GPU
mkdir -p "$PREFIX"
export PATH="$HOME/.local/bin:$PATH" UV_PYTHON_INSTALL_DIR="$PREFIX/python"

for t in tcsh bc curl git; do
    command -v "$t" > /dev/null || { echo "Missing $t: sudo apt install -y tcsh bc curl git libgomp1 dcm2niix"; exit 1; }
done
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | env INSTALLER_NO_MODIFY_PATH=1 sh

echo "== FreeSurfer 7.4.1"
FS="$PREFIX/freesurfer"
if [ ! -x "$FS/bin/mri_vol2surf" ]; then
    if grep -qE 'VERSION_ID="(2[2-9])' /etc/os-release; then BUILD=ubuntu22_amd64; else BUILD=ubuntu20_amd64; fi
    curl -fsSL "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.4.1/freesurfer-linux-$BUILD-7.4.1.tar.gz" \
      | tar -xz -C "$PREFIX" \
          --exclude='freesurfer/trctrain' --exclude='freesurfer/subjects/bert' --exclude='freesurfer/subjects/cvs_avg35*' \
          --exclude='freesurfer/subjects/fsaverage[3456]' --exclude='freesurfer/subjects/V1_average' \
          --exclude='freesurfer/average/mult-comp-cor' --exclude='freesurfer/average/samseg' --exclude='freesurfer/models'
fi
# surfreg in 7.4.1 looks for $FREESURFER_HOME/subjets (sic)
[ -e "$FS/subjets" ] || ln -s subjects "$FS/subjets"

echo "== FastSurfer 2.5.4"
FAST="$PREFIX/FastSurfer"
[ -d "$FAST" ] || git -c advice.detachedHead=false clone -q --depth 1 --branch v2.5.4 \
    https://github.com/Deep-MI/FastSurfer.git "$FAST"
if [ ! -x "$PREFIX/fastsurfer-venv/bin/python" ]; then
    uv venv -q --python 3.12 "$PREFIX/fastsurfer-venv"
    (cd "$FAST" && uv pip install -q --python "$PREFIX/fastsurfer-venv/bin/python" -r requirements.txt --torch-backend "$CUDA")
fi
(cd "$FAST" && PYTHONPATH="$FAST" "$PREFIX/fastsurfer-venv/bin/python" FastSurferCNN/download_checkpoints.py --all > /dev/null)

echo "== FCD Lesion Finder"
[ -x "$PREFIX/venv/bin/python" ] || uv venv -q --python 3.12 "$PREFIX/venv"
uv pip install -q --python "$PREFIX/venv/bin/python" --torch-backend "$CUDA" "torch!=2.9.*" "$REPO"

cat > "$PREFIX/env.sh" <<ENV
export FREESURFER_HOME="$FS"
export FASTSURFER_HOME="$FAST"
export FCDF_FASTSURFER_PYTHON="$PREFIX/fastsurfer-venv/bin/python"
export FS_LICENSE="$PREFIX/license.txt"
export FCDF_MODELS="$PREFIX/models"
export FCDF_JOBS="$PREFIX/jobs"
export PATH="$PREFIX/venv/bin:\$PATH"
ENV

echo
echo "Installed in $PREFIX. Next:"
echo "  1. Put your FreeSurfer licence at $PREFIX/license.txt (free: https://surfer.nmr.mgh.harvard.edu/registration.html)"
echo "  2. source $PREFIX/env.sh"
echo "  3. fcdfinder models download <link from the Releases page>"
echo "  4. fcdfinder check && fcdfinder app"
