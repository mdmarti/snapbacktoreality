# Cluster settings shared by the Slurm worker scripts (ppo_finetune_checkpoints.sh,
# imag_then_ppo.sh). Sourced, not run. Edit this file for your site.
#
# Environment overrides:
#   MOUNT_DIR       scratch space (default /scratch/$USER)
#   REPO_DIR        this repo's location on the cluster (default
#                   $MOUNT_DIR/snapbacktoreality)
#   OVERLAY         writable singularity overlay holding the python env at
#                   /ext3/env.sh (default: one copy per array task, see below)
#   OVERLAY_OFFSET  added to the array task id to pick the overlay copy. A
#                   read-write overlay can only be mounted by one container at
#                   a time, so two jobs that run at the same time must not use
#                   the same copy: give a second experiment another offset (and
#                   make sure those copies exist), or set OVERLAY_MODE=ro.
#   OVERLAY_MODE    rw (default) or ro. Read-only overlays can be shared by
#                   concurrent jobs (untested here: nothing may write to /ext3).
#   IMAGE           the .sif image
#
# Sets: mount_dir, root, seed (the array task id), OVERLAY, IMAGE and the
# function run_in_container. Set use_gpu=0 before calling it for a CPU-only job.

mount_dir="${mount_dir:-${MOUNT_DIR:-/scratch/$USER}}"
root="${root:-${REPO_DIR:-$mount_dir/snapbacktoreality}}"
seed="${SLURM_ARRAY_TASK_ID:-0}"

OVERLAY_INDEX="$((seed + ${OVERLAY_OFFSET:-0}))"
OVERLAY="${OVERLAY:-$mount_dir/overlay_copies_dreamer/scene-torch-overlay-gpu-dreamer-${OVERLAY_INDEX}.ext3}"
OVERLAY_MODE="${OVERLAY_MODE:-rw}"
IMAGE="${IMAGE:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}"
use_gpu=1

# Run a command inside the container with the project's python environment.
# This is for the nyu cluster, where all code needs to be run in specific containers.
run_in_container() {
	local nv=()
	[[ "$use_gpu" == 1 ]] && nv=(--nv)
	mkdir -p "$mount_dir/trash"
	singularity exec "${nv[@]}" --containall --fakeroot --cleanenv --bind="$mount_dir/trash":/tmp \
		--overlay "$OVERLAY":"$OVERLAY_MODE" \
		"$IMAGE" \
		/bin/bash -c "source /ext3/env.sh; export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}; $*"
}
