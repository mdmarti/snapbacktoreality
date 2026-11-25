#!/bin/bash
#SBATCH --job-name=ppo_ckpt_sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=24:00:00
##SBATCH --account=<your-account>
##SBATCH --mail-user=<your-email>
#SBATCH --mail-type=NONE
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#SBATCH --output=ppo_ckpt_sweep_%A_%a.out
#SBATCH --error=ppo_ckpt_sweep_%A_%a.err

# Optionally train DreamerV3, then PPO fine-tune every checkpoint of it, each
# for about one checkpoint interval (scripts/ppo_finetune_checkpoints.py).
#
#   sbatch scripts/ppo_finetune_checkpoints.sh [dreamer_dir] [outdir]
#
# Runs as a job array, one task per seed (default 5 seeds: 0-4). The array
# index is used as the seed for both stages. Override the seeds at submit time,
# e.g. sbatch --array=0-9 ... or --array=3,7. Each seed gets its own directory
# outdir/seed<N>/.
#
# With dreamer_dir (a trained run's logdir containing ckpt/ and config.yaml, or
# its ckpt/ directory), stage 1 is skipped and that run is used. Without it,
# stage 1 trains DreamerV3 into outdir/seed<N>/dreamer first. PPO results go
# to outdir/seed<N>/ppo/<checkpoint name>/. A trained dreamer_dir is shared by
# all seeds (only PPO varies) unless it contains "{seed}", which is replaced by
# the seed, e.g. /mount_dir/<user>/runs/seed{seed}/dreamer. Pass "" as dreamer_dir to train while still
# giving an outdir.
#
# Environment variables (all optional; sbatch passes them through):
#   PLATFORM        jax platform: cuda or cpu (default: cuda)
#   CONFIGS         config blocks for stage 1 (default: crafter)
#   EXTRA_CONFIGS   extra config blocks appended after CONFIGS, e.g. "size12m"
#                   or "debug" for a quick smoke test
#   DREAMER_STEPS   env steps for stage 1 (default: 3.5e5, about what fits in the
#                   24h time limit at ~6 steps/s; 1.1e6 would not finish). Also
#                   the total each PPO fine-tune finishes at: a checkpoint at
#                   step s is fine-tuned for DREAMER_STEPS - s steps. When
#                   reusing a trained dreamer_dir, set it to that run's steps.
#   NUM_CKPTS       number of stage 1 checkpoints after step 0 (default: 10),
#                   saved evenly by env step, one every DREAMER_STEPS /
#                   NUM_CKPTS steps. The untrained step-0 checkpoint is kept
#                   too, so PPO also starts from the initial model. Each
#                   checkpoint includes the replay buffer, so they are large.
#                   The last lands at the end of the run, so it has nothing
#                   left for PPO and is skipped in stage 2.
#   PPO_ENVS        parallel envs, multiple of the batch size (default: 16)
#   PPO_FLAGS       extra flags for stage 2, e.g.
#                   "--agent.opt.lr 1e-5 --ppo.clip 0.1". Model flags come
#                   from the Dreamer run's config.yaml.
#
# Re-submitting with the same outdir resumes stage 2: finished checkpoints are
# skipped. Re-submit with the same dreamer_dir (the trained run) to do that
# when stage 1 is finished.
#
# e.g. sbatch scripts/ppo_finetune_checkpoints.sh   # train, then sweep
#      sbatch scripts/ppo_finetune_checkpoints.sh /mount_dir/<user>/run/dreamer

module purge

# --- Cluster settings: edit for your site (SBATCH lines cannot use variables). ---
# Set your Slurm account on the line above (or pass `sbatch --account=...`).
# Environment overrides: MOUNT_DIR (default /mount_dir/$USER), REPO_DIR (this
# repo's location, default $MOUNT_DIR/snapbacktoreality), OVERLAY (writable
# singularity overlay with the python env at /ext3/env.sh), IMAGE (.sif image).

mount_dir="${MOUNT_DIR:-/scratch/$USER}"
root="${REPO_DIR:-$mount_dir/snapbacktoreality}"
dreamer="${1:-}"
echo $dreamer
seed="${SLURM_ARRAY_TASK_ID:-0}"
dreamer="${dreamer//$seed}"
echo $dreamer
out="${2:-$mount_dir/ppo_ckpt_sweep}/seed${seed}"
platform="${PLATFORM:-cuda}"
configs="${CONFIGS:-crafter}"
extra="${EXTRA_CONFIGS:-}"
dreamer_steps="${DREAMER_STEPS:-3.5e5}"
num_ckpts="${NUM_CKPTS:-10}"
if ! (( num_ckpts > 0 )); then
	echo "NUM_CKPTS must be a positive integer (got: $num_ckpts)" >&2
	exit 1
fi
ppo_envs="${PPO_ENVS:-16}"
ppo_flags="${PPO_FLAGS:-}"

OVERLAY="${OVERLAY:-$mount_dir/overlay_copies_dreamer/scene-torch-overlay-gpu-dreamer-${SLURM_ARRAY_TASK_ID}.ext3}"
IMAGE="${IMAGE:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}"

# Run a command inside the container with the project's python environment.
# this line in particular is for the nyu cluster, where all code need s to be run in specific containers
run_in_container() {
	singularity exec --nv --containall --fakeroot --cleanenv --bind="$mount_dir/trash":/tmp \
		--overlay "$OVERLAY":rw \
		"$IMAGE" \
		/bin/bash -c "source /ext3/env.sh; export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}; $*"
}

mkdir -p "$out"
echo "Seed: $seed"
echo "Output directory: $out"

if [[ -n "$dreamer" ]]; then
	echo "Using trained Dreamer run, skipping stage 1: $dreamer"
else
	dreamer="$out/dreamer"
	echo "=== Stage 1: DreamerV3 ($configs $extra, $dreamer_steps steps) ==="
	DREAMER_ARGS=(
		--configs $configs $extra
		--jax.platform "$platform"
		--batch_size 16
		--batch_length 64
		--seed "$seed"
		--logdir "$dreamer"
		--run.steps "$dreamer_steps"
		--run.num_ckpts "$num_ckpts"
		--run.keep_ckpts "$((num_ckpts + 1))"  # +1: also keep the step-0 checkpoint
		--logger.outputs jsonl
	)
	RUN_STR="$root/dreamerv3/main.py ${DREAMER_ARGS[@]}"
	echo "$RUN_STR"
	run_in_container python $RUN_STR
fi

echo "=== Stage 2: PPO fine-tune each checkpoint of $dreamer ==="
SWEEP_ARGS=(
	--dreamer "$dreamer"
	--out "$out/ppo"
	--seed "$seed"
	--jax.platform "$platform"
	--run.envs "$ppo_envs"
	--run.debug False
	--total_steps "$dreamer_steps"
	--logger.outputs jsonl
	$ppo_flags
)
RUN_STR="$root/scripts/ppo_finetune_checkpoints.py ${SWEEP_ARGS[@]}"
echo "$RUN_STR"
run_in_container python $RUN_STR
