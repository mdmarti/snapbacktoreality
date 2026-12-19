#!/bin/bash
#SBATCH --job-name=imag_then_ppo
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
#SBATCH --output=imag_then_ppo_%A_%a.out
#SBATCH --error=imag_then_ppo_%A_%a.err

# From several checkpoints of a trained DreamerV3 run, train the policy and
# value head first in imagination (stage 1), then with PPO on real rewards
# (stage 2), each stage until the evaluation score plateaus. See
# scripts/imag_then_ppo.py, which does the work; scripts/exp3_imag_then_ppo.sh
# chains the jobs for the whole experiment.
#
#   BRANCH_STEPS="50000 100000 150000 200000 250000" \
#     sbatch scripts/imag_then_ppo.sh [dreamer_dir] [outdir]
#
# A job array, one task per seed (default 0-4; the array index is the seed).
# dreamer_dir is a trained run's logdir (ckpt/, config.yaml and replay/), and
# may contain "{seed}", replaced by the seed. Without it the run in
# outdir/seed<N>/dreamer is used (e.g. trained by ppo_finetune_checkpoints.sh
# with STAGES=dreamer). Results: outdir/seed<N>/branch/<checkpoint>/imag_ppo/
# rep<R>/{imag,ppo}/, each with a stage.json saying why it stopped.
#
# The two stages need different resources, so run them as two jobs (STAGES), the
# first on a GPU and the second on CPUs only (--gres=gpu:0 and PPO_PLATFORM=cpu):
#
#   STAGES=imag sbatch scripts/imag_then_ppo.sh ...
#   STAGES=ppo PPO_PLATFORM=cpu PLATFORM=cpu sbatch --gres=gpu:0 \
#     --cpus-per-task=32 --dependency=aftercorr:<job id of the first> ...
#
# A finished stage is skipped, so re-submitting resumes.
#
# Environment variables (all optional except BRANCH_STEPS):
#   BRANCH_STEPS    checkpoint steps to branch from, e.g. "50000 100000"
#                   (required; the nearest checkpoint to each is used)
#   MAX_STEP_GAP    exit if a BRANCH_STEPS entry is farther than this from its
#                   checkpoint (default: 1000)
#   REPLICATES      runs per checkpoint, with different seeds (default: 1)
#   PARALLEL        pipelines run at the same time (default: the number of
#                   BRANCH_STEPS entries); each needs its own CPU cores
#   ARMS            "imag_ppo" (default) and/or "ppo_only" (PPO from the
#                   Dreamer checkpoint itself, as a baseline)
#   STAGES          "imag", "ppo" or both (default: "imag ppo")
#   PLATFORM        jax platform of the imagination stage (default: cuda)
#   PPO_PLATFORM    jax platform of the PPO stages (default: PLATFORM). When
#                   no stage needs a GPU the container starts without --nv.
#   EVAL_EVERY      env steps between evaluations in the PPO stages
#                   (default: 10000)
#   EVAL_EPISODES, EVAL_ENVS   evaluation episodes and parallel envs (20, 4)
#   IMAG_EVAL_EVERY   updates between evaluations in stage 1 (default: 2000)
#   IMAG_MAX_UPDATES  cap of stage 1 in updates (default: 200000)
#   IMAG_PATIENCE, PPO_PATIENCE   evaluations without improvement before a
#                   stage stops (default: 5 each)
#   WINDOW, MIN_DELTA   the plateau rule of both stages: evaluations averaged
#                   (default: 3), and the improvement that counts (default: 0)
#   PPO_MAX_STEPS   cap of the PPO stages in env steps (default: 1e6)
#   PPO_ENVS        parallel envs of the PPO stages (default: 16); stage 1 is
#                   unaffected and uses the Dreamer run's settings
#   IMAG_FLAGS      extra flags for stage 1, e.g. "--agent.opt.lr 4e-5"
#   PPO_FLAGS       extra flags for the PPO stages (default:
#                   "--agent.opt.warmup 0"; replacing it replaces that too).
#                   Add "--jax.compute_dtype float32" on a CPU.

module purge

mount_dir="${MOUNT_DIR:-/scratch/$USER}"
root="${REPO_DIR:-$mount_dir/snapbacktoreality}"
# Defines run_in_container, the overlay and image (edit scripts/cluster_env.sh).
source "$root/scripts/cluster_env.sh"

dreamer="${1:-}"
dreamer="${dreamer//\{seed\}/$seed}"
out="${2:-$mount_dir/imag_then_ppo}/seed${seed}"
[[ -n "$dreamer" ]] || dreamer="$out/dreamer"

branch_steps="${BRANCH_STEPS:-}"
if [[ -z "$branch_steps" ]]; then
	echo "BRANCH_STEPS is required, e.g. BRANCH_STEPS=\"50000 100000\"" >&2
	exit 1
fi
n_branches=$(wc -w <<<"$branch_steps")
stages="${STAGES:-imag ppo}"
platform="${PLATFORM:-cuda}"
ppo_platform="${PPO_PLATFORM:-$platform}"
# Only stages that run decide whether a GPU is needed.
needs_gpu=0
for stage in $stages; do
	case "$stage" in
		imag) [[ "$platform" != cpu ]] && needs_gpu=1 ;;
		ppo) [[ "$ppo_platform" != cpu ]] && needs_gpu=1 ;;
		*) echo "STAGES must be \"imag\", \"ppo\" or both (got: $stages)" >&2; exit 1 ;;
	esac
done
(( needs_gpu )) || use_gpu=0

# PPO_FLAGS replaces the default (set but empty means no extra flags).
default_ppo_flags="--agent.opt.warmup 0"
ppo_flags="--run.envs ${PPO_ENVS:-16} --run.debug False ${PPO_FLAGS-$default_ppo_flags}"

mkdir -p "$out"
echo "Seed: $seed"
echo "Dreamer run: $dreamer"
echo "Output directory: $out/branch"
echo "Stages: $stages (imag: $platform, ppo: $ppo_platform), branch steps: $branch_steps"

ARGS=(
	--dreamer "$dreamer"
	--out "$out/branch"
	--seed "$seed"
	--branch_steps $branch_steps
	--max_step_gap "${MAX_STEP_GAP:-1000}"
	--replicates "${REPLICATES:-1}"
	--parallel "${PARALLEL:-$n_branches}"
	--arms ${ARMS:-imag_ppo}
	--stages $stages
	# The imagination job is followed by a PPO job: one failed branch must not
	# cancel the others' PPO (that job reports the failed one again).
	$([[ " $stages " != *" ppo "* ]] && echo --keep_going)
	--platform "$platform"
	--ppo_platform "$ppo_platform"
	--eval_every "${EVAL_EVERY:-10000}"
	--eval_episodes "${EVAL_EPISODES:-20}"
	--eval_envs "${EVAL_ENVS:-4}"
	--imag_eval_every "${IMAG_EVAL_EVERY:-2000}"
	--imag_max_updates "${IMAG_MAX_UPDATES:-200000}"
	--imag_patience "${IMAG_PATIENCE:-5}"
	--ppo_patience "${PPO_PATIENCE:-5}"
	--ppo_max_steps "${PPO_MAX_STEPS:-1e6}"
	--window "${WINDOW:-3}"
	--min_delta "${MIN_DELTA:-0}"
	${IMAG_FLAGS:+--imag_flags "$IMAG_FLAGS"}
	--ppo_flags "$ppo_flags"
)
# printf %q keeps each argument intact (the *_flags strings) when the command
# is passed through the container's bash -c.
RUN_STR=$(printf '%q ' "$root/scripts/imag_then_ppo.py" "${ARGS[@]}")
echo "$RUN_STR"
run_in_container python "$RUN_STR"
