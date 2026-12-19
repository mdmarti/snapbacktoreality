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

# Optionally train DreamerV3, then branch its checkpoints into the comparison
# arms of scripts/ppo_finetune_checkpoints.py: A continue Dreamer, C no updates
# (control), E PPO with the world model frozen and the critic trained. Each arm
# runs from the checkpoint to DREAMER_STEPS, several times (REPLICATES), and all
# are evaluated with the same protocol.
#
#   sbatch scripts/ppo_finetune_checkpoints.sh [dreamer_dir] [outdir]
#
# Runs as a job array, one task per seed (default 5 seeds: 0-4). The array
# index is used as the seed for both stages. Override the seeds at submit time,
# e.g. sbatch --array=0-9 ... or --array=3,7. Each seed gets its own directory
# outdir/seed<N>/.
#
# With dreamer_dir (a trained run's logdir containing ckpt/ and config.yaml, plus
# replay/ for the continue arm), stage 1 is skipped and that run is used.
# Without it, stage 1 trains DreamerV3 into outdir/seed<N>/dreamer first.
# Branch results go to outdir/seed<N>/branch/<checkpoint name>/<arm>/rep<R>/. A
# trained dreamer_dir is shared by all seeds unless it contains "{seed}", which
# is replaced by the seed, e.g. /mount_dir/<user>/runs/seed{seed}/dreamer. Pass
# "" as dreamer_dir to train while still giving an outdir.
#
# Environment variables (all optional; sbatch passes them through):
#   PLATFORM        jax platform: cuda or cpu (default: cuda). With cpu the
#                   container is started without --nv, for jobs submitted with
#                   --gres=gpu:0. Add "--jax.compute_dtype float32" to PPO_FLAGS
#                   (bfloat16 is slow on a CPU).
#   CONFIGS         config blocks for stage 1 (default: crafter)
#   EXTRA_CONFIGS   extra config blocks appended after CONFIGS, e.g. "size12m"
#                   or "debug" for a quick smoke test
#   DREAMER_STEPS   env steps for stage 1 (default: 3.5e5, about what fits in the
#                   24h time limit at ~6 steps/s; 1.1e6 would not finish). Also
#                   the total each PPO fine-tune finishes at: a checkpoint at
#                   step s is fine-tuned for DREAMER_STEPS - s steps. When
#                   reusing a trained dreamer_dir, set it to that run's steps.
#   STAGES          which stages to run: "dreamer" (train DreamerV3 only),
#                   "branch" (only the branches, from dreamer_dir, or from
#                   outdir/seed<N>/dreamer trained by an earlier job), or both
#                   (default: "dreamer branch"). Lets a GPU job train Dreamer
#                   and a CPU-only job run the branches, see scripts/exp*.sh.
#   CKPT_STEPS      save the Dreamer checkpoints at exactly these env steps,
#                   comma separated, e.g. "50000,100000,150000" (instead of
#                   NUM_CKPTS evenly spaced ones); the step-0 checkpoint is
#                   always kept, and so is one at DREAMER_STEPS, so that a
#                   finished run is not trained further when re-submitted. Set
#                   BRANCH_STEPS to the same steps.
#   MAX_STEP_GAP    with CKPT_STEPS: stage 2 exits if a BRANCH_STEPS entry is
#                   farther than this from its checkpoint (default: 1000)
#   PLATEAU         1: the PPO arms train until their evaluation score stops
#                   improving instead of to DREAMER_STEPS; MAX_BRANCH_STEPS is
#                   then required, as the cap (default: 0)
#   PATIENCE, WINDOW, MIN_DELTA   the plateau rule: stop after PATIENCE
#                   evaluations in a row whose moving average (over WINDOW
#                   evaluations) does not beat the best by MIN_DELTA
#                   (defaults: 5, 3, 0)
#   NUM_CKPTS       number of stage 1 checkpoints after step 0 (default: 10),
#                   saved evenly by env step, one every DREAMER_STEPS /
#                   NUM_CKPTS steps. The untrained step-0 checkpoint is kept
#                   too, so PPO also starts from the initial model. Each
#                   checkpoint includes the replay buffer, so they are large.
#                   The last lands at the end of the run, so it has nothing
#                   left for PPO and is skipped in stage 2.
#   ARMS            arms to run (default: "continue control ppo_critic"; also
#                   "ppo" for PPO with the critic frozen)
#   REPLICATES      runs per arm and checkpoint, with different seeds
#                   (default: 1)
#   BRANCH_STEPS    branch only from the checkpoints nearest to these steps,
#                   e.g. "0 100000 200000" (default: every checkpoint). The
#                   continue arm trains Dreamer for DREAMER_STEPS - s steps, so
#                   branching from every checkpoint is expensive.
#   MAX_BRANCH_STEPS  cap on the steps of one branch (default: none; the cap
#                   in PLATEAU mode)
#   EVAL_EVERY      steps between evaluations of every arm and of the stage 1
#                   Dreamer run, all with the same protocol (default: 10000)
#   EVAL_EPISODES   episodes per evaluation (default: 20)
#   EVAL_ENVS       parallel evaluation envs (default: 4)
#   PPO_ENVS        parallel envs of the PPO arms, multiple of the batch size
#                   (unless --ppo.minibatch is set)
#                   (default: 16)
#   PARALLEL        branches run at the same time on the GPU (default: 1).
#                   Most arms are bound by environment stepping, so one
#                   branch leaves the GPU mostly idle; 3-4 raises utilisation.
#                   Each branch needs its own CPU cores (--cpus-per-task).
#   PPO_FLAGS       extra flags for the PPO arms, e.g.
#                   "--agent.opt.lr 1e-4 --agent.opt.warmup 0 --ppo.epochs 8". Add
#                   "--ppo.minibatch 256" for shuffled step minibatches.
#                   Model flags come from the Dreamer run's config.yaml. Note
#                   agent.opt.warmup defaults to 1000 updates, longer than a
#                   short PPO branch makes.
#   DREAMER_FLAGS   extra flags for the continue arm only
#
# Re-submitting with the same outdir resumes stage 2: finished branches are
# skipped. Re-submit with the same dreamer_dir (the trained run) to do that
# when stage 1 is finished. Stage 2 is much heavier than stage 1 (every
# branch runs to DREAMER_STEPS), so split it over several submissions with
# BRANCH_STEPS or ARMS if it does not fit the time limit.
#
# e.g. sbatch scripts/ppo_finetune_checkpoints.sh   # train, then sweep
#      sbatch scripts/ppo_finetune_checkpoints.sh /mount_dir/<user>/run/dreamer

module purge

# --- Cluster settings: edit for your site (SBATCH lines cannot use variables). ---
# Set your Slurm account on the line above (or pass `sbatch --account=...`).
# Environment overrides: MOUNT_DIR (default /scratch/$USER), REPO_DIR (this
# repo's location, default $MOUNT_DIR/snapbacktoreality), OVERLAY (writable
# singularity overlay with the python env at /ext3/env.sh), IMAGE (.sif image).

mount_dir="${MOUNT_DIR:-/scratch/$USER}"
root="${REPO_DIR:-$mount_dir/snapbacktoreality}"
# Defines run_in_container, the overlay and image (edit scripts/cluster_env.sh).
source "$root/scripts/cluster_env.sh"
dreamer="${1:-}"
dreamer="${dreamer//\{seed\}/$seed}"
out="${2:-$mount_dir/ppo_ckpt_sweep}/seed${seed}"
platform="${PLATFORM:-cuda}"
configs="${CONFIGS:-crafter}"
extra="${EXTRA_CONFIGS:-}"
dreamer_steps="${DREAMER_STEPS:-3.5e5}"
num_ckpts="${NUM_CKPTS:-10}"
ckpt_steps="${CKPT_STEPS:-}"
if [[ -z "$ckpt_steps" ]] && ! (( num_ckpts > 0 )); then
	echo "NUM_CKPTS must be a positive integer (got: $num_ckpts)" >&2
	exit 1
fi
stages="${STAGES:-dreamer branch}"
for stage in $stages; do
	if [[ "$stage" != dreamer && "$stage" != branch ]]; then
		echo "STAGES must be \"dreamer\", \"branch\" or both (got: $stages)" >&2
		exit 1
	fi
done
has_stage() { [[ " $stages " == *" $1 "* ]]; }
plateau_flags=()
if [[ "${PLATEAU:-0}" == 1 ]]; then
	if [[ -z "${MAX_BRANCH_STEPS:-}" ]]; then
		echo "PLATEAU=1 needs MAX_BRANCH_STEPS, the cap on the steps of one branch" >&2
		exit 1
	fi
	plateau_flags=(--until_plateau --patience "${PATIENCE:-5}"
		--window "${WINDOW:-3}" --min_delta "${MIN_DELTA:-0}")
fi
arms="${ARMS:-continue control ppo_critic}"
replicates="${REPLICATES:-1}"
branch_steps="${BRANCH_STEPS:-}"
max_branch_steps="${MAX_BRANCH_STEPS:-}"
eval_every="${EVAL_EVERY:-10000}"
eval_episodes="${EVAL_EPISODES:-20}"
eval_envs="${EVAL_ENVS:-4}"
ppo_envs="${PPO_ENVS:-16}"
parallel="${PARALLEL:-1}"
ppo_flags="${PPO_FLAGS:-}"
dreamer_flags="${DREAMER_FLAGS:-}"

[[ "$platform" == cpu ]] && use_gpu=0  # No GPU in the job: no --nv.

mkdir -p "$out"
echo "Seed: $seed"
echo "Output directory: $out"

if [[ -n "$dreamer" ]]; then
	echo "Using trained Dreamer run, skipping stage 1: $dreamer"
else
	dreamer="$out/dreamer"
fi
if [[ -z "${1:-}" ]] && has_stage dreamer; then
	echo "=== Stage 1: DreamerV3 ($configs $extra, $dreamer_steps steps) ==="
	DREAMER_ARGS=(
		--configs $configs $extra
		--jax.platform "$platform"
		--batch_size 16
		--batch_length 64
		--seed "$seed"
		--logdir "$dreamer"
		--run.steps "$dreamer_steps"
		--logger.outputs jsonl
		# The same evaluation protocol as every stage 2 arm, so the Dreamer run
		# is directly comparable with them (written to dreamer/eval.jsonl).
		--run.eval_every "$eval_every"
		--run.eval_episodes "$eval_episodes"
		--run.eval_envs "$eval_envs"
	)
	if [[ -n "$ckpt_steps" ]]; then
		# Exactly these steps, plus the last one: a finished run then resumes
		# at its end (a re-submitted job returns at once) instead of from its
		# last branch point. The step-0 checkpoint is kept too (+1).
		all_steps=$(printf '%s\n' ${ckpt_steps//,/ } "$dreamer_steps" \
			| awk '{ printf "%d\n", $1 }' | sort -n -u | paste -sd,)
		n_ckpts=$(wc -w <<<"${all_steps//,/ }")
		DREAMER_ARGS+=(--run.ckpt_steps "$all_steps"
			--run.keep_ckpts "$((n_ckpts + 1))")
	else
		DREAMER_ARGS+=(--run.num_ckpts "$num_ckpts"
			--run.keep_ckpts "$((num_ckpts + 1))")  # +1: also keep the step-0 checkpoint
	fi
	RUN_STR="$root/dreamerv3/main.py ${DREAMER_ARGS[@]}"
	echo "$RUN_STR"
	run_in_container python $RUN_STR
fi

if ! has_stage branch; then
	echo "STAGES=$stages: done, not running the branches."
	exit 0
fi

echo "=== Stage 2: branch each checkpoint of $dreamer into arms: $arms ==="
SWEEP_ARGS=(
	--dreamer "$dreamer"
	--out "$out/branch"
	--seed "$seed"
	--platform "$platform"
	--total_steps "$dreamer_steps"
	--arms $arms
	--replicates "$replicates"
	${branch_steps:+--branch_steps $branch_steps}
	${max_branch_steps:+--max_branch_steps "$max_branch_steps"}
	${ckpt_steps:+--max_step_gap "${MAX_STEP_GAP:-1000}"}
	"${plateau_flags[@]}"
	--eval_every "$eval_every"
	--eval_episodes "$eval_episodes"
	--eval_envs "$eval_envs"
	${dreamer_flags:+--dreamer_flags "$dreamer_flags"}
	--parallel "$parallel"
	--run.envs "$ppo_envs"
	--run.debug False
	$ppo_flags
)
# printf %q keeps each argument intact (e.g. --dreamer_flags "--a 1 --b 2")
# when the command is passed through the container's bash -c.
RUN_STR=$(printf '%q ' "$root/scripts/ppo_finetune_checkpoints.py" "${SWEEP_ARGS[@]}")
echo "$RUN_STR"
run_in_container python "$RUN_STR"
