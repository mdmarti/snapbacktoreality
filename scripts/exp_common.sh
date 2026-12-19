# Shared by scripts/exp1_ppo_plateau.sh, exp2_ppo_fixed_budget.sh and
# exp3_imag_then_ppo.sh: sourced by them, not run. These launchers run on the
# login node and only submit Slurm jobs (sbatch --parsable), chained so that
# each waits for the one before it:
#
#   DreamerV3 training (GPU array)  --aftercorr-->  branch jobs
#
# Every job is an array with the same indices (default 0-4); the index is the
# seed, and task i of a job starts only once task i of the previous one has
# finished successfully (--dependency=aftercorr), so seed 3 does not wait for
# seed 4. A seed whose Dreamer run fails has its branch task cancelled
# (--kill-on-invalid-dep=yes) instead of pending forever.
#
# Why one task per seed, with every branch point of the seed inside it: the
# container overlay (cluster_env.sh) is read-write and one copy exists per array
# index, and a read-write overlay can be mounted by only one container at a time.
# Tasks with the same index must therefore never run at once, which aftercorr
# guarantees within one experiment. To run several experiments, chain them with
# AFTER=<job id> (printed at the end of each launcher), not simultaneously.
#
# Environment variables shared by the launchers (all optional unless noted):
#   BRANCH_STEPS    REQUIRED. The Dreamer env steps to branch from, five of them
#                   for the experiments as specified, e.g.
#                   "50000 100000 150000 200000 250000" (spaces or commas).
#                   Dreamer saves its checkpoints at exactly these steps.
#   DREAMER_STEPS   env steps of the Dreamer run (default: 3.5e5)
#   DREAMER_DIR     an already trained Dreamer run to branch from, instead of
#                   training one: a logdir with ckpt/, config.yaml and replay/,
#                   containing "{seed}" for the per-seed runs, e.g.
#                   /scratch/$USER/exp1_ppo_plateau/seed{seed}/dreamer. Its
#                   checkpoints must be at BRANCH_STEPS. Sharing one Dreamer run
#                   between the experiments also pairs their branches.
#   ARRAY           the seeds, as an sbatch array spec (default: 0-4)
#   AFTER           a job id: the first job here starts only after all of that
#                   job has ended (to run the experiments one after another)
#   SBATCH_ARGS     extra sbatch options for every job, e.g.
#                   "--account=<account> --partition=<partition>"
#   DRY_RUN         1: print the sbatch commands without submitting
#   EXTRA_CONFIGS   extra Dreamer config blocks, e.g. "size12m" (CONFIGS: the
#                   base, default crafter). Must match for all branch jobs.
#   EVAL_EVERY, EVAL_EPISODES, EVAL_ENVS   the evaluation protocol shared by
#                   the Dreamer run and every branch (10000, 20, 4)
#   DREAMER_TIME, DREAMER_CPUS, DREAMER_MEM   resources of the Dreamer job
#                   (24:00:00, 12, 64GB). 350k steps take about 17 h at 6
#                   steps/s: raise the time if your partition allows it. A
#                   killed Dreamer job resumes from its last checkpoint when its
#                   launcher is run again.
#   PPO_ENVS        parallel envs of the real-world PPO (default: 32). Without
#                   --ppo.minibatch in PPO_FLAGS it must be a multiple of the
#                   Dreamer batch size, 16. Each env wants about one CPU core.
#   PPO_FLAGS       extra flags for the real-world PPO. Default (and what you
#                   should include when replacing it): "--agent.opt.warmup 0
#                   --jax.compute_dtype float32 --batch_length 20 --ppo.epochs
#                   3 --ppo.minibatch 160 --ppo.normadv False", i.e. rollouts
#                   of 32 envs x 20 steps = 640 steps, 3 epochs of 4 shuffled
#                   minibatches of 160 steps (a multiple of 16; 640 / 160 is
#                   exact), and raw advantages, as Dreamer's own actor uses
#                   (PPO itself normalises them unless told not to). The PPO
#                   branches run on CPUs (they wait for environment steps, leaving a GPU
#                   idle, and the cluster cancels jobs using under 50% of a
#                   GPU), where float32 is faster than bfloat16. PPO_ENVS and
#                   PPO_FLAGS reach only the real-world PPO stage, never the
#                   imagination stage of experiment 3: that continues Dreamer's
#                   own actor-critic training with the Dreamer run's settings
#                   (batch 16 x 64, its learning rate and warmup), changed only
#                   by IMAG_FLAGS.
#   PPO_TIME, PPO_CPUS, PPO_MEM   resources of the CPU-only branch jobs
#                   (24:00:00, PPO_ENVS, 96GB). One CPU per PPO env, for one
#                   branch at a time; with PARALLEL > 1 set PPO_CPUS to
#                   PPO_ENVS x PARALLEL.
#   CPU_GRES        the --gres of the CPU-only jobs (default: gpu:0; "none" on
#                   sites that reject a zero count)
#   REPLICATES      runs per branch point, with different seeds (default: 1)
#   PARALLEL        real-world PPO runs at once within one seed's CPU job
#                   (default: 1, so a seed's branches run one after another;
#                   with more, each needs its own CPU cores, PPO_ENVS or so, and
#                   the time limit of the job shrinks per branch). Experiment
#                   3's imagination job has its own, IMAG_PARALLEL (default 4).
# Cluster settings (MOUNT_DIR, REPO_DIR, OVERLAY_OFFSET, IMAGE): cluster_env.sh.

set -euo pipefail

exp_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sweep_worker="$exp_dir/ppo_finetune_checkpoints.sh"
imag_worker="$exp_dir/imag_then_ppo.sh"

die() { echo "ERROR: $*" >&2; exit 1; }
note() { echo "$*" >&2; }

# exp_init NAME [outdir]: checks the settings, exports what the workers read.
exp_init() {
	NAME="$1"
	mount_dir="${MOUNT_DIR:-/scratch/$USER}"
	OUT="${2:-$mount_dir/$NAME}"
	ARRAY="${ARRAY:-0-4}"
	DREAMER_STEPS="${DREAMER_STEPS:-3.5e5}"
	REPLICATES="${REPLICATES:-1}"
	LOGS="$OUT/slurm_logs"
	DRY_RUN="${DRY_RUN:-0}"
	export DREAMER_STEPS REPLICATES

	[[ -n "${BRANCH_STEPS:-}" ]] || die "BRANCH_STEPS is required: the Dreamer steps to branch from, e.g. BRANCH_STEPS=\"50000 100000 150000 200000 250000\""
	local steps=() s n
	for s in ${BRANCH_STEPS//,/ }; do
		n=$(awk -v x="$s" 'BEGIN { if (x !~ /^[0-9]+([.][0-9]*)?([eE][+]?[0-9]+)?$/) exit 1; printf "%d", x }') \
			|| die "BRANCH_STEPS entry \"$s\" is not a number"
		steps+=("$n")
	done
	mapfile -t steps < <(printf '%s\n' "${steps[@]}" | sort -n -u)
	N_BRANCH=${#steps[@]}
	BRANCH_STEPS="${steps[*]}"
	CKPT_STEPS=$(IFS=,; echo "${steps[*]}")
	(( N_BRANCH == 5 )) || note "WARNING: $N_BRANCH distinct branch points (the experiments are specified with 5)."
	local last=${steps[$((N_BRANCH - 1))]}
	awk -v a="$last" -v b="$DREAMER_STEPS" 'BEGIN { exit !(a > b) }' \
		&& die "the last branch step $last is beyond DREAMER_STEPS=$DREAMER_STEPS"
	export BRANCH_STEPS CKPT_STEPS
	PARALLEL="${PARALLEL:-1}"
	export PARALLEL

	# The workers run from this checkout under the cluster's scratch space.
	local root="${REPO_DIR:-$mount_dir/snapbacktoreality}"
	if [[ "$DRY_RUN" != 1 ]]; then
		[[ -f "$root/scripts/cluster_env.sh" ]] \
			|| die "$root is not a checkout of this repo (no scripts/cluster_env.sh); set REPO_DIR"
		grep -q ckpt_steps "$root/embodied/run/train.py" \
			|| die "$root is out of date (run.ckpt_steps is missing): update it before submitting"
		mkdir -p "$LOGS"
	fi

	# "{seed}" is replaced by the worker with the array index. (It is kept out of
	# the ${...:-...} word, where its closing brace would end the expansion.)
	local seed_tag='{seed}'
	DREAMER_ARG="${DREAMER_DIR:-$OUT/seed$seed_tag/dreamer}"
	note "$NAME: seeds $ARRAY, branch steps: $BRANCH_STEPS (Dreamer: $DREAMER_STEPS steps)"
	note "Output: $OUT (slurm logs in $LOGS)"
}

# submit JOBNAME WORKER [sbatch options...] -- [worker arguments...]
# Prints the job id (or a placeholder with DRY_RUN=1) to stdout.
submit() {
	local name="$1" worker="$2"
	shift 2
	local opts=()
	while (( $# )) && [[ "$1" != -- ]]; do opts+=("$1"); shift; done
	shift || true
	local cmd=(sbatch --parsable --job-name="$name" --array="$ARRAY"
		--output="$LOGS/%x_%A_%a.out" --error="$LOGS/%x_%A_%a.err"
		${SBATCH_ARGS:-} ${opts[@]+"${opts[@]}"} "$worker" "$@")
	if [[ "$DRY_RUN" == 1 ]]; then
		note "+ $(printf '%q ' "${cmd[@]}")"
		echo "<$name>"
		return
	fi
	local id
	id=$("${cmd[@]}") || die "sbatch failed for $name"
	id="${id%%;*}"  # --parsable may append ;cluster
	note "submitted $name: job $id"
	echo "$id"
}

# submit_dreamer: trains the Dreamer runs on a GPU (one per seed) with the
# checkpoints at BRANCH_STEPS. Prints the job id, or nothing with DREAMER_DIR.
submit_dreamer() {
	if [[ -n "${DREAMER_DIR:-}" ]]; then
		note "Using the trained Dreamer run $DREAMER_DIR (no Dreamer job)"
		return
	fi
	local after=()
	[[ -n "${AFTER:-}" ]] && after=(--dependency="afterany:$AFTER")
	(
		export STAGES=dreamer PLATFORM=cuda
		submit "${NAME}_dreamer" "$sweep_worker" \
			--gres=gpu:1 --cpus-per-task="${DREAMER_CPUS:-12}" \
			--mem="${DREAMER_MEM:-64GB}" --time="${DREAMER_TIME:-24:00:00}" \
			${after[@]+"${after[@]}"} -- "" "$OUT"
	)
}

# dependency_opts JOBID: the sbatch options making a job follow JOBID, which
# is empty when there is no earlier job (then AFTER, if any, applies).
dependency_opts() {
	if [[ -n "$1" ]]; then
		echo "--dependency=aftercorr:$1 --kill-on-invalid-dep=yes"
	elif [[ -n "${AFTER:-}" ]]; then
		echo "--dependency=afterany:$AFTER"
	fi
}

# cpu_resources: sbatch options of a CPU-only job.
cpu_resources() {
	echo "--gres=${CPU_GRES:-gpu:0} --cpus-per-task=${PPO_CPUS:-$PPO_ENVS} --mem=${PPO_MEM:-96GB} --time=${PPO_TIME:-24:00:00}"
}

: "${PPO_ENVS:=32}"
: "${PPO_FLAGS=--agent.opt.warmup 0 --jax.compute_dtype float32 --batch_length 20 --ppo.epochs 3 --ppo.minibatch 160 --ppo.normadv False}"
export PPO_ENVS PPO_FLAGS
