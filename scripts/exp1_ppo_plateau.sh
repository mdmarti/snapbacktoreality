#!/bin/bash
# Experiment 1: DreamerV3 for 350k steps, then PPO actor and critic from five
# points along that run, each branch trained until it plateaus.
#
#   BRANCH_STEPS="50000 100000 150000 200000 250000" scripts/exp1_ppo_plateau.sh [outdir]
#
# Run it on the login node (it only submits jobs). Per seed (the array index,
# default 0-4) it submits, chained with --dependency=aftercorr:
#
#   1. <name>_dreamer  GPU. DreamerV3 on Crafter for DREAMER_STEPS (350k), with
#                      checkpoints at exactly BRANCH_STEPS, evaluated every
#                      EVAL_EVERY steps (dreamer/eval.jsonl).
#   2. <name>_ppo      CPUs only. From each checkpoint, PPO on real rewards with
#                      the world model frozen, training the policy and the
#                      critic (arm ppo_critic), until the evaluation score
#                      plateaus; all branch points of the seed run at once.
#
# Plateau rule (embodied.run.Plateau): stop after PATIENCE (5) evaluations in a
# row whose moving average over WINDOW (3) evaluations does not beat the best
# so far by MIN_DELTA (0). Evaluations are every EVAL_EVERY (10000) env steps,
# 20 episodes each, with the protocol of the Dreamer run, so the curves are
# comparable. MAX_BRANCH_STEPS (default 1e6) caps the PPO steps of a branch, so
# a branch that never plateaus still ends.
#
# Results: <outdir>/seed<N>/dreamer/ (the Dreamer run) and
# <outdir>/seed<N>/branch/<checkpoint>/ppo_critic/rep<R>/ with eval.jsonl,
# metrics.jsonl, run.log and branch.json, whose "stopped" entry says at which
# env step and why the branch stopped. Default outdir: /scratch/$USER/exp1_ppo_plateau.
# Re-running resumes: the Dreamer run continues from its last checkpoint and
# finished branches are skipped.
#
# Settings (BRANCH_STEPS, DREAMER_DIR, ARRAY, resources, PPO_FLAGS, ...): see
# scripts/exp_common.sh. Also: PATIENCE, WINDOW, MIN_DELTA, MAX_BRANCH_STEPS.
source "$(dirname "${BASH_SOURCE[0]}")/exp_common.sh"

exp_init exp1_ppo_plateau "${1:-}"
max_branch_steps="${MAX_BRANCH_STEPS:-1e6}"

dreamer_job=$(submit_dreamer)
ppo_job=$(
	export STAGES=branch PLATFORM=cpu ARMS="${ARMS:-ppo_critic}" PLATEAU=1 \
		MAX_BRANCH_STEPS="$max_branch_steps"
	submit "${NAME}_ppo" "$sweep_worker" $(cpu_resources) \
		$(dependency_opts "$dreamer_job") -- "$DREAMER_ARG" "$OUT"
)
note "Done submitting. Follow with: squeue -u \$USER. To run another experiment after this one: AFTER=$ppo_job"
