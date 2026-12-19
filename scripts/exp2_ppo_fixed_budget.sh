#!/bin/bash
# Experiment 2: DreamerV3 for 350k steps, then PPO actor and critic from five
# points along that run, each branch trained so that its total experience, the
# Dreamer steps up to its branch point plus its own PPO steps, is 350k.
#
#   BRANCH_STEPS="50000 100000 150000 200000 250000" scripts/exp2_ppo_fixed_budget.sh [outdir]
#
# Run it on the login node (it only submits jobs). Per seed (the array index,
# default 0-4) it submits, chained with --dependency=aftercorr:
#
#   1. <name>_dreamer  GPU. DreamerV3 on Crafter for DREAMER_STEPS (350k), with
#                      checkpoints at exactly BRANCH_STEPS, evaluated every
#                      EVAL_EVERY steps (dreamer/eval.jsonl).
#   2. <name>_ppo      CPUs only. From the checkpoint at step s, PPO on real
#                      rewards with the world model frozen, training the policy
#                      and the critic (arm ppo_critic), for DREAMER_STEPS - s
#                      env steps (rounded to whole iterations of PPO_ENVS x
#                      batch_length steps); all branch points of the seed run
#                      at once. A branch point at DREAMER_STEPS itself has
#                      nothing left to train and is skipped.
#
# Every branch is evaluated every EVAL_EVERY (10000) env steps, 20 episodes
# each, with the protocol of the Dreamer run, so the curves are comparable at
# equal total experience. For the same steps without a fixed budget, until the
# score plateaus, see exp1_ppo_plateau.sh.
#
# Results: <outdir>/seed<N>/dreamer/ and
# <outdir>/seed<N>/branch/<checkpoint>/ppo_critic/rep<R>/ (eval.jsonl,
# metrics.jsonl, run.log, branch.json). Default outdir: /scratch/$USER/exp2_ppo_fixed.
# Re-running resumes. To branch from the Dreamer runs of experiment 1 rather than
# train new ones: DREAMER_DIR=/scratch/$USER/exp1_ppo_plateau/seed{seed}/dreamer
#
# Settings (BRANCH_STEPS, DREAMER_DIR, ARRAY, resources, PPO_FLAGS, ...): see
# scripts/exp_common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/exp_common.sh"

exp_init exp2_ppo_fixed "${1:-}"
awk -v a="${BRANCH_STEPS##* }" -v b="$DREAMER_STEPS" 'BEGIN { exit !(a >= b) }' \
	&& note "NOTE: the branch at step ${BRANCH_STEPS##* } is the end of the Dreamer run: nothing is left to train, it is skipped."

dreamer_job=$(submit_dreamer)
ppo_job=$(
	export STAGES=branch PLATFORM=cpu ARMS="${ARMS:-ppo_critic}" PLATEAU=0
	unset MAX_BRANCH_STEPS  # The budget is DREAMER_STEPS - the checkpoint step.
	submit "${NAME}_ppo" "$sweep_worker" $(cpu_resources) \
		$(dependency_opts "$dreamer_job") -- "$DREAMER_ARG" "$OUT"
)
note "Done submitting. Follow with: squeue -u \$USER. To run another experiment after this one: AFTER=$ppo_job"
