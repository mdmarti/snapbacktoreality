#!/bin/bash
# Experiment 3: DreamerV3 for 350k steps, then from five points along that run
# two-stage refinement of the actor and critic: first in imagination, then on
# real experience, each stage of each branch trained until it plateaus.
#
#   BRANCH_STEPS="50000 100000 150000 200000 250000" scripts/exp3_imag_then_ppo.sh [outdir]
#
# Run it on the login node (it only submits jobs). Per seed (the array index,
# default 0-4) it submits, chained with --dependency=aftercorr:
#
#   1. <name>_dreamer  GPU. DreamerV3 on Crafter for DREAMER_STEPS (350k), with
#                      checkpoints at exactly BRANCH_STEPS, evaluated every
#                      EVAL_EVERY steps (dreamer/eval.jsonl).
#   2. <name>_imag     GPU. Stage 1 of every branch point of the seed at once:
#                      continue training the policy and value head in
#                      imagination, as Dreamer does, with the world model
#                      frozen and on the replay of the checkpoint, until the
#                      real-environment evaluation score plateaus. This uses no
#                      new environment steps beyond the evaluations.
#   3. <name>_ppo      CPUs only (PPO_ENVS of them). Stage 2: from the end of
#                      stage 1, PPO on real rewards (policy and critic, world
#                      model frozen) until the evaluation score plateaus, at
#                      most PPO_MAX_STEPS (1e6). PPO_ENVS and PPO_FLAGS apply
#                      to this stage only; stage 1 uses the Dreamer run's own
#                      settings (IMAG_FLAGS to change them).
#
# Both stages stop with the plateau rule of embodied.run.Plateau: PATIENCE
# evaluations in a row (IMAG_PATIENCE: 5 for stage 1, PPO_PATIENCE: 5 for stage
# 2) whose moving average over WINDOW (3) evaluations does not beat the best by
# MIN_DELTA (0). Stage 1 evaluates every IMAG_EVAL_EVERY (2000) updates, stage 2
# every EVAL_EVERY (10000) env steps; IMAG_MAX_UPDATES (200000) caps stage 1.
# To also run PPO straight from the checkpoints as a baseline: ARMS="imag_ppo
# ppo_only" (exp1_ppo_plateau.sh does that with the same settings and caps).
#
# Results: <outdir>/seed<N>/dreamer/ and
# <outdir>/seed<N>/branch/<checkpoint>/imag_ppo/rep<R>/{imag,ppo}/ with
# eval.jsonl and stage.json (why and at which update or env step it stopped) per
# stage, and branch.json. Default outdir: /scratch/$USER/exp3_imag_then_ppo.
# Re-running resumes: finished stages are skipped, the Dreamer run continues.
# To branch from the Dreamer runs of experiment 1 rather than train new ones:
# DREAMER_DIR=/scratch/$USER/exp1_ppo_plateau/seed{seed}/dreamer
#
# Settings (BRANCH_STEPS, DREAMER_DIR, ARRAY, resources, PPO_FLAGS, ...): see
# scripts/exp_common.sh. Also: IMAG_TIME, IMAG_CPUS, IMAG_MEM (resources of the
# imagination job: 24:00:00, 16, 64GB), IMAG_PARALLEL (imagination stages run at
# once on the GPU: 4; the PPO job uses PARALLEL: 1), IMAG_FLAGS, IMAG_EVAL_EVERY,
# IMAG_MAX_UPDATES, IMAG_PATIENCE, PPO_PATIENCE, PPO_MAX_STEPS, WINDOW, MIN_DELTA.
source "$(dirname "${BASH_SOURCE[0]}")/exp_common.sh"

exp_init exp3_imag_then_ppo "${1:-}"
[[ "${BRANCH_STEPS%% *}" == 0 ]] && note "WARNING: a branch at step 0 has no experience to imagine from: its imagination stage fails (the other branches are not affected)."

dreamer_job=$(submit_dreamer)
imag_job=$(
	# Imagination is GPU-bound, so several branches share the GPU; the PPO job
	# keeps PARALLEL.
	export STAGES=imag PLATFORM=cuda PPO_PLATFORM=cuda PARALLEL="${IMAG_PARALLEL:-4}"
	submit "${NAME}_imag" "$imag_worker" \
		--gres=gpu:1 --cpus-per-task="${IMAG_CPUS:-16}" \
		--mem="${IMAG_MEM:-64GB}" --time="${IMAG_TIME:-24:00:00}" \
		$(dependency_opts "$dreamer_job") -- "$DREAMER_ARG" "$OUT"
)
ppo_job=$(
	export STAGES=ppo PLATFORM=cpu PPO_PLATFORM=cpu
	submit "${NAME}_ppo" "$imag_worker" $(cpu_resources) \
		$(dependency_opts "$imag_job") -- "$DREAMER_ARG" "$OUT"
)
note "Done submitting. Follow with: squeue -u \$USER. To run another experiment after this one: AFTER=$ppo_job"
