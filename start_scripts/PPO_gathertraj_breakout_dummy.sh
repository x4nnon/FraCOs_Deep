#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="atari:BreakoutNoFrameskip-v4"
MAX_CLUSTERS_PER_CLUSTERER=25
WANDB_PROJECT_NAME="e2e_PPO_LL_no_anneal"
#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=100 --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=200000 --total_timesteps=100000 --current_depth=0\
 --num_envs=8 --num_steps=128 --learning_rate=0.00025 --num_repeat_seeds=100 --anneal_ent --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=4 --num_minibatches=4 --track \
 --wandb_project_name="PPO_gentraj_breakout" --anneal_lr --ent_coef=0.01 



