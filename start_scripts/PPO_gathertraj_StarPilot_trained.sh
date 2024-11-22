#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="procgen-starpilot"
MAX_CLUSTERS_PER_CLUSTERER=20
WANDB_PROJECT_NAME="e2e_PPO_StarPilot_gen_traj_track_A"
#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=1000 --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000000 --current_depth=0\
 --num_envs=64 --num_steps=256 --learning_rate=0.0005 --n_trajs=100 --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=4 --num_minibatches=4 --track \
 --wandb_project_name="$WANDB_PROJECT_NAME" --ent_coef=0.001 --chain_length=5 --easy=1 --anneal_lr --from_trained
 
 




