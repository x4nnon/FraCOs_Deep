#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="procgen-caveflyer"
MAX_CLUSTERS_PER_CLUSTERER=25
WANDB_PROJECT_NAME="e2e_PPO_CaveFlyer_gen_traj_track"
#make sure NN_predict is false in clustering.py

## MAKE SURE YOU CHANGE "from_trained" if you don't want to train a whole new batch!'

# ----------------- FIRST ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=100 --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000000 --current_depth=0\
 --num_envs=8 --num_steps=128 --learning_rate=0.00025 --num_repeat_seeds=1 --anneal_ent --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=4 --num_minibatches=4 --track \
 --wandb_project_name="$WANDB_PROJECT_NAME" --anneal_lr --ent_coef=0.01 --from_trained
 




