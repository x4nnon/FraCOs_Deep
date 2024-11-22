#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="procgen-starpilot"
MAX_CLUSTERS_PER_CLUSTERER=100
WANDB_PROJECT_NAME="e2e_PPO_StarPilot_gen_traj_track_A"
VAE_dims=20

#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=1000 --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000000 --current_depth=0\
 --num_envs=64 --num_steps=256 --learning_rate=0.0005 --num_repeat_seeds=1 --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=4 --num_minibatches=4 --track \
 --wandb_project_name="$WANDB_PROJECT_NAME" --ent_coef=0.01 --chain_length=5 --easy=1 --anneal_lr --from_trained \
 --current_depth=0 --vae_latent_shape="$VAE_dims" --n_trajs=100
 
 
python3 "$(pwd)/utils/VAE_creation_fracos.py" --env_id="$ENV_ID" --latent_dims="$VAE_dims" --number_its=200
 
 
python3 "$(pwd)/utils/clustering.py" --vae_latent_shape="$VAE_dims" --current_depth=0 --NN_epochs=20 \
 --chain_length=3 --rm_fail --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"
 
 
# ----------------- SECOND ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=1000 --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000000 --current_depth=0\
 --num_envs=64 --num_steps=256 --learning_rate=0.0005 --num_repeat_seeds=1 --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=4 --num_minibatches=6 --track \
 --wandb_project_name="$WANDB_PROJECT_NAME" --ent_coef=0.01 --chain_length=3 --easy=1 --anneal_lr \
 --current_depth=1 --vae_latent_shape="$VAE_dims" --n_trajs=100 --vae --FraCOs_bias_factor=1
 
 
python3 "$(pwd)/utils/clustering.py" --vae_latent_shape="$VAE_dims" --current_depth=1 --NN_epochs=20 \
 --chain_length=3 --rm_fail --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"
 
 
 




