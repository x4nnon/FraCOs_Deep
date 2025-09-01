#!/bin/bash

# Single-stage pipeline mirroring e2eA_Fruitbot.sh FIRST stage only,
# but adds GAN visualization inside clustering (controlled by flags).

ENV_ID="procgen:procgen-fruitbot-v0"
MAX_CLUSTERS_PER_CLUSTERER=25
WANDB_PROJECT_NAME="e2e_PPO_Fruitbot_gen_traj_track_A2"
VAE_dims=20
CHAIN_LENGTH=3
FAILURE_MIN=7

# 1) Generate trajectories (single stage)
# python3 "$(pwd)/utils/generate_trajectories.py" --traj_seed=1 \
#  --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000000 --current_depth=0 \
#  --num_envs=32 --num_steps=256 --learning_rate=0.0005 --num_repeat_seeds=1 --style="grid" \
#  --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=2 --num_minibatches=4 --track \
#  --wandb_project_name="$WANDB_PROJECT_NAME" --ent_coef=0.01 --chain_length=5 --easy=1 --from_trained \
#  --current_depth=0 --vae_latent_shape="$VAE_dims" --n_trajs=100 --proc_start=1 --proc_num_levels=100 --save_network=1

# 2) Train VAE
# python3 "$(pwd)/utils/VAE_creation_fracos.py" --env_id="$ENV_ID" --latent_dims="$VAE_dims" --number_its=100

# 3) Clustering with GAN plotting enabled (new flags in clustering.py)
python3 "$(pwd)/utils/clustering.py" --vae_latent_shape="$VAE_dims" --current_depth=0 --NN_epochs=10 \
 --chain_length="$CHAIN_LENGTH" --rm_fail --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --failure_min="$FAILURE_MIN" \
 --env_id="$ENV_ID" --plot_gan --gan_plot_samples=16 --augment_data_type="GAN"


