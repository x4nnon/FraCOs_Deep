#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="procgen-ninja"
MAX_CLUSTERS_PER_CLUSTERER=100
WANDB_PROJECT_NAME="e2e_PPO_Ninja_gen_traj_track_A"
VAE_dims=20

#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=1000 --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000000 --current_depth=0\
 --num_envs=64 --num_steps=256 --learning_rate=0.0005 --num_repeat_seeds=1 --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=4 --num_minibatches=4 --track \
 --wandb_project_name="$WANDB_PROJECT_NAME" --ent_coef=0.01 --chain_length=5 --easy=1 --anneal_lr \
 --current_depth=0 --vae_latent_shape="$VAE_dims" --n_trajs=100
 
 
python3 "$(pwd)/utils/VAE_creation_fracos.py" --env_id="$ENV_ID" --latent_dims="$VAE_dims" --number_its=200
 
 
python3 "$(pwd)/utils/clustering.py" --vae_latent_shape="$VAE_dims" --current_depth=0 --NN_epochs=100 \
 --chain_length=3 --rm_fail --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --failure_min=7.5 \
 --env_id="$ENV_ID"
 
 
 
# ----------------- SECOND ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=1000 --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000000 --current_depth=0\
 --num_envs=64 --num_steps=256 --learning_rate=0.0005 --num_repeat_seeds=1 --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=4 --num_minibatches=6 --track \
 --wandb_project_name="$WANDB_PROJECT_NAME" --ent_coef=0.01 --chain_length=3 --easy=1 --anneal_lr \
 --current_depth=1 --vae_latent_shape="$VAE_dims" --n_trajs=100 --vae --FraCOs_bias_factor=1
 
 
python3 "$(pwd)/utils/clustering.py" --vae_latent_shape="$VAE_dims" --current_depth=1 --NN_epochs=20 \
 --chain_length=3 --rm_fail --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
 --failure_min=7.5 --env_id="$ENV_ID"
 
 
 
ENV_ID="procgen-ninja"
WANDB_PROJECT_NAME="PPO_Ninja_comparison_A"
VAE_LATENT_SHAPE=20
CHAIN_LENGTH=3

#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------


X_VALUES=(1 2 3 4 5)  # Specify the values for the seed here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    
    # Run the Python script with the current values of x and y
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=4 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=5000000 --style="grid" --anneal_lr --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" \
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32
     
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=2 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8\
     --update_epochs=4 --ent_coef=0.02 --num_steps=128 --num_envs=64\
      --total_timesteps=5000000 --style="grid" --anneal_lr --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --anneal_ent --vf_coef=0.2\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32
done



