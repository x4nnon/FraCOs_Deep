#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="procgen-starpilot"
MAX_CLUSTERS_PER_CLUSTERER=100
WANDB_PROJECT_NAME="PPO_StarPilot_comparison_A"
VAE_LATENT_SHAPE=20
CHAIN_LENGTH=3

#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------


X_VALUES=(1 2 3 4 5)  # Specify the values for the seed here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    
    # Run the Python script with the current values of x and y
    # python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
    # --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
    # --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8\
    # --update_epochs=4 --ent_coef=0.01 --num_steps=256 --num_envs=64\
    #  --total_timesteps=5000000 --style="grid" --anneal_lr --track --max_ep_length=999 \
    #  --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" \
    #  --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32
     
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=2 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8\
     --update_epochs=4 --ent_coef=0.02 --num_steps=128 --num_envs=64\
      --total_timesteps=5000000 --style="grid" --anneal_lr --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --anneal_ent --vf_coef=0.2\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32
done

 
 
 




