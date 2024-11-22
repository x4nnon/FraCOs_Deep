#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="procgen-coinrun"
MAX_CLUSTERS_PER_CLUSTERER=20
WANDB_PROJECT_NAME="e2e_PPO_CoinRun_reduced_final_hard_no_fbias_longer"
CHAIN_LENGTH=2
VAE_LATENT_SHAPE=10
#make sure NN_predict is false in clustering.py

# create VAE
python3 "$(pwd)/utils/VAE_creation_fracos.py" --env_id="$ENV_ID" --number_its=200 --latent_dims="$VAE_LATENT_SHAPE"


# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min=1 --max_depth=2 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=100 --current_depth=0 \
--supp_amount=0 --env_id="$ENV_ID" --style="grid" --chain_length="$CHAIN_LENGTH" --NN_epochs=200 --vae \
--vae_latent_shape="$VAE_LATENT_SHAPE" --min_PI_score=0.3
#make 

# BELOW IS COMPARING WITH PRIMITIVE AND OTHER DEPTHS OF HIERARCHY

# Define the range for x and y
X_VALUES=(1 2 3 4 5)  # Specify the values for the seed here
Y_VALUES=(0 1 2)  # Specify the values for the depth here
LR_VALUES=(0.00025)
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    
    # Run the Python script with the current values of x and y
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=1\
     --update_epochs=4 --learning_rate="$lr" --ent_coef=0.01 --num_steps=256 --num_envs=8\
      --total_timesteps=5000000 --style="grid" --num_minibatches=1 --anneal_lr --track --max_ep_length=999 \
      --eval_specific_envs=32 --max_eval_ep_len=200 --chain_length="$CHAIN_LENGTH" \
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=0
      
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=1 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=1\
     --update_epochs=4 --learning_rate="$lr" --ent_coef=0.01 --num_steps=170 --num_envs=8\
      --total_timesteps=5000000 --style="grid" --num_minibatches=1 --anneal_lr --track --max_ep_length=999 \
      --eval_specific_envs=32 --max_eval_ep_len=200 --chain_length="$CHAIN_LENGTH" \
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=0
     
     
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=2 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=1\
     --update_epochs=4 --learning_rate="$lr" --ent_coef=0.01 --num_steps=170 --num_envs=8\
      --total_timesteps=5000000 --style="grid" --num_minibatches=1 --anneal_lr --track --max_ep_length=999 \
      --eval_specific_envs=32 --max_eval_ep_len=200 --chain_length="$CHAIN_LENGTH" \
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=0
done









