#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="procgen-coinrun"
MAX_CLUSTERS_PER_CLUSTERER=50
WANDB_PROJECT_NAME="e2e_PPO_CoinRun_increment_cluster"
CHAIN_LENGTH=5
VAE_LATENT_SHAPE=10
#make sure NN_predict is false in clustering.py



# first 

#gen trajs
python3 "$(pwd)/utils/generate_trajectories.py" --env_id="$ENV_ID" --proc_start=3 --proc_num_levels=1 --current_depth=0 \
 --total_timesteps=200000 --num_repeat_seeds=50 --n_trajs=50 --specific_proc_list_input="(3, 4, 10, 13, 14, 19, 21, 26, 27, 33, 20, 32)"
 # create VAE only on depth 0
# python3 "$(pwd)/utils/VAE_creation_fracos.py" --env_id="$ENV_ID" --number_its=200 --latent_dims="$VAE_LATENT_SHAPE"

# cluster
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID" --failure_min=1 --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=10 --current_depth=0 \
--supp_amount=0 --env_id="$ENV_ID" --style="grid" --chain_length="$CHAIN_LENGTH" --NN_epochs=50 --vae \
--vae_latent_shape="$VAE_LATENT_SHAPE" --min_PI_score=0.1
 
# second

#gen trajs
python3 "$(pwd)/utils/generate_trajectories.py" --env_id="$ENV_ID" --proc_start=4 --proc_num_levels=1 --current_depth=1 \
 --total_timesteps=1000000 --num_repeat_seeds=200 --n_trajs=200 --chain_length="$CHAIN_LENGTH" --specific_proc_list_input="(1,2,5,6,7,9,11,12,15,16)"

# cluster
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min=1 --max_depth=1 \
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=10 --current_depth=1 \
 --supp_amount=0 --env_id="$ENV_ID" --style="grid" --chain_length="$CHAIN_LENGTH" --NN_epochs=50 --vae \
 --vae_latent_shape="$VAE_LATENT_SHAPE" --min_PI_score=0.1



# BELOW IS COMPARING WITH PRIMITIVE AND OTHER DEPTHS OF HIERARCHY

# Define the range for x and y
X_VALUES=(1 2 3 4 5)  # Specify the values for the seed here
Y_VALUES=(0 1 2)  # Specify the values for the depth here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    
    # Run the Python script with the current values of x and y
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.5 --FraCOs_bias_factor=1.0 --clip_coef=0.2 --num_minibatches=1\
     --update_epochs=4 --learning_rate=0.0005 --ent_coef=0.01 --num_steps=256 --num_envs=32\
      --total_timesteps=1000000 --style="grid" --num_minibatches=4 --anneal_lr --track --max_ep_length=999 \
      --eval_specific_envs=32 --max_eval_ep_len=900 --chain_length="$CHAIN_LENGTH" \
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --specific_proc_list_input="(1,2,5,6,7,9,11,12,15,16)"
      
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=1 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.5 --FraCOs_bias_factor=1.0 --clip_coef=0.2 --num_minibatches=1\
     --update_epochs=4 --learning_rate=0.0005 --ent_coef=0.01 --num_steps=170 --num_envs=32\
      --total_timesteps=1000000 --style="grid" --num_minibatches=4 --anneal_lr --track --max_ep_length=999 \
      --eval_specific_envs=32 --max_eval_ep_len=900 --chain_length="$CHAIN_LENGTH" \
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --specific_proc_list_input="(1,2,5,6,7,9,11,12,15,16)"
     
     
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=2 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.5 --FraCOs_bias_factor=1.0 --clip_coef=0.2 --num_minibatches=1\
     --update_epochs=4 --learning_rate=0.0005 --ent_coef=0.01 --num_steps=170 --num_envs=32\
      --total_timesteps=1000000 --style="grid" --num_minibatches=4 --anneal_lr --track --max_ep_length=999 \
      --eval_specific_envs=32 --max_eval_ep_len=900 --chain_length="$CHAIN_LENGTH" \
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --specific_proc_list_input="(1,2,5,6,7,9,11,12,15,16)"
done









