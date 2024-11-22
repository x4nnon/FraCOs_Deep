#!/bin/bash

# CREATE TRAJECTORIES


####### Climber doesn't seem to work well at higher than depth 1, we only test to depth 1

MAX_CLUSTERS_PER_CLUSTERER=25
WANDB_PROJECT_NAME="PPO_25"
VAE_dims=20
CHAIN_LENGTH=3
FAILURE_MIN=7

#make sure NN_predict is false in clustering.py

 
WANDB_PROJECT_NAME="PPO_25"
VAE_LATENT_SHAPE=20


#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------


X_VALUES=(4 5 6 7 8)  # Specify the values for the seed here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do

    ENV_ID="procgen-bigfish"
    
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo_25mil.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=20000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --gen_traj
      
    ENV_ID="procgen-climber"
    
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo_25mil.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=20000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --gen_traj
      

    ENV_ID="procgen-coinrun"
    
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo_25mil.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=20000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --gen_traj
      
     ENV_ID="procgen-dodgeball"
     
     # PPO baseline
     python3 "$(pwd)/methods/fracos_ppo_25mil.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
      --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
      --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
      --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
      --total_timesteps=20000000 --style="grid" --track --max_ep_length=999 \
       --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
       --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --gen_traj
       
    ENV_ID="procgen-fruitbot"
    
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo_25mil.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=20000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --gen_traj
      
    ENV_ID="procgen-leaper"
    
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo_25mil.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=20000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --gen_traj
     
    ENV_ID="procgen-ninja"
    
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo_25mil.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=20000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --gen_traj
      
    ENV_ID="procgen-plunder"
    
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo_25mil.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=20000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --gen_traj
      
      
    ENV_ID="procgen-starpilot"
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo_25mil.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=20000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --vae --gen_traj

done


