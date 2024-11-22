#!/bin/bash

# CREATE TRAJECTORIES


####### Climber doesn't seem to work well at higher than depth 1, we only test to depth 1

ENV_ID="procgen:procgen-dodgeball-v0"
MAX_CLUSTERS_PER_CLUSTERER=25
WANDB_PROJECT_NAME="e2e_PPO_Dodgeball_gen_traj_track_A3"
WANDB_PROJECT_NAME_comp="PPO_Dodgeball_comparison_A3"
VAE_dims=20
CHAIN_LENGTH=3
FAILURE_MIN=4

#make sure NN_predict is false in clustering.py

 
 
 # ------------------- OC warm up ------------------- # 
python3 methods/OC_PPO.py --warmup=1 --env_id="$ENV_ID" --total_timesteps=20000000 \
 --wandb_project_name="$WANDB_PROJECT_NAME" --proc_start=1 --proc_num_levels=100 --num_envs=32
 
 

VAE_LATENT_SHAPE=20


#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------


X_VALUES=(1 2 3)  # Specify the values for the seed here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME_comp" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=2 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=5000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32
      
    # OC 
    python3 methods/OC_PPO.py --warmup=0 --env_id="$ENV_ID" --total_timesteps=5000000 --seed="$x"\
     --wandb_project_name="$WANDB_PROJECT_NAME_comp" --proc_start=1 --proc_num_levels=32 --num_envs=32 --eval_batch_size=32
     
     
    # FraCOs 
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=2 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME_comp" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8\
     --update_epochs=2 --ent_coef=0.01 --num_steps=128 --num_envs=64 --learning_rate=0.0005\
      --total_timesteps=5000000 --style="grid" --track --max_ep_length=999 --anneal_ent\
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --anneal_ent --vf_coef=0.5\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --load_network=1
done


