#!/bin/bash

# CREATE TRAJECTORIES


####### Climber doesn't seem to work well at higher than depth 1, we only test to depth 1

ENV_ID="procgen:procgen-leaper-v0"
MAX_CLUSTERS_PER_CLUSTERER=25
WANDB_PROJECT_NAME="e2e_PPO_Leaper_gen_traj_track_A2"
WANDB_PROJECT_NAME_comp="PPO_Leaper_comparison_A3"
VAE_dims=20
CHAIN_LENGTH=3
FAILURE_MIN=4

#make sure NN_predict is false in clustering.py


 

VAE_LATENT_SHAPE=20


#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------


X_VALUES=(1 2 3 4 5 6 7 8 ) # Specify the values for the seed here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    
    # FraCOs 
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=2 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME_comp" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8\
     --update_epochs=4 --ent_coef=0.01 --num_steps=128 --num_envs=64 --learning_rate=0.0005\
      --total_timesteps=5000000 --style="grid" --track --max_ep_length=999 --anneal_ent\
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --anneal_ent --vf_coef=0.5\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --load_network=0
done


