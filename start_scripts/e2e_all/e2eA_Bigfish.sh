#!/bin/bash

# CREATE TRAJECTORIES


####### Climber doesn't seem to work well at higher than depth 1, we only test to depth 1

ENV_ID="procgen:procgen-bigfish-v0"
MAX_CLUSTERS_PER_CLUSTERER=25

VAE_dims=20
CHAIN_LENGTH=3
FAILURE_MIN=4

#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000000 --current_depth=0\
 --num_envs=32 --num_steps=256 --learning_rate=0.0005 --num_repeat_seeds=1 --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=4 --num_minibatches=4 --track \
 --wandb_project_name="$WANDB_PROJECT_NAME" --ent_coef=0.01 --chain_length=5 --easy=1 \
 --current_depth=0 --vae_latent_shape="$VAE_dims" --n_trajs=100 --proc_start=1 --proc_num_levels=100 --save_network=1
 
 
python3 "$(pwd)/utils/VAE_creation_fracos.py" --env_id="$ENV_ID" --latent_dims="$VAE_dims" --number_its=100
 
python3 "$(pwd)/utils/clustering.py" --vae_latent_shape="$VAE_dims" --current_depth=0 --NN_epochs=10 \
 --chain_length="$CHAIN_LENGTH" --rm_fail --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --failure_min="$FAILURE_MIN" \
 --env_id="$ENV_ID"
 
 
 # ----------------- SECOND ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=999 --total_timesteps=10000000 \
 --num_envs=32 --num_steps=256 --learning_rate=0.0005 --num_repeat_seeds=1 --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=4 --num_minibatches=6 --track \
 --wandb_project_name="$WANDB_PROJECT_NAME" --ent_coef=0.01 --chain_length="$CHAIN_LENGTH" --easy=1 --anneal_ent\
 --current_depth=1 --vae_latent_shape="$VAE_dims" --n_trajs=100 --vae \
 --FraCOs_bias_factor=1 --proc_start=1 --proc_num_levels=100 --save_network=1 --load_network=1
 
 
python3 "$(pwd)/utils/clustering.py" --vae_latent_shape="$VAE_dims" --current_depth=1 --NN_epochs=10 \
 --chain_length="$CHAIN_LENGTH" --rm_fail --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
 --failure_min="$FAILURE_MIN" --env_id="$ENV_ID"
 
 
 # ------------------- OC warm up ------------------- # 
python3 methods/OC_PPO.py --warmup=1 --env_id="$ENV_ID" --total_timesteps=20000000 \
 --wandb_project_name="$WANDB_PROJECT_NAME" --proc_start=1 --proc_num_levels=100 --num_envs=32
 
 
WANDB_PROJECT_NAME="PPO_Bigfish_comparison_A2"
VAE_LATENT_SHAPE=20


#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------


X_VALUES=(1 2 3)  # Specify the values for the seed here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    
    # OC 
    python3 methods/OC_PPO.py --warmup=0 --env_id="$ENV_ID" --total_timesteps=5000000 --seed="$x"\
     --wandb_project_name="$WANDB_PROJECT_NAME" --proc_start=1 --proc_num_levels=32 --num_envs=32 --eval_batch_size=32
    
    # PPO baseline
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8 \
     --update_epochs=4 --ent_coef=0.01 --num_steps=256 --num_envs=64\
     --total_timesteps=5000000 --style="grid" --track --max_ep_length=999 \
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --learning_rate=0.0005\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32
      

    # FraCOs 
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=2 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8\
     --update_epochs=4 --ent_coef=0.01 --num_steps=128 --num_envs=64 --learning_rate=0.0005\
      --total_timesteps=5000000 --style="grid" --track --max_ep_length=999 --anneal_ent\
      --max_eval_ep_len=1000 --chain_length="$CHAIN_LENGTH" --anneal_ent --vf_coef=0.5\
      --vae_latent_shape="$VAE_LATENT_SHAPE" --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --load_network=1
done


#### Remove this it's just for checking temporaily
python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=2 --seed=1 --env_id="procgen:procgen-bigfish-v0" \
     --wandb_project_name="Cheery_check" --max_clusters_per_clusterer=25\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=8\
     --update_epochs=4 --ent_coef=0.01 --num_steps=128 --num_envs=64 --learning_rate=0.0005\
      --total_timesteps=5000000 --style="grid" --track --max_ep_length=999 --anneal_ent\
      --max_eval_ep_len=1000 --chain_length="3" --anneal_ent --vf_coef=0.5\
      --vae_latent_shape=20 --easy=1 --eval_specific_envs=32 --eval_batch_size=32 --load_network=1

