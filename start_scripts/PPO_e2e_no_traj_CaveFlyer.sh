#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="procgen-caveflyer"
MAX_CLUSTERS_PER_CLUSTERER=20
WANDB_PROJECT_NAME="e2e_PPO_CaveFlyer_no_trajs_fastcode_mcpc20_epnolimit_cl_2_mcs50"
CHAIN_LENGTH=2
VAE_LATENT_SHAPE=10
#make sure NN_predict is false in clustering.py

# create VAE
python3 "$(pwd)/utils/VAE_creation_fracos.py" --env_id="$ENV_ID" --number_its=200 --latent_dims="$VAE_LATENT_SHAPE"

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min=1 --max_depth=2 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=50 --current_depth=0 \
--supp_amount=2 --env_id="$ENV_ID" --style="grid" --chain_length="$CHAIN_LENGTH" --NN_epochs=1000
#make sure NN_predict is false in clustering.py

# BELOW IS COMPARING WITH PRIMITIVE AND OTHER DEPTHS OF HIERARCHY

# Define the range for x and y
X_VALUES=(1 2 3 4 5)  # Specify the values for the seed here
Y_VALUES=(1 2)  # Specify the values for the depth here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    # Run the Python script with the current values of x and y
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=1\
     --update_epochs=4 --learning_rate=0.00025 --ent_coef=0.1 --num_steps=128 --num_envs=8 --report_epoch=51200\
      --total_timesteps=5000000 --style="grid" --num_minibatches=1 --anneal_lr --track --max_ep_length=999 \
      --eval_specific_envs=16 --max_eval_ep_len=999 --chain_length="$CHAIN_LENGTH" --anneal_ent --easy=0
      
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=1 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
     --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=1\
     --update_epochs=4 --learning_rate=0.00025 --ent_coef=0.1 --num_steps=128 --num_envs=8 --report_epoch=51200\
      --total_timesteps=5000000 --style="grid" --num_minibatches=1 --anneal_lr --track --max_ep_length=999 \
      --eval_specific_envs=16 --max_eval_ep_len=999 --chain_length="$CHAIN_LENGTH" --anneal_ent --easy=0
         
        python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=2 --seed="$x" --env_id="$ENV_ID" \
         --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
         --gen_strength=0.05 --FraCOs_bias_factor=1.0 --clip_coef=0.1 --num_minibatches=1\
         --update_epochs=4 --learning_rate=0.00025 --ent_coef=0.1 --num_steps=128 --num_envs=8 --report_epoch=51200\
          --total_timesteps=5000000 --style="grid" --num_minibatches=1 --anneal_lr --track --max_ep_length=999 \
          --eval_specific_envs=16 --max_eval_ep_len=999 --chain_length="$CHAIN_LENGTH" --anneal_ent --easy=0
done






