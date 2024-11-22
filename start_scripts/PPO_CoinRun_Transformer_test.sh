#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="procgen-coinrun"
MAX_CLUSTERS_PER_CLUSTERER=50
WANDB_PROJECT_NAME="PPO_transformer_second_test_CoinRun"
CHAIN_LENGTH=3
#make sure NN_predict is false in clustering.py


# first 


# BELOW IS COMPARING WITH PRIMITIVE AND OTHER DEPTHS OF HIERARCHY

# Define the range for x and y
X_VALUES=(1 2 3 4 5)  # Specify the values for the seed here
Y_VALUES=(0 1 2)  # Specify the values for the depth here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
        
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=1 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --FraCOs_bias_factor=1.0 --clip_coef=0.2 --num_minibatches=1\
      --update_epochs=4 --learning_rate=0.0005 --ent_coef=0.0001 --num_steps=512 --num_envs=8 --proc_num_levels=32\
       --total_timesteps=2000000 --style="grid" --num_minibatches=16 --anneal_lr --track --max_ep_length=999\
        --max_eval_ep_len=1001 --chain_length="$CHAIN_LENGTH" --easy=0 --eval_specific_envs=32 --eval_batch_size=32 --anneal_ent
        
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=1 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --FraCOs_bias_factor=1.0 --clip_coef=0.2 --num_minibatches=1\
      --update_epochs=4 --learning_rate=0.0005 --ent_coef=0.0001 --num_steps=512 --num_envs=8 --proc_num_levels=32\
       --total_timesteps=2000000 --style="grid" --num_minibatches=16 --anneal_lr --track --max_ep_length=999 --anneal_ent\
        --max_eval_ep_len=1001 --chain_length="$CHAIN_LENGTH" --easy=0 --eval_specific_envs=32 --eval_batch_size=32 --finetune_fracos
        
    python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=0 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --FraCOs_bias_factor=1.0 --clip_coef=0.2 --num_minibatches=1\
      --update_epochs=4 --learning_rate=0.0005 --ent_coef=0.0001 --num_steps=512 --num_envs=8 --proc_num_levels=32\
       --total_timesteps=2000000 --style="grid" --num_minibatches=16 --anneal_lr --track --max_ep_length=999\
        --max_eval_ep_len=1001 --chain_length="$CHAIN_LENGTH" --easy=0 --eval_specific_envs=32 --eval_batch_size=32 --anneal_ent
        

done









