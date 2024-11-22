#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 23 12:52:40 2024

@author: x4nno
"""

ENV_ID="LunarLander-v2"
MAX_CLUSTERS_PER_CLUSTERER=5

X_VALUES=(1 2 3)  # Specify the values for the seed here
Y_VALUES=(0 1 2)  # Specify the values for the depth here
LR_VALUES=(0.001)
# Loop over each combination of x and y

for lr in "${LR_VALUES[@]}"; do
    for x in "${X_VALUES[@]}"; do
        for y in "${Y_VALUES[@]}"; do
            # Run the Python script with the current values of x and y
            python3 "$(pwd)/methods/fracos_ppo.py" --current_depth="$y" --seed="$x" --env_id="$ENV_ID" \
             --wandb_project_name="ppo_new_style_LL_all_increment" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
             --gen_strength=0.1 --FraCOs_bias_factor=10.0 --clip_coef=0.1 --num_minibatches=1\
             --update_epochs=16 --learning_rate="$lr" --ent_coef=0.1 --num_steps=256 --num_envs=8 --anneal_ent --total_timesteps=1000000
         done
    done
done

python3 "$(pwd)/methods/fracos_ppo.py" --current_depth=1 --seed=0 --env_id="LunarLander-v2" \
 --wandb_project_name="ppo_new_style_LL_all_increment" --max_clusters_per_clusterer=5\
 --gen_strength=0.1 --FraCOs_bias_factor=10.0 --clip_coef=0.1 --num_minibatches=1\
 --update_epochs=16 --learning_rate=0.001 --ent_coef=0.1 --num_steps=1024 --num_envs=8 --total_timesteps=400000