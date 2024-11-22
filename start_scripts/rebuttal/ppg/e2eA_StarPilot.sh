#!/bin/bash

# CREATE TRAJECTORIES


ENV_ID="procgen:procgen-starpilot-v0"
WANDB_PROJECT_NAME="PPO_StarPilot_comparison_A3"
X_VALUES=(1 2 3 4 5 6 7 8)  # Specify the values for the seed here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    
    # PPG baseline # current_depth=1000 is to disguinish in wandb
    python3 "$(pwd)/methods/fracos_ppg.py" --current_depth=1000 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --total_timesteps=5000000
      
done