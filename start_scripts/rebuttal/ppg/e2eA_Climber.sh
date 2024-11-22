#!/bin/bash

# CREATE TRAJECTORIES


####### Climber doesn't seem to work well at higher than depth 1, we only test to depth 1

ENV_ID="procgen:procgen-climber-v0" 
 
WANDB_PROJECT_NAME="PPO_Climber_comparison_A2"
X_VALUES=(1 2 3 4 5 6 7 8)  # Specify the values for the seed here
# Loop over each combination of x and y


for x in "${X_VALUES[@]}"; do
    
    # PPG baseline # current_depth=1000 is to disguinish in wandb
    python3 "$(pwd)/methods/fracos_ppg.py" --current_depth=1000 --seed="$x" --env_id="$ENV_ID" \
     --wandb_project_name="$WANDB_PROJECT_NAME" --total_timesteps=5000000
      
done



