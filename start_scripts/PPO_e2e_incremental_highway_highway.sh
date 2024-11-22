#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="highway:highway-fast-v0"
STYLE="grid"
MAX_CLUSTERS_PER_CLUSTERER=10
WANDB_PROJECT_NAME="e2e_PPO_highway_highway_a"
N_TRAJ=1000
TOTAL_TIMESTEPS=20000
FAILURE_MIN=19.0
#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs="$N_TRAJ" --num_repeat_seeds="$N_TRAJ" --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps="$TOTAL_TIMESTEPS" --current_depth=0\
 --num_envs=4 --num_steps=32 --learning_rate=0.003 --style="$STYLE" --FraCOs_bias_factor=100 \
 --update_epochs=16 --num_minibatches=1 --gen_strength=0.33

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="$FAILURE_MIN" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=10 --current_depth=0\
 --supp_amount=25 --env_id="$ENV_ID" --style="$STYLE" --NN_epochs=1000 #make sure NN_predict is false in clustering.py
# ------------------- Second --------------------------

python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs="$N_TRAJ" --num_repeat_seeds="$N_TRAJ" --traj_seed=2\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps="$TOTAL_TIMESTEPS" --current_depth=1\
 --num_envs=4 --num_steps=32 --learning_rate=0.003 --style="$STYLE" --FraCOs_bias_factor=100 \
 --update_epochs=16 --num_minibatches=1 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --gen_strength=0.33

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="$FAILURE_MIN" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=10 --current_depth=1 --incremental\
 --supp_amount=25 --env_id="$ENV_ID" --style="$STYLE" --NN_epochs=1000 --gen_strength=0.33
 
 ## 
 
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs="$N_TRAJ" --num_repeat_seeds="$N_TRAJ" --traj_seed=2\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps="$TOTAL_TIMESTEPS" --current_depth=2\
 --num_envs=4 --num_steps=32 --learning_rate=0.003 --style="$STYLE" --FraCOs_bias_factor=100 \
 --update_epochs=16 --num_minibatches=1 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --gen_strength=0.33

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="$FAILURE_MIN" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=10 --current_depth=2 --incremental\
 --supp_amount=25 --env_id="$ENV_ID" --style="$STYLE" --NN_epochs=1000 --gen_strength=0.33


# BELOW IS COMPARING WITH PRIMITIVE AND OTHER DEPTHS OF HIERARCHY

# Define the range for x and y
X_VALUES=(1 2 3 4 5)  # Specify the values for the seed here
Y_VALUES=(1 2 3)  # Specify the values for the depth here
LR_VALUES=(0.003)
# Loop over each combination of x and y

for lr in "${LR_VALUES[@]}"; do
    for x in "${X_VALUES[@]}"; do
        for y in "${Y_VALUES[@]}"; do
            # Run the Python script with the current values of x and y
            python3 "$(pwd)/methods/fracos_ppo.py" --current_depth="$y" --seed="$x" --env_id="$ENV_ID" \
             --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
             --gen_strength=0.5 --FraCOs_bias_factor=10.0 --clip_coef=0.1 --num_minibatches=1\
             --update_epochs=10 --learning_rate="$lr" --ent_coef=0.1  --style="grid" --total_timesteps=20000 \
             --anneal_ent --num_minibatches=1 --num_envs=4 --track --num_steps=32 --report_epoch=1280
         done
    done
done