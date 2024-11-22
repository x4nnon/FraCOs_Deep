#!/bin/bash

# CREATE TRAJECTORIES

ENV_ID="LunarLander-v2"
MAX_CLUSTERS_PER_CLUSTERER=25
WANDB_PROJECT_NAME="e2e_PPO_LL_no_anneal"
#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=50 --traj_seed=1\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=2000 --total_timesteps=2000000 --current_depth=0\
 --num_envs=8 --num_steps=256 --learning_rate=0.001 --num_repeat_seeds=50 --anneal_ent --style="grid"\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --update_epochs=16 --num_minibatches=1

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min=200 --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=25 --current_depth=0 \
--supp_amount=25 --env_id="$ENV_ID" --style="grid" #make sure NN_predict is false in clustering.py

# ------------------- Second --------------------------

python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=50 --traj_seed=2\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=2000 --total_timesteps=2000000 --current_depth=1 \
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --num_envs=8 --num_steps=256 --learning_rate=0.001\
 --num_repeat_seeds=50 --n_trajs=50 --style="grid" --anneal_ent --ent_coef=0.1 --FraCOs_bias_factor=100 \
 --update_epochs=16 --num_minibatches=1

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="0.97" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=25 --current_depth=1 --incremental \
--supp_amount=25 --env_id="$ENV_ID" --style="grid"

# ------------------- Third --------------------------

python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=50 --traj_seed=3\
 --method="PPO" --env_id="$ENV_ID" --max_ep_length=2000 --total_timesteps=2000000 --current_depth=2 \
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --num_envs=8 --num_steps=256 --learning_rate=0.001\
 --num_repeat_seeds=50 --n_trajs=50 --style="grid" --anneal_ent --ent_coef=0.1 --FraCOs_bias_factor=100 \
 --update_epochs=16 --num_minibatches=1

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="0.97" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=25 --current_depth=2 --incremental \
--supp_amount=25 --env_id="$ENV_ID" --style="grid"


# BELOW IS COMPARING WITH PRIMITIVE AND OTHER DEPTHS OF HIERARCHY

# Define the range for x and y
X_VALUES=(1 2 3 4 5)  # Specify the values for the seed here
Y_VALUES=(0 1 2 3)  # Specify the values for the depth here
LR_VALUES=(0.001)
# Loop over each combination of x and y

for lr in "${LR_VALUES[@]}"; do
    for x in "${X_VALUES[@]}"; do
        for y in "${Y_VALUES[@]}"; do
            # Run the Python script with the current values of x and y
            python3 "$(pwd)/methods/fracos_ppo.py" --current_depth="$y" --seed="$x" --env_id="$ENV_ID" \
             --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER"\
             --gen_strength=0.1 --FraCOs_bias_factor=10.0 --clip_coef=0.1 --num_minibatches=1\
             --update_epochs=16 --learning_rate="$lr" --ent_coef=0.1 --num_steps=256 --num_envs=8\
              --total_timesteps=500000 --style="grid" --ent_anneal --num_minibatches=1
         done
    done
done


