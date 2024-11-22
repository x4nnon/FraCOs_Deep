#!/bin/bash

# IMPORTANT: You must go into the fracos_tabularQ and generate trajectory files and change the following
#             arguments:
#             reserve_set: tuple = ([10,10],[10,8],[10,2],[2,10],[8,10],[7,7],[9,9],[8,8],[10,4],[4,10])


# CREATE TRAJECTORIES

ENV_ID="MetaGridEnv/metagrid-v0"
STYLE="Four_rooms"
MAX_CLUSTERS_PER_CLUSTERER=20
WANDB_PROJECT_NAME="e2e_Tabular_Q_Four_rooms_reserved"
CHAIN_LENGTH=4
#make sure NN_predict is false in clustering.py

# ----------------- FIRST ----------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=50 --traj_seed=1\
 --method="tabularQ" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000 --current_depth=0\
 --num_envs=1 --num_steps=256 --learning_rate=0.0003 --style="$STYLE" --fix_mdp \
 --toggle_reserve_set=1 --chain_length="$CHAIN_LENGTH"

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="0.97" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=5 --current_depth=0 \
--supp_amount=25 --env_id="$ENV_ID" --style="$STYLE" --NN_epochs=1000 --chain_length="$CHAIN_LENGTH" #make sure NN_predict is false in clustering.py
# ------------------- Second --------------------------

python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=50 --traj_seed=2\
 --method="tabularQ" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000 --current_depth=1\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --num_envs=1 --num_steps=256 --learning_rate=0.0003\
  --style="$STYLE" --fix_mdp \
  --toggle_reserve_set=1 --chain_length="$CHAIN_LENGTH"

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="0.97" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=5 --current_depth=1 --incremental\
 --supp_amount=25 --env_id="$ENV_ID" --style="$STYLE" --NN_epochs=1000 --chain_length="$CHAIN_LENGTH"

# ------------------- Third --------------------------

python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=50 --traj_seed=3\
 --method="tabularQ" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000 --current_depth=2\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --num_envs=1 --num_steps=256 --learning_rate=0.0003 \
 --style="$STYLE" --fix_mdp \
 --toggle_reserve_set=1 --chain_length="$CHAIN_LENGTH"

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="0.97" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=5 --current_depth=2 --incremental\
 --supp_amount=25 --env_id="$ENV_ID" --style="$STYLE" --NN_epochs=1000 --chain_length="$CHAIN_LENGTH"

# ----------------- Fourth ---------------------------

python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=50 --traj_seed=4\
 --method="tabularQ" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000 --current_depth=3\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --num_envs=1 --num_steps=256 --learning_rate=0.0003 \
 --style="$STYLE" --fix_mdp \
 --toggle_reserve_set=1 --chain_length="$CHAIN_LENGTH"

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="0.97" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=5 --current_depth=3 --incremental\
 --supp_amount=25 --env_id="$ENV_ID" --style="$STYLE" --NN_epochs=1000 --chain_length="$CHAIN_LENGTH"

# ------------- Fifth -------------------------
python3 "$(pwd)/utils/generate_trajectories.py" --n_trajs=50 --traj_seed=5\
 --method="tabularQ" --env_id="$ENV_ID" --max_ep_length=1000 --total_timesteps=10000 --current_depth=4\
 --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --num_envs=1 --num_steps=256 --learning_rate=0.0003 \
 --style="$STYLE" --fix_mdp \
 --toggle_reserve_set=1 --chain_length="$CHAIN_LENGTH"

# CREATE FraCOs

# no == incremental on this one which will remove all of the current values.
python3 "$(pwd)/utils/clustering.py" --env_id="$ENV_ID"  --failure_min="0.97" --max_depth=1 \
--max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" --min_cluster_size=5 --current_depth=4 --incremental\
 --supp_amount=25 --env_id="$ENV_ID" --style="$STYLE" --NN_epochs=1000 --chain_length="$CHAIN_LENGTH"


# BELOW IS COMPARING WITH PRIMITIVE AND OTHER DEPTHS OF HIERARCHY

# Define the range for x and y
X_VALUES=(1 2 3 4 5 6 7 8 9 10)  # Specify the values for the seed here
Y_VALUES=(0 1 2 3 4)  # Specify the values for the depth here
LR_VALUES=(0.1)
# Loop over each combination of x and y

for lr in "${LR_VALUES[@]}"; do
    for x in "${X_VALUES[@]}"; do
        for y in "${Y_VALUES[@]}"; do
            # Run the Python script with the current values of x and y
            python3 "$(pwd)/methods/fracos_tabularQ.py" --current_depth="$y" --seed="$x" --env_id="MetaGridEnv/metagrid-v0" \
             --wandb_project_name="$WANDB_PROJECT_NAME" --max_clusters_per_clusterer="$MAX_CLUSTERS_PER_CLUSTERER" \
             --gen_strength=0.01 --FraCOs_bias_factor=100.0 --alpha="$lr" --style="$STYLE" --num_envs=1 --total_timesteps=10000 \
             --toggle_reserve_set=0 --chain_length="$CHAIN_LENGTH"
         done
    done
done
