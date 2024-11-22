import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import re
import seaborn as sns

# Set a colorblind-friendly palette
sns.set_palette("colorblind")

# Define file paths
file_paths = [
    'plotting_data/Ninja.csv', 
    'plotting_data/Leaper.csv',
    'plotting_data/Starpilot.csv',
    'plotting_data/Fruitbot.csv',
    'plotting_data/Coinrun.csv',
    'plotting_data/Dodgeball.csv',
    'plotting_data/Bigfish.csv'
]

# Define experiment labels
experiment_labels = {
    (1000, False): "PPG",
    (100, False): "OC-PPO",
    (2, False): "FraCOs",
    (2, True): "FraCOs SSR",
    (0, False): "PPO"
}

# Define fixed colors for each experiment
experiment_colors = {
    (1000, False): "blue",
    (100, False): "orange",
    (2, False): "cyan",
    (2, True): "green",
    (0, False): "black"
}

# Define normalization bounds for each game
normalization_bounds = {
    'Ninja': (0, 10),
    'Leaper': (0, 6),
    'Starpilot': (0, 35),
    'Fruitbot': (0, 35),
    'Coinrun': (0, 10),
    'Dodgeball': (0, 10),
    'Bigfish': (0, 25)
}

def moving_average(data, window_size):
    """Compute the moving average of a 1D array."""
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def normalize_scores(scores, min_bound, max_bound):
    """Normalize scores using min-max normalization."""
    return (scores - min_bound) / (max_bound - min_bound)

# Calculate the number of rows needed
n_cols = 3
n_rows = (len(file_paths) + n_cols - 1) // n_cols  # Ceiling division

# Create a figure with subplots
fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(18, 6 * n_rows))

# Flatten axes array for easy iteration
axes = axes.flatten()

# Collect legend handles and labels
handles, labels = [], []

for idx, file_path in enumerate(file_paths):
    data = pd.read_csv(file_path)
    game_name = file_path.split('/')[-1].replace('.csv', '')
    min_bound, max_bound = normalization_bounds[game_name]

    # Normalize the data before any calculations
    for column in data.columns:
        if 'avg_IID_eval_ep_rewards' in column or 'avg_OOD_eval_ep_rewards' in column:
            data[column] = normalize_scores(data[column], min_bound, max_bound)

    experiment_data = {}
    experiment_x = {}

    for column in data.columns:
        # Check if 'load' is in the column name
        is_load = 'load' in column

        # Determine if the column is IID or OOD
        is_iid = 'avg_IID_eval_ep_rewards' in column
        is_ood = 'avg_OOD_eval_ep_rewards' in column

        # Modify regex to capture experiment and seed
        match = re.match(r'.*__(\d+)__(\d+)__.*(avg_IID_eval_ep_rewards|avg_OOD_eval_ep_rewards)$', column)
        if match:
            seed = int(match.group(1))
            experiment = int(match.group(2))
            eval_type = match.group(3)  # Capture whether it's IID or OOD

            if (experiment, is_load, eval_type) not in experiment_data:
                experiment_data[(experiment, is_load, eval_type)] = {}
                experiment_x[(experiment, is_load, eval_type)] = {}
            
            # Drop NaN values from the column and align with global_step
            valid_data = data[['global_step', column]].dropna(subset=[column])
            smoothed_values = moving_average(valid_data[column].values, window_size=1)
            smoothed_steps = valid_data['global_step'].values[:len(smoothed_values)]

            experiment_data[(experiment, is_load, eval_type)][seed] = smoothed_values
            experiment_x[(experiment, is_load, eval_type)][seed] = smoothed_steps

        # Handle OC columns
        elif "OC" in column and ("avg_IID_eval_ep_rewards" in column or "avg_OOD_eval_ep_rewards" in column):
            seed = int(column.split('OC_PPO__')[-1].split('__')[0])
            experiment = 100
            eval_type = 'avg_IID_eval_ep_rewards' if 'avg_IID_eval_ep_rewards' in column else 'avg_OOD_eval_ep_rewards'
            is_load = False

            if (experiment, is_load, eval_type) not in experiment_data:
                experiment_data[(experiment, is_load, eval_type)] = {}
                experiment_x[(experiment, is_load, eval_type)] = {}
            
            # Drop NaN values from the column and align with global_step
            valid_data = data[['global_step', column]].dropna(subset=[column])
            smoothed_values = moving_average(valid_data[column].values, window_size=1)
            smoothed_steps = valid_data['global_step'].values[:len(smoothed_values)]

            experiment_data[(experiment, is_load, eval_type)][seed] = smoothed_values
            experiment_x[(experiment, is_load, eval_type)][seed] = smoothed_steps

    ax = axes[idx]

    for (experiment, is_load, eval_type), seeds_data in experiment_data.items():
        all_x_values = np.unique(np.concatenate([experiment_x[(experiment, is_load, eval_type)][seed] for seed in seeds_data]))
        interpolated_values = []

        for seed, values in seeds_data.items():
            interpolated_y = np.interp(all_x_values, experiment_x[(experiment, is_load, eval_type)][seed], values)
            interpolated_values.append(interpolated_y)

        interpolated_values = np.array(interpolated_values)

        iqm_values = []
        for i in range(interpolated_values.shape[1]):
            sorted_values = np.sort(interpolated_values[:, i])
            middle_values = sorted_values[len(sorted_values)//2 - 2:len(sorted_values)//2 + 3]
            iqm_values.append(np.mean(middle_values))

        iqm_values = np.array(iqm_values)
        sem_values = stats.sem(interpolated_values, axis=0)

        # Determine line style based on eval type
        linestyle = '-' if 'IID' in eval_type else '--'
        color = experiment_colors.get((experiment, is_load), 'black')  # Default to black if not found

        # Plot the normalized IQM values with standard error shading
        line, = ax.plot(all_x_values, iqm_values, label=f"{experiment_labels.get((experiment, is_load), f'Experiment {experiment}')} {'IID' if 'IID' in eval_type else 'OOD'}", color=color, linestyle=linestyle, linewidth=3)
        ax.fill_between(all_x_values, iqm_values - sem_values, iqm_values + sem_values, color=color, alpha=0.2)

        # Collect handles and labels for the legend
        handles.append(line)
        labels.append(f"{experiment_labels.get((experiment, is_load), f'Experiment {experiment}')} {'IID' if 'IID' in eval_type else 'OOD'}")
            
    ax.set_title(game_name, fontsize=20)  # Set individual subplot titles
    ax.set_xlabel('Global step', fontsize=16)
    ax.grid(True, linestyle='--', alpha=0.6)  # Add grid lines
    ax.set_ylabel('Normalized Return', fontsize=16)

plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=18)
# Hide any unused subplots
for ax in axes[len(file_paths):]:
    ax.set_visible(False)

# Create a single legend for the entire figure, positioned to the right

# Adjust layout to make space for the legend and add gaps between plots
plt.subplots_adjust(hspace=0.4, wspace=0.3)

# Set the suptitle for the entire figure
fig.suptitle('Normalized Interquartile Mean Episodic Returns of Procgen Environments', fontsize=20)

plt.tight_layout(rect=[0, 0, 0.85, 1])  # Adjust layout to make space for the legend

# Save the figure as an SVG file
plt.savefig('plotting_data/Ninja.svg', format='svg', bbox_inches='tight')

plt.show()