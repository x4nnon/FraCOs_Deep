import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import re
import seaborn as sns

# Set a colorblind-friendly palette
sns.set_palette("colorblind")

# Define file paths
# file_paths = [
#     'plotting_data/four_rooms_tabular.csv',
#     'plotting_data/Nine_rooms_data.csv',
#     'plotting_data/Ramesh_maze_data.csv'
# ]

file_paths = [
    'plotting_data/MG14_data.csv',
    'plotting_data/MG21_data.csv',
]

# Define experiment labels and colors
experiment_labels = {
    4: "Depth 4",
    3: "Depth 3",
    2: "Depth 2",
    1: "Depth 1",
    0: "Q Learning"
}

experiment_colors = sns.color_palette("colorblind", n_colors=len(experiment_labels))

def moving_average(data, window_size):
    """Compute the moving average of a 1D array."""
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

# Create a figure with subplots
fig, axes = plt.subplots(nrows=1, ncols=len(file_paths), figsize=(18, 6), sharey=True)

# Collect legend handles and labels
handles, labels = [], []

for idx, file_path in enumerate(file_paths):
    data = pd.read_csv(file_path)
    experiment_data = {}
    experiment_x = {}

    for column in data.columns:
        match = re.match(r'.*__(\d+)__(\d+)__.*avg_eval_ep_rewards$', column)
        if match:
            seed = int(match.group(1))
            experiment = int(match.group(2))
            
            if experiment not in experiment_data:
                experiment_data[experiment] = {}
                experiment_x[experiment] = {}
            
            # Drop NaN values from the column and align with global_step
            valid_data = data[['global_step', column]].dropna(subset=[column])
            smoothed_values = moving_average(valid_data[column].values, window_size=10)
            smoothed_steps = valid_data['global_step'].values[:len(smoothed_values)]

            experiment_data[experiment][seed] = smoothed_values
            experiment_x[experiment][seed] = smoothed_steps

    ax = axes[idx]
    for experiment, seeds_data in experiment_data.items():
        all_x_values = np.unique(np.concatenate([experiment_x[experiment][seed] for seed in seeds_data]))
        interpolated_values = []

        for seed, values in seeds_data.items():
            interpolated_y = np.interp(all_x_values, experiment_x[experiment][seed], values)
            interpolated_values.append(interpolated_y)

        interpolated_values = np.array(interpolated_values)

        iqm_values = []
        for i in range(interpolated_values.shape[1]):
            sorted_values = np.sort(interpolated_values[:, i])
            middle_values = sorted_values[len(sorted_values)//2 - 2:len(sorted_values)//2 + 3]
            iqm_values.append(np.mean(middle_values))

        iqm_values = np.array(iqm_values)
        sem_values = stats.sem(interpolated_values, axis=0)
        upper_bound = np.minimum(iqm_values + sem_values, 1)
        lower_bound = np.maximum(iqm_values - sem_values, -0.5)

        line, = ax.plot(all_x_values, iqm_values, label=experiment_labels.get(experiment, f'Experiment {experiment}'), color=experiment_colors[experiment], linewidth=3)
        ax.fill_between(all_x_values, lower_bound, upper_bound, color=experiment_colors[experiment], alpha=0.2)

        # Collect handles and labels for the legend
        if idx == 0:
            handles.append(line)
            labels.append(experiment_labels.get(experiment, f'Experiment {experiment}'))
            
    if idx == 0:
        ax.set_xlim(left=3000, right=8000)
        ax.set_title('Unseen 14x14', fontsize=16)
    elif idx == 1:
        ax.set_xlim(left=5000, right=70000)
        ax.set_title('Unseen 21x21', fontsize=16)
    elif idx == 2:
        ax.set_xlim(left=0, right=300000)
        ax.set_title('Ramesh Maze', fontsize=16)

    ax.set_xlabel('Global step', fontsize=16)
    ax.grid(True, linestyle='--', alpha=0.6)  # Add grid lines

axes[0].set_ylabel('Evaluation Episode Return', fontsize=16)

# Create a single legend for the entire figure
# fig.legend(handles, labels, loc='lower right', bbox_to_anchor=(1.1, 1), fontsize=12)

fig.suptitle('Interquartile Mean Episodic Returns of Different Depths of FraCOs', fontsize=20)
plt.legend(handles, labels, loc='lower right', fontsize=18)
plt.tight_layout(rect=[0, 0, 1, 0.95])
# Save the figure as an SVG file

plt.savefig('plotting_data/Experiment2_IQM.svg', format='svg')

plt.show()