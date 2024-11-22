import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import re
import seaborn as sns
from matplotlib.patches import Patch

# Set a colorblind-friendly palette
sns.set_palette("colorblind")

# Define file paths
file_paths = [
    #'plotting_data/Starpilot.csv',
    #'plotting_data/Dodgeball.csv',
    'plotting_data/Climber.csv',
    #'plotting_data/Leaper.csv',
    #'plotting_data/Fruitbot.csv',
    #'plotting_data/Bigfish.csv',
    'plotting_data/Plunder.csv',
    'plotting_data/Ninja.csv',
    #'plotting_data/Coinrun.csv'
]

# Define experiment labels
experiment_labels = {
    (1000, False): "PPG",
    (100, False): "OC-PPO",
    (2, False): "FraCOs",
    (2, True): "FraCOs SSR",
    (0, False): "PPO"
}

# Define a colorblind-friendly palette
colorblind_palette = sns.color_palette("colorblind", 9)

# Assign colors to experiments
experiment_colors = {
    (1000, False): "#a88c7d",  # PPG
    (100, False): "#A7CBF1",   # OC-PPO
    (2, False):"#ef4867",      # FraCOs
    (2, True): "#f4ce3d",      # FraCOs SSR
    (0, False): "#536D66"      # PPO
}

# Define normalization bounds for each game
normalization_bounds = {
    'Climber': (0, 12),
    'Plunder': (0, 15),
    'Ninja': (0, 10),
    #'Leaper': (0, 6),
    #'Starpilot': (0, 35),
    #'Fruitbot': (0, 35),
    #'Coinrun': (0, 10),
    #'Dodgeball': (0, 10),
    #'Bigfish': (0, 25),
    
}

def moving_average(data, window_size):
    """Compute the moving average of a 1D array."""
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def normalize_scores(scores, min_bound, max_bound):
    """Normalize scores using min-max normalization."""
    return (scores - min_bound) / (max_bound - min_bound)

def calculate_iqm(values):
    """Calculate the Interquartile Mean (IQM) of a list of values."""
    sorted_values = np.sort(values)
    lower_quartile = np.percentile(sorted_values, 25)
    upper_quartile = np.percentile(sorted_values, 75)
    middle_values = sorted_values[(sorted_values >= lower_quartile) & (sorted_values <= upper_quartile)]
    return np.mean(middle_values)

def calculate_iqm_and_sem(values):
    """Calculate the Interquartile Mean (IQM) and Standard Error of the Mean (SEM) of a list of values."""
    sorted_values = np.sort(values)
    lower_quartile = np.percentile(sorted_values, 25)
    upper_quartile = np.percentile(sorted_values, 75)
    middle_values = sorted_values[(sorted_values >= lower_quartile) & (sorted_values <= upper_quartile)]
    iqm = np.mean(middle_values)
    sem = stats.sem(middle_values) if len(middle_values) > 1 else 0
    return iqm, sem

# Calculate the number of rows needed
n_cols = 3
n_rows = (len(file_paths) + n_cols - 1) // n_cols  # Ceiling division

# Create a figure with subplots
fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(10, 3 * n_rows))

# Flatten axes array for easy iteration
axes = axes.flatten()

# Collect legend handles and labels
handles, labels = [], []

# Initialize a dictionary to store last values for each game and experiment
last_values_by_game_and_experiment = {
    game: {label: {'IID': [], 'OOD': []} for label in experiment_labels.values()}
    for game in normalization_bounds.keys()
}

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

    # Collect the last normalized values for each game and experiment
    for (experiment, is_load, eval_type), seeds_data in experiment_data.items():
        experiment_label = experiment_labels.get((experiment, is_load), f'Experiment {experiment}')
        for seed, values in seeds_data.items():
            last_value = values[-1]  # Get the last value
            if 'IID' in eval_type:
                last_values_by_game_and_experiment[game_name][experiment_label]['IID'].append(last_value)
            else:
                last_values_by_game_and_experiment[game_name][experiment_label]['OOD'].append(last_value)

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
        line, = ax.plot(all_x_values, iqm_values, label=f"{experiment_labels.get((experiment, is_load), f'Experiment {experiment}')} {'IID' if 'IID' in eval_type else 'OOD'}", color=color, linestyle=linestyle, linewidth=2)
        ax.fill_between(all_x_values, iqm_values - sem_values, iqm_values + sem_values, color=color, alpha=0.2)

        # Collect handles and labels for the legend
        handles.append(line)
        labels.append(f"{experiment_labels.get((experiment, is_load), f'Experiment {experiment}')} {'IID' if 'IID' in eval_type else 'OOD'}")
            
    ax.set_title(game_name, fontsize=10)  # Set individual subplot titles
    ax.set_xlabel('Global step', fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.6)  # Add grid lines
    ax.set_ylabel('Normalized Return', fontsize=10)

#plt.legend(loc='lower right', bbox_to_anchor=(1, 0.5), fontsize=10)
# Hide any unused subplots
for ax in axes[len(file_paths):]:
    ax.set_visible(False)

# Create a single legend for the entire figure, positioned to the right

# Adjust layout to make space for the legend and add gaps between plots
plt.subplots_adjust(hspace=0.4, wspace=0.3)

# Set the suptitle for the entire figure
fig.suptitle('Normalized IQM Episodic Returns', fontsize=12)

plt.tight_layout(rect=[0, 0, 0.85, 1])  # Adjust layout to make space for the legend
# Get the current handles and labels
handles, labels = plt.gca().get_legend_handles_labels()

# Reverse both handles and labels
plt.legend(handles[::-1], labels[::-1], loc='lower right', fontsize=10)

# plt.legend(loc='lower right', fontsize=10)
# Save the figure as an SVG file
plt.savefig('plotting_data/procgen_curves.svg', format='svg', bbox_inches='tight')

# Prepare data for plotting
iid_data = []
ood_data = []
game_labels = []

for game, experiments in last_values_by_game_and_experiment.items():
    game_labels.append(game)
    iid_data.append([experiments[exp]['IID'] for exp in experiment_labels.values()])
    ood_data.append([experiments[exp]['OOD'] for exp in experiment_labels.values()])

# Flatten the data for plotting
iid_data_flat = [item for sublist in iid_data for item in sublist]
ood_data_flat = [item for sublist in ood_data for item in sublist]

# Create a list of colors for each experiment
colors = [experiment_colors[key] for key in experiment_labels.keys()]

# Plot IID data
plt.figure(figsize=(14, 6))
sns.boxplot(data=iid_data_flat, palette=colors)
plt.xticks(ticks=np.arange(len(game_labels)) * len(experiment_labels), labels=game_labels, rotation=45)
plt.title('IID Last Normalized Values')
plt.ylabel('Normalized Return')
plt.xlabel('Game')
plt.legend(handles=[plt.Line2D([0], [0], color=color, lw=4) for color in colors], labels=experiment_labels.values(), loc='upper right')
plt.tight_layout()
plt.show()

# Plot OOD data
plt.figure(figsize=(14, 6))
sns.boxplot(data=ood_data_flat, palette=colors)
plt.xticks(ticks=np.arange(len(game_labels)) * len(experiment_labels), labels=game_labels, rotation=45)
plt.title('OOD Last Normalized Values')
plt.ylabel('Normalized Return')
plt.xlabel('Game')
plt.legend(handles=[plt.Line2D([0], [0], color=color, lw=4) for color in colors], labels=experiment_labels.values(), loc='upper right')
plt.tight_layout()
plt.show()

######################### All bars #################################

# Prepare data for IQM bar charts with SEM
iqm_iid = {game: [] for game in normalization_bounds.keys()}
sem_iid = {game: [] for game in normalization_bounds.keys()}
iqm_ood = {game: [] for game in normalization_bounds.keys()}
sem_ood = {game: [] for game in normalization_bounds.keys()}

for game, experiments in last_values_by_game_and_experiment.items():
    for exp in experiment_labels.values():
        iid_values = experiments[exp]['IID']
        ood_values = experiments[exp]['OOD']
        iqm_iid_value, sem_iid_value = calculate_iqm_and_sem(iid_values)
        iqm_ood_value, sem_ood_value = calculate_iqm_and_sem(ood_values)
        iqm_iid[game].append(iqm_iid_value)
        sem_iid[game].append(sem_iid_value)
        iqm_ood[game].append(iqm_ood_value)
        sem_ood[game].append(sem_ood_value)

# Extract game names from file paths
game_order = [file_path.split('/')[-1].replace('.csv', '') for file_path in file_paths]

# Plot stacked bar charts for IID and OOD
fig, ax = plt.subplots(figsize=(4, 8))

# Plot IID and OOD IQM
for i, game in enumerate(game_order):
    iqm_iid_values = iqm_iid[game]
    sem_iid_values = sem_iid[game]
    iqm_ood_values = iqm_ood[game]
    sem_ood_values = sem_ood[game]
    
    # Plot IID bars
    bar_positions = np.arange(len(experiment_labels)) + i * (len(experiment_labels) + 1)
    ax.barh(
        bar_positions,
        iqm_iid_values,
        xerr=sem_iid_values,
        color=[experiment_colors[key] for key in experiment_labels.keys()],
        label=f'{game} IID' if i == 0 else "",
        capsize=5,
        error_kw=dict(lw=0.5, capsize=3)
    )
    
    # Plot OOD bars on top
    ax.barh(
        bar_positions,
        iqm_ood_values,
        color='none',
        edgecolor='black',
        hatch='//',
        label=f'{game} OOD' if i == 0 else "",
        capsize=5
    )
    
    # Offset OOD error bars slightly
    ax.errorbar(
        iqm_ood_values, 
        bar_positions + 0.2,  # Offset by 0.2
        xerr=sem_ood_values,
        fmt='none',
        ecolor='blue',
        capsize=3,
        lw=0.5
    )

ax.set_xlabel('IQM evaluation return', fontsize=10)
ax.set_title('Environment specific IID and OOD IQM', fontsize=12)
ax.grid(True, linestyle='--', alpha=0.6)

# Set y-ticks and labels
plt.yticks(ticks=np.arange(len(game_order)) * (len(experiment_labels) + 1) + len(experiment_labels) / 2, labels=game_order, fontsize=12)

# Add a legend
handles = [plt.Line2D([0], [0], color=experiment_colors[key], lw=4) for key in experiment_labels.keys()]
handles += [Patch(facecolor='none', edgecolor='black', hatch='//', label='OOD')]
ax.legend(handles=handles, labels=list(experiment_labels.values()) + ['OOD'], loc='lower right', fontsize=12)

plt.tight_layout()
plt.savefig('plotting_data/procgen_all_bars.svg', format='svg', bbox_inches='tight')
plt.show()

######################### Overall bars ################################

# Define the desired order of experiments
ordered_experiments = [
    (2, True),  # FraCOs SSR
    (2, False), # FraCOs
    (1000, False), # PPG
    (100, False), # OC-PPO
    (0, False)  # PPO
]

# Calculate average IQM and SEM across all games for each experiment
average_iqm_iid = []
sem_iid_avg = []
average_iqm_ood = []
sem_ood_avg = []

for key in ordered_experiments:
    exp_label = experiment_labels[key]
    exp_index = list(experiment_labels.values()).index(exp_label)
    
    # Get IQM values for all games
    iqm_iid_values = [iqm_iid[game][exp_index] for game in normalization_bounds.keys()]
    iqm_ood_values = [iqm_ood[game][exp_index] for game in normalization_bounds.keys()]

    # Calculate mean of IQM values
    average_iqm_iid.append(np.mean(iqm_iid_values))
    average_iqm_ood.append(np.mean(iqm_ood_values))
    
    # Calculate SEM of IQM values
    sem_iid_avg.append(stats.sem(iqm_iid_values))
    sem_ood_avg.append(stats.sem(iqm_ood_values))

# Plot stacked bar chart for IID and OOD
plt.figure(figsize=(4, 4))
x = np.arange(len(ordered_experiments))
width = 0.8  # Adjust the width to make bars closer

# Plot IID bars with error bars
plt.bar(x, average_iqm_iid, width, yerr=sem_iid_avg, 
        color=[experiment_colors[key] for key in ordered_experiments], 
        capsize=5, 
        label='IID',
        error_kw=dict(lw=0.5, capsize=3))

# Plot OOD bars without error bars
plt.bar(x, average_iqm_ood, width, 
        color='none', 
        edgecolor='black', 
        hatch='//', 
        capsize=5, 
        label='OOD')

# Add offset OOD error bars separately
plt.errorbar(x + 0.15,  # Offset by 0.15 to the right
            average_iqm_ood,
            yerr=sem_ood_avg,
            fmt='none',
            ecolor='blue',
            capsize=3,
            lw=0.5)

plt.xticks(x, [experiment_labels[key] for key in ordered_experiments], rotation=45, fontsize=10)
plt.title('Average IQM in all environments', fontsize=12)
plt.ylabel('Average IQM evaluation return', fontsize=11)
plt.xlabel('Method', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
#plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig('plotting_data/procgen_overall_bars.svg', format='svg', bbox_inches='tight')
plt.show()