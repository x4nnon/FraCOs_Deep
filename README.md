
To get the same results as described on wandb, run the scripts in the start_scripts folder. 

You may not want to do the entire end 2 end (e2e). Previously produced trajectories or FraCOs should be available. 

In order to test this on a new environment you can do the following (these instructions are only for PPO):

1) Make sure the env is a Gymnasium type. If it isn't you may need to do some wrappers etc, see the procgen example

2) Change the make_env() function in the fracos_ppo script so that is has all correct wrappers. At a minimum it must
    have fracos_ppo_wrapper and record_episodes. (see previous for exact namings -- these are applied by default)
    . You may need more wrappers depending on the environment.

3) In the fracos_ppo_agent.py file you need to change the network structure to match the observation and action spaces

4) In the same file, you may need to change the get_value and get_action_and_value functions for specific env 
    changes, for instances images are usually divided by 255 etc.
