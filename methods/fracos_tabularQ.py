import os
import random
import time
from dataclasses import dataclass
from datetime import datetime
import sys

sys.path.append("/home/x4nno/Documents/PhD/MetaGridEnv/MetaGridEnv")
sys.path.append("/home/x4nno/Documents/PhD/FRACOs_a")

sys.path.append("/home/x4nno_desktop/Documents/MetaGridEnv/MetaGridEnv")
sys.path.append("/home/x4nno_desktop/Documents/FRACOs_a")

from gym import Wrapper

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter
import copy
from gym.envs.registration import register 

register( id="MetaGridEnv/metagrid-v0",
          entry_point="metagrid_gymnasium_wrapper:MetaGridEnv")

from utils.sync_vector_env import SyncVectorEnv
from utils.fracos_env_wrappers import fracos_tabularQ_wrapper
from fracos_agents.fracos_tabularQ_agent import FraCOsTabularQAgent
    
@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 2
    """seed of the experiment"""
    torch_deterministic: bool = False
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = True #!!! change
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "tabular_meta_temp"
    """the wandb's project name"""
    wandb_entity: str = "tpcannon"
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    env_id: str = "MetaGridEnv/metagrid-v0"
    """the id of the environment"""
    total_timesteps: int = 10000
    """total timesteps of the experiments"""
    num_envs: int = 1
    """the number of parallel game environments"""
    num_steps: int = 64
    """the number of steps to run in each environment before we check test"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    num_minibatches: int = 1
    """the number of mini-batches"""
    update_epochs: int = 16
    """the K epochs to update the policy"""
    report_epoch: int = num_steps*num_envs
    """When to run a seperate epoch run to be reported. Make sure this is a multple of num_envs."""
    domain_size: int = 14
    """The size of the metagrid domain"""
    eps: float = 0.1
    """Amount of exploration"""
    alpha: float = 0.1
    """Learning rate"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""
    
    # Below are fracos specific
    max_clusters_per_clusterer: int = 5
    """the maximum number of clusters at each hierarchy level"""
    current_depth: int = 0
    """this is the current level of hierarchy we are considering"""
    chain_length: int = 2
    """How long our option chains are"""
    NN_cluster_search: bool = True
    """Should we use NN to predict our clusters? if false will use hdbscan"""
    gen_strength: float = 0.1
    """This should be the strength of generalisation. for NN 0.1 seems good. for hdbscan 0.33"""    
    FraCOs_bias_factor: float = 10.0
    """How much to multiply the logit by to bias towards choosing the identified fracos"""
    FraCOs_bias_depth_anneal: bool = True
    """If True, then lower depths will have less bias factor than higher depths -- encourages searching higher depths first"""
    max_ep_length: int = 1000
    
    debug: bool = False
    style: str = "Josh_grid"
    """ This changes the type of gridworld which is made can be 'grid' 'Four_rooms' 'Josh_grid' """
    fix_mdp: str = True
    top_only: str = False
    
    vae: bool = False
    
    reserve_set: tuple = ([10,10],[10,8],[10,2],[2,10],[8,10],[7,7],[9,9],[8,8],[10,4],[4,10])
    toggle_reserve_set: int = 0 # 1 for true (do not allow these reward locations) and 0 for specifically in
    
def find_goal_location(array):
    loc = np.where(array == 3)
    try:
        return [loc[0][0], loc[1][0]]
    except:
        return None

def make_env(env_id, idx, capture_video, run_name, max_ep_length, args):
    def thunk():
        
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            if "MetaGrid" in args.env_id:
                rng = random.Random()
                rng.seed(args.seed)
                if args.toggle_reserve_set == 1:
                    while True:
                        seed_in = random.randint(1,1000)
                        env = gym.make(env_id, fix_mdp=args.fix_mdp, seed=seed_in, domain_size = [args.domain_size, args.domain_size], style=args.style)
                        # print(find_goal_location(env.env_master.domain))
                        if find_goal_location(env.env_master.domain) not in args.reserve_set:
                            break
                else:
                    while True:
                        seed_in = rng.randint(1,1000)
                        print(seed_in)
                        env = gym.make(env_id, fix_mdp=args.fix_mdp, seed=seed_in, domain_size = [args.domain_size, args.domain_size], style=args.style)
                        # env.reset(seed=seed_in) # maybe change -- check tomorrow.
                        print(find_goal_location(env.env_master.domain))
                        # print(args.reserve_set)
                        if find_goal_location(env.env_master.domain) in args.reserve_set:
                            print("found")
                            break
            else:
                env = gym.make(env_id, fix_mdp=args.fix_mdp, seed=args.seed, domain_size = [args.domain_size, args.domain_size], style=args.style) 
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = fracos_tabularQ_wrapper(env, max_ep_length)
        return env

    return thunk


def fracos_tabularQ(args, track_evals=True):
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{args.current_depth}__{args.FraCOs_bias_factor}__{datetime.now()}"
    if args.track and not args.debug:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
        
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name, args.max_ep_length, args) for i in range(args.num_envs)],
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    agent = FraCOsTabularQAgent(envs, args=args).to(device)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    
    global_decisions = 0 
    global_step_truth = 0
    start_time = time.time()
    
    next_obs, _ = envs.reset(seed=args.seed) 
    
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    epoch = 0
    cum_training_rewards = np.zeros(args.num_envs)
    epoch_step_tracker = 0
    for iteration in range(1, args.num_iterations + 1):
            
        for step in range(0, args.num_steps):
            
            obs[step] = next_obs

            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, agent.Q, max_qs = agent.get_action(next_obs, envs, fracos_bias_factor=args.FraCOs_bias_factor)
            actions[step] = action

            next_obs, reward, terminations, truncations, infos, total_steps_taken = envs.fracos_step_async(action.cpu().numpy(), next_obs, next_obs, agent)
            #reward = sum(reward) # because we recently changed to a list.
            
            global_step_truth += sum(total_steps_taken)
            epoch_step_tracker += sum(total_steps_taken)
            
            cum_training_rewards += reward            
            
            global_decisions += args.num_envs 
            
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        if track_evals:
                            print(f"global_step={global_step_truth}, episodic_return={info['episode']['r']}")
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step_truth)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step_truth)
            
            # where we get our epoch results from and we take the first ep as evals
            
            if (global_decisions % args.report_epoch == 0) and track_evals:
                # without running complete new trials
                all_test_rewards = sum(cum_training_rewards)
                average_all_test_rewards = all_test_rewards/epoch_step_tracker
                writer.add_scalar("charts/epoch_returns", all_test_rewards, global_step_truth)
                writer.add_scalar("charts/average_return_per_epoch_step", average_all_test_rewards, global_step_truth)
                
                cum_training_rewards = np.zeros(args.num_envs)
                epoch_step_tracker = 0
                
                first_ep_rewards = np.zeros(args.num_envs)
                cum_first_ep_rewards = np.zeros(args.num_envs)
                with torch.no_grad():
                    
                    ## Get the eval eps.
                    test_envs = copy.deepcopy(envs)
                    test_agent = copy.deepcopy(agent)
                    test_envs.train = True
                    # test_seed = random.randint(1001,2000) #makes sure that the random int for train is below 1000 #handled seperatly
                    test_next_obs, _ = test_envs.reset() 
                    test_next_obs = torch.Tensor(test_next_obs).to(device)
                    all_test_rewards = 0
                    for ts in range(args.max_ep_length+1):
                        test_action, test_agent.Q, test_max_qs = test_agent.get_action(test_next_obs, test_envs, 
                                                                                       fracos_bias_factor=args.FraCOs_bias_factor, 
                                                                                       evalu=True)
                        test_next_obs, test_reward, test_terminations, test_truncations, test_infos, total_steps_taken = test_envs.fracos_step_async(test_action.cpu().numpy(), test_next_obs, test_next_obs, agent)
                        test_next_obs = torch.Tensor(test_next_obs).to(device)
                        
                        for ve in range(len(test_reward)):
                            cum_first_ep_rewards[ve] += test_reward[ve]
                            if test_terminations[ve] or test_truncations[ve] or (total_steps_taken[ve] > args.max_ep_length):
                                if first_ep_rewards[ve] == 0:
                                    first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                                    
                        if all(val != 0 for val in first_ep_rewards):
                            break # because we don't want to keep stepping if all complete.
                        
                    # for ve in range(len(test_reward)):
                    #     cum_first_ep_rewards[ve] += test_reward[ve]
                    #     if first_ep_rewards[ve] == 0:
                    #         first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                                
                    
                    writer.add_scalar("charts/avg_eval_ep_rewards", sum(first_ep_rewards)/len(first_ep_rewards), global_step_truth)
                epoch += 1
            
        

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if track_evals:
            print("SPS:", int(global_step_truth / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step_truth / (time.time() - start_time)), global_step_truth)
        writer.add_scalar("charts/decisions", global_decisions, global_step_truth)

        if global_step_truth >= args.total_timesteps:
            break
        
    envs.close()
    writer.close()
    
    return agent

if __name__ == "__main__":
    args = tyro.cli(Args)
    fracos_tabularQ(args)
