# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import random
import time
from dataclasses import dataclass
from datetime import datetime
import sys

# sys.path.append("/home/x4nno/Documents/PhD/MetaGridEnv/MetaGridEnv")
# sys.path.append("/home/x4nno/Documents/PhD/FRACOs_a")

# # sys.path.append("/app/MetaGridEnv/MetaGridEnv")
# # sys.path.append("/app/FRACOs_v6_ppo_hex_only")
# sys.path.append("/home/x4nno_desktop/Documents/MetaGridEnv/MetaGridEnv")
# sys.path.append("/home/x4nno_desktop/Documents/FRACOs_a")
# sys.path.append("/app")

# Add project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from gym import Wrapper
import gym as gym_old # for procgen 

import ast

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter
import copy
from gym.envs.registration import register 
from procgen import ProcgenEnv
from PIL import Image
from functools import reduce

from matplotlib import pyplot as plt

from utils.sync_vector_env import SyncVectorEnv

from utils.fracos_env_wrappers import fracos_ppo_wrapper, fracos_ppo_fixed_mdp_reset, FlattenObservationWrapper
from fracos_agents.fracos_ppo_agent import FraCOsPPOAgent
from utils.compatibility import EnvCompatibility

from pympler import asizeof
import time 

# needed for atari
from stable_baselines3.common.atari_wrappers import (  # isort:skip
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)


def vis_env_master(envs):
    plt.imshow(envs.envs[0].env_master.domain)

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 0
    """seed of the experiment"""
    torch_deterministic: bool = False
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = True #!!! change to True for running realtime
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "fracos_StarPilot_A_QuickTest"
    """the wandb's project name"""
    wandb_entity: str = "tpcannon"
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    env_id: str = "procgen-starpilot"
    """the id of the environment: MetaGridEnv/metagrid-v0, LunarLander-v2, procgen-coinrun,
    atari:BreakoutNoFrameskip-v4, highway:highway-fast-v0"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 8
    """the number of parallel game environments"""
    num_steps: int = 256
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = False
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.999
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 1
    """the number of mini-batches"""
    update_epochs: int = 2
    """the K epochs to update the policy"""
    norm_adv: bool = True #always true
    """Toggles advantages normalization"""
    clip_coef: float = 0.1
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.001
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""
    report_epoch: int = 81920
    """When to run a seperate epoch run to be reported. Make sure this is a multple of num_envs."""
    anneal_ent: bool = False
    """Toggle entropy coeff annealing"""
    domain_size: int = 14
    """The size of the metagrid domain if using metagrid"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""
    
    # Below are fracos specific
    max_clusters_per_clusterer: int = 20
    """the maximum number of clusters at each hierarchy level"""
    current_depth: int = 0
    """this is the current level of hierarchy we are considering"""
    chain_length: int = 3
    """How long our option chains are"""
    NN_cluster_search: bool = True
    """Should we use NN to predict our clusters? if false will use hdbscan"""
    gen_strength: float = 0.33
    """This should be the strength of generalisation. for NN 0.1 seems good. for hdbscan 0.33"""    
    FraCOs_bias_factor: float = 100
    """How much to multiply the logit by to bias towards choosing the identified fracos"""
    FraCOs_bias_depth_anneal: bool = True
    """If True, then lower depths will have less bias factor than higher depths -- encourages searching higher depths first"""
    max_ep_length: int = 990 # massive as default *** importatnt, for procgen this limits the eval ep lengths.
    """Max episode length"""
    fix_mdp: bool = False
    """whether the mdp should be fixed on reset. useful for generating trajectories."""
    gen_traj: bool = False # MUST CHANGE THIS to FALSE BEFORE RUNNING ELSE WONT GET ANY RESULTS FROM EVALS!
    """ A tag which should be used if we are generating a trajectory, not for testing. """
    top_only: bool = False # not implemented yet
    """ This will cause the agent to only use the top level of abstraction and the primitives."""
    vae: bool = True ## Need to set this to false as a default
    
    ## DT fracos
    finetune_fracos: bool = False
    
    resnet_features: bool = False
    vae_latent_shape: int = 10
    
    debug: bool = False # makesure to change to False before running
    
    #env_specific
    style: str = "grid"
    proc_start: int = 1 # 0 for train. > 50 for test
    start_ood_level: int = 420
    
    proc_num_levels: int = 32 # 50 for train. > for test
    proc_sequential=False
    max_eval_ep_len: int = 1001
    sep_evals: int = 0 # 1 for true, 0 for false
    specific_proc_list_input: str = "(1,2,5,6,7,9,11,12,15,16)"
    specific_proc_list = ast.literal_eval(specific_proc_list_input)
    
    #procgen specific
    easy: int = 1 # 1 = True and 0 = False and 2 = Exploration
    eval_repeats: int = 1
    
    save_network: int = 0
    load_network: int = 0
    
    use_monochrome: int = 0
    
    eval_interval: int = 100000
    
    #eval
    eval_specific_envs: int = 32
    eval_batch_size: int = 32
    
    if debug:
        num_envs=1
        report_epoch = num_steps*num_envs
    
    if max_eval_ep_len == 0:
        max_eval_ep_len = max_ep_length
    

def plot_all_procgen_obs(next_obs, envs):
    try:
        im_d = next_obs.to("cpu")
    except:
        im_d = next_obs
    im_d_orig = np.array(im_d)
    for i in range(len(envs.envs)):
        im_d = im_d_orig[i]
        im_d = im_d/255.0
        plt.imshow(im_d)
        plt.axis("off")
        plt.show()
        
        
def plot_specific_procgen_obs(next_obs, envs, i):
    try:
        im_d = next_obs.to("cpu")
    except:
        im_d = next_obs
    im_d_orig = np.array(im_d)
    im_d = im_d_orig[i]
    im_d = im_d/255.0
    plt.imshow(im_d)
    plt.axis("off")
    plt.show()
        
    
def conduct_evals(agent, writer, global_step_truth, run_name, device, args):
    first_ep_rewards = np.full(args.eval_specific_envs, None, dtype=object)
    first_ep_success = np.full(args.eval_specific_envs, None, dtype=object)
    cum_first_ep_rewards = np.zeros(args.eval_specific_envs)
    rep_summer = 0
    success_summer = 0
    success_list = []
    for rep in range(args.eval_repeats):
        with torch.no_grad():
            ## Get the eval eps.
            # we need to randomise the sl because at the moment we only test on the same level everytime!!!
            sl_counter = args.proc_start
            for i in range(0, args.eval_specific_envs, args.eval_batch_size):
                print(sl_counter, "starting")
                    
                sls = [sl_counter + i for i in range(args.eval_batch_size)]
                print(sls)
    
                test_envs = SyncVectorEnv(
    				[make_env(args.env_id, sl, args.capture_video, run_name, args, sl=sl, nl=1, enforce_mes=True, easy=args.easy) for sl in sls],)
    			
                # test_envs.train = True
                # test_seed = random.randint(1001,2000) #makes sure that the random int for train is below 1000 #handled seperatly
                test_next_obs, _ = test_envs.reset()
                test_next_obs = torch.Tensor(test_next_obs).to(device)
                test_next_obs_np_flat = test_next_obs.reshape(args.eval_batch_size, -1) 
                all_test_rewards = 0
                for ts in range(args.max_eval_ep_len+1):
                    # print(ts)
                    test_action, test_logprob, _, test_value = agent.get_action_and_value(test_next_obs, test_next_obs_np_flat, fracos_bias_factor=args.FraCOs_bias_factor)
                    # test_next_obs, test_reward, test_terminations, test_truncations, test_infos = test_envs.step(test_action.cpu().numpy())
                    test_next_obs, test_reward, test_terminations, test_truncations, test_infos, _ = test_envs.fracos_step_async(test_action.cpu().numpy(), test_next_obs, test_next_obs_np_flat, agent)
                    test_next_obs = torch.Tensor(test_next_obs).to(device)
                    
                    for ve in range(len(test_reward)):
                        cum_first_ep_rewards[ve+(sl_counter-args.proc_start)] += test_reward[ve]
                        if test_terminations[ve] or test_truncations[ve]:
                            if first_ep_rewards[ve+(sl_counter-args.proc_start)] == None:
                                if "procgen" in args.env_id:
                                    first_ep_success[ve+(sl_counter-args.proc_start)] = test_infos["final_info"][ve]["episode"]["r"].item()
                                    first_ep_rewards[ve+(sl_counter-args.proc_start)] = test_infos["final_info"][ve]["episode"]["r"].item()# - 0.01*test_infos["final_info"][ve]["episode"]["l"].item()
                                else:
                                    first_ep_rewards[ve+(sl_counter-args.proc_start)] = cum_first_ep_rewards[ve+(sl_counter-args.proc_start)]
                                
                    if all(val != None for val in first_ep_rewards):
                        break # because we don't want to keep stepping if all complete.
                sl_counter += args.eval_batch_size
            rep_summer += sum(first_ep_rewards)
            success_summer += sum(first_ep_success)
        # for ve in range(len(test_reward)):
        #     cum_first_ep_rewards[ve] += test_reward[ve]
        #     if first_ep_rewards[ve] == 0:
        #         first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                    
        
    writer.add_scalar("charts/avg_IID_eval_ep_rewards", rep_summer/(len(first_ep_rewards)*args.eval_repeats), global_step_truth)
    writer.add_scalar("charts/IID_success_percentage", (success_summer*10)/(len(first_ep_success)*args.eval_repeats), global_step_truth)
    del test_envs
    
    ## OOD
    first_ep_rewards = np.full(args.eval_specific_envs, None, dtype=object)
    first_ep_success = np.full(args.eval_specific_envs, None, dtype=object)
    cum_first_ep_rewards = np.zeros(args.eval_specific_envs)
    rep_summer = 0
    success_summer = 0
    for rep in range(args.eval_repeats):
        with torch.no_grad():
            ## Get the eval eps.
            # we need to randomise the sl because at the moment we only test on the same level everytime!!!
            sl_counter = args.start_ood_level
            for i in range(0, args.eval_specific_envs, args.eval_batch_size):
                print(sl_counter, "starting")
                    
                sls = [sl_counter + i for i in range(args.eval_batch_size)]
                print(sls)
                test_envs = SyncVectorEnv(
    				[make_env(args.env_id, sl, args.capture_video, run_name, args, sl=sl, nl=1, enforce_mes=True, easy=args.easy) for sl in sls],)
    			
                # test_envs.train = True
                # test_seed = random.randint(1001,2000) #makes sure that the random int for train is below 1000 #handled seperatly
                test_next_obs, _ = test_envs.reset()
                test_next_obs = torch.Tensor(test_next_obs).to(device)
                test_next_obs_np_flat = test_next_obs.reshape(args.eval_batch_size, -1) 
                all_test_rewards = 0
                for ts in range(args.max_eval_ep_len+1):
                    # print(ts)
                    test_action, test_logprob, _, test_value = agent.get_action_and_value(test_next_obs, test_next_obs_np_flat, fracos_bias_factor=args.FraCOs_bias_factor)
                    test_next_obs, test_reward, test_terminations, test_truncations, test_infos, _ = test_envs.fracos_step_async(test_action.cpu().numpy(), test_next_obs, test_next_obs_np_flat, agent)
                    test_next_obs = torch.Tensor(test_next_obs).to(device)
                    
                    for ve in range(len(test_reward)):
                        cum_first_ep_rewards[ve+(sl_counter-args.start_ood_level)] += test_reward[ve]
                        if test_terminations[ve] or test_truncations[ve]:
                            if first_ep_rewards[ve+(sl_counter-args.start_ood_level)] == None:
                                if "procgen" in args.env_id:
                                    first_ep_success[ve+(sl_counter-args.start_ood_level)] = test_infos["final_info"][ve]["episode"]["r"].item()
                                    first_ep_rewards[ve+(sl_counter-args.start_ood_level)] = test_infos["final_info"][ve]["episode"]["r"].item()# - 0.01*test_infos["final_info"][ve]["episode"]["l"].item()
                                else:
                                    first_ep_rewards[ve+(sl_counter-args.args.start_ood_level)] = cum_first_ep_rewards[ve+(sl_counter-args.start_ood_level)]
                                
                    if all(val != None for val in first_ep_rewards):
                        break # because we don't want to keep stepping if all complete.
                sl_counter += args.eval_batch_size
            rep_summer += sum(first_ep_rewards)
            success_summer += sum(first_ep_success)
        # for ve in range(len(test_reward)):
        #     cum_first_ep_rewards[ve] += test_reward[ve]
        #     if first_ep_rewards[ve] == 0:
        #         first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                    
        
    writer.add_scalar("charts/avg_OOD_eval_ep_rewards", rep_summer/(len(first_ep_rewards)*args.eval_repeats), global_step_truth)
    writer.add_scalar("charts/OOD_success_percentage", (success_summer*10)/(len(first_ep_success)*args.eval_repeats), global_step_truth)
    del test_envs


def make_env(env_id, idx, capture_video, run_name, args, sl=1, nl=10, enforce_mes=False, easy=True, seed=0):
    def thunk():
        
        if args.specific_proc_list:
            sl_in = random.choice(args.specific_proc_list)
            # print(sl_in)
            nl_in=1
        else: # these need to change later -- why are errors happening with sl and nl
            sl_in = sl
            nl_in= nl
        
        if "procgen" in args.env_id: # need to create a specific method for making these vecenvs
            # The max ep length is handled in the fracos wrapper - the envcompatibility will give warnings about 
            # early reset being ignored, but it does get truncated by the fracos_wrapper. So you can ignore these warnings.
            # print(sl_in)
            if easy:
                # print(sl_in)
                if args.use_monochrome:
                    env = gym_old.make(args.env_id, num_levels=nl_in, start_level=sl_in, distribution_mode="easy", use_backgrounds=False, restrict_themes=True, use_monochrome_assets=True, use_sequential_levels=args.proc_sequential, rand_seed=int(seed)) # change this will only do one env
                else:
                    env = gym_old.make(args.env_id, num_levels=nl_in, start_level=sl_in, distribution_mode="easy", use_backgrounds=False, restrict_themes=True, use_monochrome_assets=False, use_sequential_levels=args.proc_sequential, rand_seed=int(seed)) # change this will only do one env
            else:
                # print(sl_in)
                if args.use_monochrome:
                    env = gym_old.make(args.env_id, num_levels=nl_in, start_level=sl_in, distribution_mode="hard", use_backgrounds=False, restrict_themes=True, use_monochrome_assets=True, use_sequential_levels=args.proc_sequential, rand_seed=int(seed)) # change this will only do one env
                else:
                    env = gym_old.make(args.env_id, num_levels=nl_in, start_level=sl_in, distribution_mode="hard", use_backgrounds=False, restrict_themes=True, use_monochrome_assets=False, use_sequential_levels=args.proc_sequential, rand_seed=int(seed)) # change this will only do one env
            
            env.observation_space = gym.spaces.Box(0,255,(64,64,3), "int")
            env.action_space = gym.spaces.Discrete(env.action_space.n)
            
            # env.action_space
            #envs = gym_old.wrappers.TransformObservation(envs, lambda obs: obs["rgb"])
            
            env = EnvCompatibility(env)
            env = gym.wrappers.RecordEpisodeStatistics(env)
            env = fracos_ppo_wrapper(env, args.max_ep_length)
            env = gym_old.wrappers.NormalizeReward(env, gamma=args.gamma)
            env = gym_old.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
            
            ## Needs a wrapper to turn to from gym.spaces to gymnasium.spaces for both obs and action?
            
        elif "atari" in env_id:
            env_in_id = env_id.split(":")[-1] # because we only want the name but to distinguish we need the atari:breakout etc
            env = gym.make(env_in_id)
            env = gym.wrappers.RecordEpisodeStatistics(env)
            # env = gym.wrappers.RecordEpisodeStatistics(env)
            # if capture_video:
            #     if idx == 0:
            #         env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
            env = NoopResetEnv(env, noop_max=30)
            env = MaxAndSkipEnv(env, skip=4)
            env = EpisodicLifeEnv(env)
            if "FIRE" in env.unwrapped.get_action_meanings():
                env = FireResetEnv(env)
            env = ClipRewardEnv(env)
            env = gym.wrappers.ResizeObservation(env, (84, 84))
            env = gym.wrappers.GrayScaleObservation(env)
            env = gym.wrappers.FrameStack(env, 4)
            
        
        else:
            env = gym.make(env_id, max_episode_steps=args.max_ep_length)
            env = gym.wrappers.RecordEpisodeStatistics(env)
            env = fracos_ppo_wrapper(env, args.max_ep_length)
        

        return env

    return thunk


def fracos_ppo(args):    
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
        [make_env(args.env_id, i, args.capture_video, run_name, args, sl=args.proc_start, nl=args.proc_num_levels, easy=args.easy) for i in range(args.num_envs)],
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"
    

    agent = FraCOsPPOAgent(envs, args=args, top_only=args.top_only).to(device)
    
    if args.load_network:
        agent.ProcGenModel.load_network_only(f"fracos_clusters/{args.env_id}/a/{args.current_depth-1}/policy.pth")
    
        
    all_params = [
        {'params': agent.network.parameters()},  # Parameters of the network
        {'params': agent.actor.parameters()},    # Parameters of the actor
        {'params': agent.critic.parameters()}    # Parameters of the critic
    ]
    
    

    
    optimizer = optim.Adam(all_params, lr=args.learning_rate, eps=1e-5)
    all_params_flat = [param for group in optimizer.param_groups for param in group['params']]

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    if "highway" in args.env_id:
        obs_np_flat = np.zeros((args.num_steps, args.num_envs, reduce(lambda x, y: x * y, envs.single_observation_space.shape)), dtype=np.float32) # dsc speed up
    else:
        obs_np_flat = np.zeros((args.num_steps, args.num_envs, reduce(lambda x, y: x * y, envs.single_observation_space.shape)), dtype=np.int64) # dsc speed up
    
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    
    if args.current_depth > 0:
        prim_actions = torch.zeros((args.chain_length*args.current_depth*args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
        prim_logprobs = torch.zeros((args.chain_length*args.current_depth*args.num_steps, args.num_envs)).to(device)
        prim_rewards = torch.zeros((args.chain_length*args.current_depth*args.num_steps, args.num_envs)).to(device)
        prim_dones = torch.zeros((args.chain_length*args.current_depth*args.num_steps, args.num_envs)).to(device)
        prim_values = torch.zeros((args.chain_length*args.current_depth*args.num_steps, args.num_envs)).to(device)
    
        agent.prim_buffers = [prim_actions, prim_logprobs, prim_rewards, prim_dones, prim_values]
    else:
        agent.prim_buffers = None
    
    global_decisions = 0 
    global_step_truth = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs_np_flat = next_obs.reshape(args.num_envs, -1) # dsc speed up
    next_obs = torch.Tensor(next_obs).to(device)
    # change back
    next_done = torch.zeros(args.num_envs).to(device)

    epoch_res_count = 0
    cum_training_rewards = np.zeros(args.num_envs)
    epoch_step_tracker = 0
    
    # initial results before learning:
    
    if (not args.debug) and (not args.gen_traj):
        epoch_step_tracker = 0
        
        conduct_evals(agent, writer, global_step_truth, run_name, device, args)
        epoch_res_count += 1
    
    # start the learning
    
    for iteration in range(1, args.num_iterations + 1):
        
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (global_step_truth / args.total_timesteps)
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow
        if args.anneal_ent:
            frac = 1.0 - (global_step_truth / args.total_timesteps)
            ent_coef_now = frac * args.ent_coef
        else:
            ent_coef_now = args.ent_coef
            
        for step in range(0, args.num_steps):
            
            # if args.debug:
            #     print(asizeof.asized(agent, detail=1).format())
            #     print(asizeof.asized(envs, detail=1).format())
            #     print("---------")
            
            obs[step] = next_obs
            obs_np_flat[step] = next_obs_np_flat # dsc speed up

            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                # b4 = time.time()
                action, logprob, _, value = agent.get_action_and_value(next_obs, next_obs_np_flat, fracos_bias_factor=args.FraCOs_bias_factor)
                # after = time.time()
                # print(after-b4)
                values[step] = value.flatten()
            actions[step] = action

            logprobs[step] = logprob

            if ((args.debug) and ("metagrid" in args.env_id)):
                # plt.imshow(np.array(next_obs.cpu())[0][:49].reshape(7,7), cmap='Reds')
                # plt.title(action.item())
                # plt.show()
                plt.imshow(envs.envs[0].env_master.domain)
                plt.title(action.item())
                plt.show()
                
                
            if (args.debug) & ("procgen" in args.env_id):
                try:
                    im_d = next_obs.to("cpu")
                except:
                    im_d = next_obs
                im_d = np.array(im_d)
                im_d = im_d[0]
                im_d = im_d/255.0
                plt.imshow(im_d)
                plt.axis("off")
                plt.title(f"step {global_step_truth} action is {action}")
                plt.show()
                
            
            next_obs, reward, terminations, truncations, infos, total_steps_taken = envs.fracos_step_async(action.cpu().numpy(), next_obs, next_obs_np_flat, agent)
            
            next_done = np.logical_or(terminations, truncations)
            
            global_step_truth += sum(total_steps_taken)
            epoch_step_tracker += sum(total_steps_taken)
            
            cum_training_rewards += reward            
            
            global_decisions += args.num_envs
            
            # next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs_np_flat = next_obs.reshape(args.num_envs, -1) # dsc speed up
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)
            # next_done = torch.Tensor(next_done).to(device)
            # change back
            
            if "final_info" in infos:
                ref=0
                for info in infos["final_info"]:
                    if info and ("episode" in info):
                        print(f"global_step={global_step_truth}, ep_r={info['episode']['r']}, ep_l={info['episode']['l']}")
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step_truth)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step_truth)
                        # plot_specific_procgen_obs(next_obs, envs, ref)
                    ref += 1
            
            # where we get our epoch results from and we take the first ep as evals
            
            if (global_decisions == args.report_epoch*epoch_res_count) and (not args.gen_traj):
                # without running complete new trials
                all_test_rewards = sum(cum_training_rewards)
                average_all_test_rewards = all_test_rewards/epoch_step_tracker
                writer.add_scalar("charts/epoch_returns", all_test_rewards, global_step_truth)
                writer.add_scalar("charts/average_return_per_epoch_step", average_all_test_rewards, global_step_truth)
                
                cum_training_rewards = np.zeros(args.num_envs)
                epoch_step_tracker = 0
                
                conduct_evals(agent, writer, global_step_truth, run_name, device, args)
                epoch_res_count += 1
            
        b4 = time.time() # remove
        # bootstrap value if not done
        with torch.no_grad():
            if not torch.is_tensor(next_obs):
                next_obs = torch.tensor(next_obs).to(device)
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                
                # reward adjust (should be a wrapper but results gathered using this)
                adjusted_rewards = rewards[t]
                if "MetaGrid" in args.env_id:
                    for i in range(len(adjusted_rewards)):
                        if -0.001 > adjusted_rewards[i] > -0.1:
                            adjusted_rewards[i] = -0.001
                
                delta = adjusted_rewards + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values
        

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_obs_np_flat = obs_np_flat.reshape((-1,) + (reduce(lambda x, y: x * y, envs.single_observation_space.shape),))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_obs_np_flat[mb_inds], action=b_actions.long()[mb_inds],
                                                                              fracos_bias_factor=args.FraCOs_bias_factor, ignore_print=True,
                                                                              in_update=True)
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef_now * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(all_params_flat, args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_decisions)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_decisions)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_decisions)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_decisions)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_decisions)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_decisions)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_decisions)
        writer.add_scalar("losses/explained_variance", explained_var, global_decisions)
        print("SPS:", int(global_step_truth / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step_truth / (time.time() - start_time)), global_step_truth)
        writer.add_scalar("charts/decisions", global_decisions, global_step_truth)

        after = time.time()
        print("Time taken: ", after-b4)
        
        # This is now here, so is only removed after doing the update.
        if ("procgen" in args.env_id) or ("atari" in args.env_id): # because of conv hiddens
            agent.discrete_search_cache={} # the values are too big and rinsing memory too fast

        if (global_step_truth >= args.total_timesteps):
            if not args.gen_traj:
                # without running complete new trials
                all_test_rewards = sum(cum_training_rewards)
                average_all_test_rewards = all_test_rewards/epoch_step_tracker
                writer.add_scalar("charts/epoch_returns", all_test_rewards, global_step_truth)
                writer.add_scalar("charts/average_return_per_epoch_step", average_all_test_rewards, global_step_truth)
                
                cum_training_rewards = np.zeros(args.num_envs)
                epoch_step_tracker = 0
                
                conduct_evals(agent, writer, global_step_truth, run_name, device, args)
            epoch_res_count += 1
            break
        
    envs.close()
    writer.close()
    
    if args.save_network:
        os.makedirs(f"fracos_clusters/{args.env_id}/a/{args.current_depth}", exist_ok=True)
        agent.ProcGenModel.save_model(f"fracos_clusters/{args.env_id}/a/{args.current_depth}/policy.pth")
    
    return agent

if __name__ == "__main__":
    args = tyro.cli(Args)
    args.specific_proc_list = None
    args.report_epoch = args.num_steps*args.num_envs*20
    # args.debug=True
    
    
    fracos_ppo(args)
