# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import random
import time
from dataclasses import dataclass
from datetime import datetime
import sys

sys.path.append("/home/x4nno/Documents/PhD/MetaGridEnv/MetaGridEnv")
sys.path.append("/home/x4nno/Documents/PhD/FRACOs_a")

# sys.path.append("/app/MetaGridEnv/MetaGridEnv")
# sys.path.append("/app/FRACOs_v6_ppo_hex_only")
sys.path.append("/home/x4nno_desktop/Documents/MetaGridEnv/MetaGridEnv")
sys.path.append("/home/x4nno_desktop/Documents/FRACOs_a")
sys.path.append("/app")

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
from torch import distributions as td

from utils.fracos_env_wrappers import fracos_ppo_wrapper, fracos_ppo_fixed_mdp_reset, FlattenObservationWrapper
from utils.compatibility import EnvCompatibility
from torch.distributions.categorical import Categorical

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
    ent_coef: float = 0.01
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

    # PPG specific arguments
    adv_norm_fullbatch: bool = True
    """Toggle full batch advantage normalization as used in PPG code"""
    n_iteration: int = 32
    """N_pi: the number of policy update in the policy phase """
    e_policy: int = 1
    """E_pi: the number of policy update in the policy phase """
    v_value: int = 1
    """E_V: the number of policy update in the policy phase """
    e_auxiliary: int = 6
    """E_aux:the K epochs to update the policy"""
    beta_clone: float = 1.0
    """the behavior cloning coefficient"""
    num_aux_rollouts: int = 4
    """the number of mini batch in the auxiliary phase"""
    n_aux_grad_accum: int = 1
    """the number of gradient accumulation in mini batch"""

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
    

def layer_init_normed(layer, norm_dim, scale=1.0):
    with torch.no_grad():
        layer.weight.data *= scale / layer.weight.norm(dim=norm_dim, p=2, keepdim=True)
        layer.bias *= 0
    return layer


def flatten01(arr):
    return arr.reshape((-1, *arr.shape[2:]))


def unflatten01(arr, targetshape):
    return arr.reshape((*targetshape, *arr.shape[1:]))


def flatten_unflatten_test():
    a = torch.rand(400, 30, 100, 100, 5)
    b = flatten01(a)
    c = unflatten01(b, a.shape[:2])
    assert torch.equal(a, c)


# taken from https://github.com/AIcrowd/neurips2020-procgen-starter-kit/blob/142d09586d2272a17f44481a115c4bd817cf6a94/models/impala_cnn_torch.py
class ResidualBlock(nn.Module):
    def __init__(self, channels, scale):
        super().__init__()
        # scale = (1/3**0.5 * 1/2**0.5)**0.5 # For default IMPALA CNN this is the final scale value in the PPG code
        scale = np.sqrt(scale)
        conv0 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv0 = layer_init_normed(conv0, norm_dim=(1, 2, 3), scale=scale)
        conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv1 = layer_init_normed(conv1, norm_dim=(1, 2, 3), scale=scale)

    def forward(self, x):
        inputs = x
        x = nn.functional.relu(x)
        x = self.conv0(x)
        x = nn.functional.relu(x)
        x = self.conv1(x)
        return x + inputs


class ConvSequence(nn.Module):
    def __init__(self, input_shape, out_channels, scale):
        super().__init__()
        self._input_shape = input_shape
        self._out_channels = out_channels
        conv = nn.Conv2d(in_channels=self._input_shape[0], out_channels=self._out_channels, kernel_size=3, padding=1)
        self.conv = layer_init_normed(conv, norm_dim=(1, 2, 3), scale=1.0)
        nblocks = 2  # Set to the number of residual blocks
        scale = scale / np.sqrt(nblocks)
        self.res_block0 = ResidualBlock(self._out_channels, scale=scale)
        self.res_block1 = ResidualBlock(self._out_channels, scale=scale)

    def forward(self, x):
        x = self.conv(x)
        x = nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.res_block0(x)
        x = self.res_block1(x)
        assert x.shape[1:] == self.get_output_shape()
        return x

    def get_output_shape(self):
        _c, h, w = self._input_shape
        return (self._out_channels, (h + 1) // 2, (w + 1) // 2)

class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        h, w, c = envs.single_observation_space.shape
        shape = (c, h, w)
        conv_seqs = []
        chans = [16, 32, 32]
        scale = 1 / np.sqrt(len(chans))  # Not fully sure about the logic behind this but its used in PPG code
        for out_channels in chans:
            conv_seq = ConvSequence(shape, out_channels, scale=scale)
            shape = conv_seq.get_output_shape()
            conv_seqs.append(conv_seq)

        encodertop = nn.Linear(in_features=shape[0] * shape[1] * shape[2], out_features=256)
        encodertop = layer_init_normed(encodertop, norm_dim=1, scale=1.4)
        conv_seqs += [
            nn.Flatten(),
            nn.ReLU(),
            encodertop,
            nn.ReLU(),
        ]
        self.network = nn.Sequential(*conv_seqs)
        self.actor = layer_init_normed(nn.Linear(256, envs.single_action_space.n), norm_dim=1, scale=0.1)
        self.critic = layer_init_normed(nn.Linear(256, 1), norm_dim=1, scale=0.1)
        self.aux_critic = layer_init_normed(nn.Linear(256, 1), norm_dim=1, scale=0.1)

    def get_action_and_value(self, x, action=None):
        hidden = self.network(x.permute((0, 3, 1, 2)) / 255.0)  # "bhwc" -> "bchw"
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden.detach())

    def get_value(self, x):
        return self.critic(self.network(x.permute((0, 3, 1, 2)) / 255.0))  # "bhwc" -> "bchw"

    # PPG logic:
    def get_pi_value_and_aux_value(self, x):
        hidden = self.network(x.permute((0, 3, 1, 2)) / 255.0)
        return Categorical(logits=self.actor(hidden)), self.critic(hidden.detach()), self.aux_critic(hidden)

    def get_pi(self, x):
        return Categorical(logits=self.actor(self.network(x.permute((0, 3, 1, 2)) / 255.0)))
    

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
                    test_action, test_logprob, _, test_value = agent.get_action_and_value(test_next_obs)
                    # test_next_obs, test_reward, test_terminations, test_truncations, test_infos = test_envs.step(test_action.cpu().numpy())
                    test_next_obs, test_reward, test_terminations, test_truncations, test_infos = test_envs.step(test_action.cpu().numpy())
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
                    test_action, test_logprob, _, test_value = agent.get_action_and_value(test_next_obs)
                    test_next_obs, test_reward, test_terminations, test_truncations, test_infos = test_envs.step(test_action.cpu().numpy())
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


def fracos_ppg(args):    
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    args.num_phases = int(args.num_iterations // args.n_iteration)
    args.aux_batch_rollouts = int(args.num_envs * args.n_iteration)
    assert args.v_value == 1, "Multiple value epoch (v_value != 1) is not supported yet"
    run_name = f"PPG_{args.env_id}__{args.exp_name}__{args.seed}__{args.current_depth}__{args.FraCOs_bias_factor}__{datetime.now()}"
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
    

    agent = Agent(envs).to(device)
    
    
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-8)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    aux_obs = torch.zeros(
        (args.num_steps, args.aux_batch_rollouts) + envs.single_observation_space.shape, dtype=torch.uint8
    )  # Saves lot system RAM
    aux_returns = torch.zeros((args.num_steps, args.aux_batch_rollouts))

    global_step = 0
    epoch_res_count = 0
    if (not args.debug) and (not args.gen_traj):
        epoch_step_tracker = 0
        
        conduct_evals(agent, writer, global_step, run_name, device, args)
        epoch_res_count += 1

    # TRY NOT TO MODIFY: start the game
    
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)

    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    for phase in range(1, args.num_phases + 1):

        # POLICY PHASE
        for update in range(1, args.n_iteration + 1):
            # Annealing the rate if instructed to do so.
            if args.anneal_lr:
                frac = 1.0 - (update - 1.0) / args.num_iterations
                lrnow = frac * args.learning_rate
                optimizer.param_groups[0]["lr"] = lrnow

            for step in range(0, args.num_steps):
                global_step += 1 * args.num_envs
                obs[step] = next_obs
                dones[step] = next_done

                # ALGO LOGIC: action logic
                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs)
                    values[step] = value.flatten()
                actions[step] = action
                logprobs[step] = logprob

                # TRY NOT TO MODIFY: execute the game and log data.
                next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
                done = np.logical_or(terminations, truncations)
                rewards[step] = torch.tensor(reward).to(device).view(-1)
                next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done).to(device)

                if "final_info" in infos:
                    ref=0
                    for info in infos["final_info"]:
                        if info and ("episode" in info):
                            print(f"global_step={global_step}, ep_r={info['episode']['r']}, ep_l={info['episode']['l']}")
                            writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                            writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                            # plot_specific_procgen_obs(next_obs, envs, ref)
                        ref += 1

                if (global_step == args.report_epoch*epoch_res_count) and (not args.gen_traj):
                    # without running complete new trials
                    all_test_rewards = sum(cum_training_rewards)
                    average_all_test_rewards = all_test_rewards/epoch_step_tracker
                    writer.add_scalar("charts/epoch_returns", all_test_rewards, global_step)
                    writer.add_scalar("charts/average_return_per_epoch_step", average_all_test_rewards, global_step)
                    
                    cum_training_rewards = np.zeros(args.num_envs)
                    epoch_step_tracker = 0
                    
                    conduct_evals(agent, writer, global_step, run_name, device, args)
                    epoch_res_count += 1

            # bootstrap value if not done
            with torch.no_grad():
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
                    delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                    advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values

            # flatten the batch
            b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
            b_logprobs = logprobs.reshape(-1)
            b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values.reshape(-1)

            # PPG code does full batch advantage normalization
            if args.adv_norm_fullbatch:
                b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

            # Optimizing the policy and value network
            b_inds = np.arange(args.batch_size)
            clipfracs = []
            for epoch in range(args.e_policy):
                np.random.shuffle(b_inds)
                for start in range(0, args.batch_size, args.minibatch_size):
                    end = start + args.minibatch_size
                    mb_inds = b_inds[start:end]

                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        # calculate approx_kl http://joschu.net/blog/kl-approx.html
                        old_approx_kl = (-logratio).mean()
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                    mb_advantages = b_advantages[mb_inds]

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
                    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()

                if args.target_kl is not None and approx_kl > args.target_kl:
                    break

            y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

            # TRY NOT TO MODIFY: record rewards for plotting purposes
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
            writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
            writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
            writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
            writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
            writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
            writer.add_scalar("losses/explained_variance", explained_var, global_step)
            print("SPS:", int(global_step / (time.time() - start_time)))
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

            # PPG Storage - Rollouts are saved without flattening for sampling full rollouts later:
            storage_slice = slice(args.num_envs * (update - 1), args.num_envs * update)
            aux_obs[:, storage_slice] = obs.cpu().clone().to(torch.uint8)
            aux_returns[:, storage_slice] = returns.cpu().clone()

        # AUXILIARY PHASE
        aux_inds = np.arange(args.aux_batch_rollouts)

        # Build the old policy on the aux buffer before distilling to the network
        aux_pi = torch.zeros((args.num_steps, args.aux_batch_rollouts, envs.single_action_space.n))
        for i, start in enumerate(range(0, args.aux_batch_rollouts, args.num_aux_rollouts)):
            end = start + args.num_aux_rollouts
            aux_minibatch_ind = aux_inds[start:end]
            m_aux_obs = aux_obs[:, aux_minibatch_ind].to(torch.float32).to(device)
            m_obs_shape = m_aux_obs.shape
            m_aux_obs = flatten01(m_aux_obs)
            with torch.no_grad():
                pi_logits = agent.get_pi(m_aux_obs).logits.cpu().clone()
            aux_pi[:, aux_minibatch_ind] = unflatten01(pi_logits, m_obs_shape[:2])
            del m_aux_obs

        for auxiliary_update in range(1, args.e_auxiliary + 1):
            print(f"aux epoch {auxiliary_update}")
            np.random.shuffle(aux_inds)
            for i, start in enumerate(range(0, args.aux_batch_rollouts, args.num_aux_rollouts)):
                end = start + args.num_aux_rollouts
                aux_minibatch_ind = aux_inds[start:end]
                try:
                    m_aux_obs = aux_obs[:, aux_minibatch_ind].to(device)
                    m_obs_shape = m_aux_obs.shape
                    m_aux_obs = flatten01(m_aux_obs)  # Sample full rollouts for PPG instead of random indexes
                    m_aux_returns = aux_returns[:, aux_minibatch_ind].to(torch.float32).to(device)
                    m_aux_returns = flatten01(m_aux_returns)

                    new_pi, new_values, new_aux_values = agent.get_pi_value_and_aux_value(m_aux_obs)

                    new_values = new_values.view(-1)
                    new_aux_values = new_aux_values.view(-1)
                    old_pi_logits = flatten01(aux_pi[:, aux_minibatch_ind]).to(device)
                    old_pi = Categorical(logits=old_pi_logits)
                    kl_loss = td.kl_divergence(old_pi, new_pi).mean()

                    real_value_loss = 0.5 * ((new_values - m_aux_returns) ** 2).mean()
                    aux_value_loss = 0.5 * ((new_aux_values - m_aux_returns) ** 2).mean()
                    joint_loss = aux_value_loss + args.beta_clone * kl_loss

                    loss = (joint_loss + real_value_loss) / args.n_aux_grad_accum
                    loss.backward()

                    if (i + 1) % args.n_aux_grad_accum == 0:
                        nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad()  # This cannot be outside, else gradients won't accumulate

                except RuntimeError as e:
                    raise Exception(
                        "if running out of CUDA memory, try a higher --n-aux-grad-accum, which trades more time for less gpu memory"
                    ) from e

                del m_aux_obs, m_aux_returns
        writer.add_scalar("losses/aux/kl_loss", kl_loss.mean().item(), global_step)
        writer.add_scalar("losses/aux/aux_value_loss", aux_value_loss.item(), global_step)
        writer.add_scalar("losses/aux/real_value_loss", real_value_loss.item(), global_step)
        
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
    
    
    fracos_ppg(args)
