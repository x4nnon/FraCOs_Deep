# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime
import sys

sys.path.append("/home/x4nno/Documents/PhD/MetaGridEnv/MetaGridEnv")
sys.path.append("/home/x4nno/Documents/PhD/FRACOs_a")

sys.path.append("/app/MetaGridEnv/MetaGridEnv")
sys.path.append("/app/FRACOs_v6_ppo_hex_only")
sys.path.append("/home/x4nno_desktop/Documents/MetaGridEnv/MetaGridEnv")
sys.path.append("/home/x4nno_desktop/Documents/FRACOs_a")

from gym import Wrapper
import gym as gym_old # for procgen 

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

from matplotlib import pyplot as plt

register( id="MetaGridEnv/metagrid-v0",
          entry_point="metagrid_gymnasium_wrapper:MetaGridEnv")

from utils.sync_vector_env import SyncVectorEnv

from utils.fracos_env_wrappers import fracos_ppo_wrapper, fracos_ppo_fixed_mdp_reset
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
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = False
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False #!!! change to True for running realtime
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "PPO_gentraj_breakout"
    """the wandb's project name"""
    wandb_entity: str = "tpcannon"
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    env_id: str = "procgen-coinrun"
    """the id of the environment: MetaGridEnv/metagrid-v0, LunarLander-v2, procgen-coinrun,
    atari:BreakoutNoFrameskip-v4"""
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 8
    """the number of parallel game environments"""
    num_steps: int = 256
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = False
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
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
    report_epoch: int = num_steps*num_envs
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
    current_depth: int = 2
    """this is the current level of hierarchy we are considering"""
    chain_length: int = 2
    """How long our option chains are"""
    NN_cluster_search: bool = True
    """Should we use NN to predict our clusters? if false will use hdbscan"""
    gen_strength: float = 0.33
    """This should be the strength of generalisation. for NN 0.1 seems good. for hdbscan 0.33"""    
    FraCOs_bias_factor: float = 100.0
    """How much to multiply the logit by to bias towards choosing the identified fracos"""
    FraCOs_bias_depth_anneal: bool = False
    """If True, then lower depths will have less bias factor than higher depths -- encourages searching higher depths first"""
    max_ep_length: int = 100 # massive as default *** importatnt, for procgen this limits the eval ep lengths.
    """Max episode length"""
    fix_mdp: bool = False
    """whether the mdp should be fixed on reset. useful for generating trajectories."""
    gen_traj: bool = True # MUST CHANGE THIS to FALSE BEFORE RUNNING ELSE WONT GET ANY RESULTS FROM EVALS!
    """ A tag which should be used if we are generating a trajectory, not for testing. """
    top_only: bool = False # not implemented yet
    """ This will cause the agent to only use the top level of abstraction and the primitives."""
    vae: bool = True ## Need to set this to false as a default
    
    debug: bool = False # makesure to change to False before running
    
    #env_specific
    style: str = "grid"
    proc_start: int = 0 # 0 for train. > 50 for test
    proc_num_levels: int = 50 # 50 for train. > for test
    
    #eval
    eval_specific_envs: int = num_envs
    
    if debug:
        num_envs=1
        report_epoch = num_steps*num_envs
    


def make_env(env_id, idx, capture_video, run_name, args, sl=1, nl=10, enforce_mes=False):
    def thunk():
        
        if "procgen" in args.env_id: # need to create a specific method for making these vecenvs
            # The max ep length is handled in the fracos wrapper - the envcompatibility will give warnings about 
            # early reset being ignored, but it does get truncated by the fracos_wrapper. So you can ignore these warnings.
            env = gym_old.make(args.env_id, num_levels=nl, start_level=sl, distribution_mode="easy") # change this will only do one env
            env.observation_space = gym.spaces.Box(0,255,(64,64,3), "int")
            env.action_space = gym.spaces.Discrete(env.action_space.n)
            
            # env.action_space
            #envs = gym_old.wrappers.TransformObservation(envs, lambda obs: obs["rgb"])
            
            env = EnvCompatibility(env)
            env = gym.wrappers.RecordEpisodeStatistics(env)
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
        
        
        elif "metagrid" in env_id:
            env = gym.make(env_id, domain_size = [args.domain_size, args.domain_size], max_episode_steps=args.max_ep_length)
            env = gym.wrappers.RecordEpisodeStatistics(env)
        else:
            env = gym.make(env_id, max_episode_steps=args.max_ep_length)
            env = gym.wrappers.RecordEpisodeStatistics(env)
        
        
        env = fracos_ppo_wrapper(env, args.max_ep_length)
        
        if args.fix_mdp:
            env = fracos_ppo_fixed_mdp_reset(env, args)
        return env

    return thunk


def fracos_ppo(args):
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
        [make_env(args.env_id, i, args.capture_video, run_name, args, sl=1, nl=100) for i in range(args.num_envs)],
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"
    

    agent = FraCOsPPOAgent(envs, args=args, top_only=args.top_only).to(device)
    
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    # obs = np.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape, dtype=np.float32)
    # change back
    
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
    # change back
    next_done = torch.zeros(args.num_envs).to(device)

    epoch_res_count = 0
    cum_training_rewards = np.zeros(args.num_envs)
    epoch_step_tracker = 0
    
    # initial results before learning:
    
    if (not args.debug) and (not args.gen_traj):
        cum_training_rewards = np.zeros(args.num_envs)
        epoch_step_tracker = 0
        
        first_ep_rewards = np.zeros(args.eval_specific_envs)
        cum_first_ep_rewards = np.zeros(args.eval_specific_envs)
        with torch.no_grad():
            ## Get the eval eps.
            test_envs = SyncVectorEnv(
                [make_env(args.env_id, i, args.capture_video, run_name, args, sl=101, nl=200, enforce_mes=True) for i in range(args.eval_specific_envs)],
            )
            test_envs.train = True
            # test_seed = random.randint(1001,2000) #makes sure that the random int for train is below 1000 #handled seperatly
            test_next_obs, _ = test_envs.reset() # random seedings
            test_next_obs = torch.Tensor(test_next_obs).to(device)
            all_test_rewards = 0
            for ts in range(args.max_ep_length+1):
                # print(ts)
                test_action, test_logprob, _, test_value = agent.get_action_and_value(test_next_obs, fracos_bias_factor=args.FraCOs_bias_factor)
                test_next_obs, test_reward, test_terminations, test_truncations, test_infos, total_steps_taken = test_envs.fracos_step_async(test_action.cpu().numpy(), test_next_obs, agent)
                test_next_obs = torch.Tensor(test_next_obs).to(device)
                
                for ve in range(len(test_reward)):
                    cum_first_ep_rewards[ve] += test_reward[ve]
                    if test_terminations[ve] or test_truncations[ve]:
                        if first_ep_rewards[ve] == 0:
                            first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                            
                if all(val != 0 for val in first_ep_rewards):
                    break # because we don't want to keep stepping if all complete.
                
            # for ve in range(len(test_reward)):
            #     cum_first_ep_rewards[ve] += test_reward[ve]
            #     if first_ep_rewards[ve] == 0:
            #         first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                        
            
            writer.add_scalar("charts/avg_eval_ep_rewards", sum(first_ep_rewards)/len(first_ep_rewards), global_step_truth)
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

            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                # b4 = time.time()
                action, logprob, _, value = agent.get_action_and_value(next_obs, fracos_bias_factor=args.FraCOs_bias_factor)
                # after = time.time()
                # print(after-b4)
                values[step] = value.flatten()
            actions[step] = action

            logprobs[step] = logprob

            if ((args.debug) and ("metagrid" in args.env_id)):
                plt.imshow(np.array(next_obs.cpu())[0][:49].reshape(7,7), cmap='Reds')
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
                
            
            next_obs, reward, terminations, truncations, infos, total_steps_taken = envs.fracos_step_async(action.cpu().numpy(), next_obs, agent)
            
            
            global_step_truth += sum(total_steps_taken)
            epoch_step_tracker += sum(total_steps_taken)
            
            cum_training_rewards += reward            
            
            global_decisions += args.num_envs 
            
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)
            # next_done = torch.Tensor(next_done).to(device)
            # change back

            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and ("episode" in info):
                        print(f"global_step={global_step_truth}, episodic_return={info['episode']['r']}")
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step_truth)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step_truth)
            
            # where we get our epoch results from and we take the first ep as evals
            
            if (global_decisions == args.report_epoch*epoch_res_count) and (not args.gen_traj):
                # without running complete new trials
                all_test_rewards = sum(cum_training_rewards)
                average_all_test_rewards = all_test_rewards/epoch_step_tracker
                writer.add_scalar("charts/epoch_returns", all_test_rewards, global_step_truth)
                writer.add_scalar("charts/average_return_per_epoch_step", average_all_test_rewards, global_step_truth)
                
                cum_training_rewards = np.zeros(args.num_envs)
                epoch_step_tracker = 0
                
                first_ep_rewards = np.zeros(args.eval_specific_envs)
                cum_first_ep_rewards = np.zeros(args.eval_specific_envs)
                with torch.no_grad():
                    
                    ## Get the eval eps.
                    test_envs = test_envs = SyncVectorEnv(
                        [make_env(args.env_id, i, args.capture_video, run_name, args, sl=101, nl=200, enforce_mes=True) for i in range(args.eval_specific_envs)],
                    )
                    test_envs.train = False
                    # test_seed = random.randint(1001,2000) #makes sure that the random int for train is below 1000 #handled seperatly
                    # test_envs.seed(test_seed)
                    test_next_obs, _ = test_envs.reset() # random seedings
                    test_next_obs = torch.Tensor(test_next_obs).to(device)
                    all_test_rewards = 0
                    for ts in range(args.max_ep_length+1):
                        test_action, test_logprob, _, test_value = agent.get_action_and_value(test_next_obs, fracos_bias_factor=args.FraCOs_bias_factor)
                        test_next_obs, test_reward, test_terminations, test_truncations, test_infos, total_steps_taken = test_envs.fracos_step_async(test_action.cpu().numpy(), test_next_obs, agent)
                        test_next_obs = torch.Tensor(test_next_obs).to(device)
                        
                        for ve in range(len(test_reward)):
                            cum_first_ep_rewards[ve] += test_reward[ve]
                            if test_terminations[ve] or test_truncations[ve]:
                                if first_ep_rewards[ve] == 0:
                                    first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                                    
                        if all(val != 0 for val in first_ep_rewards):
                            break # because we don't want to keep stepping if all complete.
                        
                    # for ve in range(len(test_reward)):
                    #     cum_first_ep_rewards[ve] += test_reward[ve]
                    #     if first_ep_rewards[ve] == 0:
                    #         first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                                
                    
                    writer.add_scalar("charts/avg_eval_ep_rewards", sum(first_ep_rewards)/len(first_ep_rewards), global_step_truth)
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

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], action=b_actions.long()[mb_inds], fracos_bias_factor=args.FraCOs_bias_factor, ignore_print=True)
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
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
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

        if global_step_truth >= args.total_timesteps:
            # without running complete new trials
            all_test_rewards = sum(cum_training_rewards)
            average_all_test_rewards = all_test_rewards/epoch_step_tracker
            writer.add_scalar("charts/epoch_returns", all_test_rewards, global_step_truth)
            writer.add_scalar("charts/average_return_per_epoch_step", average_all_test_rewards, global_step_truth)
            
            cum_training_rewards = np.zeros(args.num_envs)
            epoch_step_tracker = 0
            
            first_ep_rewards = np.zeros(args.eval_specific_envs)
            cum_first_ep_rewards = np.zeros(args.eval_specific_envs)
            with torch.no_grad():
                
                ## Get the eval eps.
                test_envs = test_envs = SyncVectorEnv(
                    [make_env(args.env_id, i, args.capture_video, run_name, args, sl=101, nl=200, enforce_mes=True) for i in range(args.args.eval_specific_envs)],
                )
                test_envs.train = False
                # test_seed = random.randint(1001,2000) #makes sure that the random int for train is below 1000 #handled seperatly
                test_next_obs, _ = test_envs.reset() # random seedings
                test_next_obs = torch.Tensor(test_next_obs).to(device)
                all_test_rewards = 0
                for ts in range(args.max_ep_length+1):
                    test_action, test_logprob, _, test_value = agent.get_action_and_value(test_next_obs, fracos_bias_factor=args.FraCOs_bias_factor)
                    test_next_obs, test_reward, test_terminations, test_truncations, test_infos, total_steps_taken = test_envs.fracos_step_async(test_action.cpu().numpy(), test_next_obs, agent)
                    test_next_obs = torch.Tensor(test_next_obs).to(device)
                    
                    for ve in range(len(test_reward)):
                        cum_first_ep_rewards[ve] += test_reward[ve]
                        if test_terminations[ve] or test_truncations[ve]:
                            if first_ep_rewards[ve] == 0:
                                first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                                
                    if all(val != 0 for val in first_ep_rewards):
                        break # because we don't want to keep stepping if all complete.
                    
                # for ve in range(len(test_reward)):
                #     cum_first_ep_rewards[ve] += test_reward[ve]
                #     if first_ep_rewards[ve] == 0:
                #         first_ep_rewards[ve] = cum_first_ep_rewards[ve]
                            
                
                writer.add_scalar("charts/avg_eval_ep_rewards", sum(first_ep_rewards)/len(first_ep_rewards), global_step_truth)
            epoch_res_count += 1
            break
        
    envs.close()
    writer.close()
    
    return agent

if __name__ == "__main__":
    args = tyro.cli(Args)
    
    
    
    fracos_ppo(args)
