# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime
import sys

sys.path.append("/home/x4nno/Documents/PhD/MetaGridEnv/MetaGridEnv")
sys.path.append("/home/x4nno/Documents/PhD/FRACOs_vg")

sys.path.append("/app/MetaGridEnv/MetaGridEnv")
sys.path.append("/home/x4nno_desktop/Documents/MetaGridEnv/MetaGridEnv")
sys.path.append("/home/x4nno_desktop/Documents/FRACOs_vg")

from gym import Wrapper

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter
import pickle
from typing import Optional
from torch import einsum
from einops import  reduce
import copy
from matplotlib import pyplot as plt

from gym.envs.registration import register 
from utils.clustering import find_goal_from_dirdis, visualize_clusters_deep, act_no_to_clstr
from fracos_agents.fracos_base_agent import FraCOsAgent

register( id="MetaGridEnv/metagrid-v0",
          entry_point="metagrid_gymnasium_wrapper:MetaGridEnv")

from utils.sync_vector_env import SyncVectorEnv


def find_agent_location(array):
    loc = np.where(array == 2)
    try:
        return [loc[0][0], loc[1][0]]
    except:
        print("can't find the agent ...")
        return [None, None]
    
    
class CategoricalMasked(Categorical):
    def __init__(self, logits: torch.Tensor,
                 mask: Optional[torch.Tensor] = None,
                 prim_len=4, total_actions_len=None,
                 args=None):
        self.mask = mask
        self.batch, self.nb_action = logits.size()
        device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
        
        if mask is None:
            super(CategoricalMasked, self).__init__(logits=logits)
        else:
            self.mask_value = torch.tensor(
                torch.finfo(logits.dtype).min, dtype=logits.dtype
            ).to(device)
            logits = torch.where(self.mask, logits, self.mask_value)
            if args.FraCOs_bias_depth_anneal:
                if args.current_depth > 0:
                    number_of_options = total_actions_len-prim_len
                    splits = int(number_of_options/args.current_depth)
                    adder = 0
                    for spl in range(args.current_depth):
                        slice_to_modify = logits[:, prim_len + adder:logits.shape[1]]
                        positive_values = slice_to_modify[slice_to_modify > 0]
                        negative_values = slice_to_modify[slice_to_modify < 0]
                        
                        # Multiply positive values by args.FraCOs_bias_factor ** (1/args.current_depth)
                        positive_values *= args.FraCOs_bias_factor ** (1 / args.current_depth)
                        
                        # Divide negative values by args.FraCOs_bias_factor ** (1/args.current_depth)
                        negative_values /= args.FraCOs_bias_factor ** (1 / args.current_depth)
                        
                        # Assign the modified values back to the slice
                        slice_to_modify[slice_to_modify > 0] = positive_values
                        slice_to_modify[slice_to_modify < 0] = negative_values
                        adder += splits
                        
            else:
                logits[:, prim_len:logits.shape[1]] *= args.FraCOs_bias_factor
                
            logits= torch.where(torch.isinf(logits), self.mask_value, logits)
            
            super(CategoricalMasked, self).__init__(logits=logits)
    

    def entropy(self):
        if self.mask is None:
            return super().entropy()
        # Elementwise multiplication
        p_log_p = einsum("ij,ij->ij", self.logits, self.probs)
        # Compute the entropy with possible action only
        p_log_p = torch.where(
            self.mask,
            p_log_p,
            torch.tensor(0, dtype=p_log_p.dtype, device=p_log_p.device),
        )
        return -reduce(p_log_p, "b a -> b", "sum", b=self.batch, a=self.nb_action)
    

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def max_dict_cluster(Q, all_available_actions, agent_location, option_bias=True):
    """Returns a sorted list instead of a single value"""
    
    try:
        max_Q_dict_sorted = dict(sorted(Q[tuple(agent_location)].items(), key=lambda item: item[1], reverse=True))
    except:
        max_Q_dict_sorted = dict(sorted(Q[agent_location].items(), key=lambda item: item[1], reverse=True))
    
    max_Q = -1000
    equal_qs = []
    equal_as = []
    equal_as_numb = []
    for a, q in max_Q_dict_sorted.items():
        if (a not in all_available_actions):
            Q[tuple(agent_location)][a] = -1000
        else:
            if q > max_Q:
                equal_qs = []
                equal_as = []
                equal_as_numb = []
                
                equal_qs.append(q)
                equal_as.append(a)
                equal_as_numb.append(a)
                
                max_Q = q
                max_action = a
                
            elif q == max_Q:
                equal_qs.append(q)
                equal_as.append(a)
                equal_as_numb.append(a)
                
            else:
                break
    
    highest_no = max(equal_as_numb)
    
    # this will only work when there are only 4 primitive actions.
    idx = random.choice(range(len(equal_qs)))
    if option_bias: 
        if highest_no > 3:
            actions_ = [num for num in equal_as_numb if num > 3]
            weights = actions_
            max_action = random.choices(actions_, weights=weights, k=1)[0] # weighted based on how high/ deep they are!
        else:
            max_action = random.choice([num for num in equal_as_numb])
    else:
        max_action = equal_as[idx]
        
    max_Q = equal_qs[0] 
    
    return max_action, max_Q, Q
    

def max_dict(Q):
    # max_Q = -1000
    # for a, q in Q.items():
    #     if q >= max_Q:
    #         max_Q = q
    #         max_action = a
            
    max_Q = -1000
    equal_qs = []
    equal_as = []
    for a, q in Q.items():
        if q > max_Q:
            equal_qs = []
            equal_as = []
            equal_qs.append(q)
            equal_as.append(a)
            
            max_Q = q
            max_action = a
            
        elif q == max_Q:
            equal_qs.append(q)
            equal_as.append(a)
            
    idx = random.choice(range(len(equal_qs)))
    max_Q = equal_qs[idx] 
    max_action = equal_as[idx]
    
    return max_action, max_Q


class FraCOsTabularQAgent(FraCOsAgent):
    def __init__(self, envs, discrete_search_chache={}, args=None
                 ):
        
        super().__init__(envs, discrete_search_cache=discrete_search_chache, args=args)        
         
        # needs to be the total action space.
        self.envs = envs
        self.Q = self.get_all_s_a(range(self.total_action_dims))
        self.gamma = args.gamma
        self.alpha = args.alpha
        
        
    def get_all_s_a(self, action_list):
        state_action_dict = {}

        try:
            for row in range(self.envs.envs[0].env_master.domain.shape[0]+1):
                for col in range(self.envs.envs[0].env_master.domain.shape[0]+1):
                    state_action_dict[(row, col)] = {}
                    for action in action_list:
                        state_action_dict[(row, col)][action] = 0
        
        except:
            print("Fracos tabular are only built for use with MetaGridEnv. You can change the get_all_s_a function to fix this for other envs.")
        
        return state_action_dict

    def get_value(self, x):
        return self.critic(x)
    
    
    def adjust_logits(self, action_prims, available_actions, logits, x_idx, fracos_bias_factor):
        # Apply adjustment to logits
        mask = logits[x_idx] > 0
        logits[x_idx][mask] *= fracos_bias_factor
        logits[x_idx][~mask] /= fracos_bias_factor
        
        # Apply mask to exclude unavailable actions
        mask = torch.ones_like(logits[x_idx], dtype=torch.bool)
        mask[available_actions] = False
        logits[x_idx][mask] = -1e6
    
        return logits
    
        
    # @numba.jit()
    def get_action(self, x, envs, action=None, fracos_bias_factor=1, evalu=False):
        
        device = torch.device("cuda" if torch.cuda.is_available() and self.args.cuda else "cpu")
        
        # we have vectorized environments so we need to extract the information here?
        x_idx = 0        
        batch_avail_actions = []
        env_counter = 0
        actions = []
        max_Qs = []
        for x_ind in x:
            
            # conduct our initial search
            x_tuple = tuple(x_ind.cpu().numpy())
            if x_tuple in self.discrete_search_cache.keys():
                pass
            else:
                self.initial_search(x_tuple, x_tuple)
            
                
            # new_start = time.time()
            available_actions = [pot_a for pot_a, values in self.discrete_search_cache[x_tuple].items() if isinstance(values[0], np.ndarray)]
            
            # !!! DEBUG
            if self.args.debug:
                for avact in available_actions:
                    plt.imshow(np.array(x_tuple)[:49].reshape(7,7))
                    plt.show()
                    clstrr_idx, clstr = act_no_to_clstr(avact, self)
                    visualize_clusters_deep(clstrr_idx+1, clstr, self)
            
            available_actions.extend(range(self.action_prims))
            # available_actions = torch.tensor(available_actions)
            
            # no processing needed for 0
            if self.current_depth == 0:
                pass
            
            # We need to adjust the logits for action not in initiation state.
            # we have tried several methods. 
            else:
                
                # Method 5 -- action masking ** THIS IS THE BEST WAY ** 
                batch_avail_actions.append(available_actions)
            
            
        
            agent_location = find_agent_location(envs.envs[x_idx].env_master.domain)
            
            if evalu:
                action, max_Q, self.Q = max_dict_cluster(self.Q, available_actions, agent_location)
            elif random.random() > self.args.eps:
                action, max_Q, self.Q = max_dict_cluster(self.Q, available_actions, agent_location)
            else:
                _, max_Q, self.Q = max_dict_cluster(self.Q, available_actions, agent_location)
                action = random.choice(available_actions)
            actions.append(action)
            max_Qs.append(max_Q)
                    
            x_idx += 1
                    
            
        return torch.tensor(actions).to(device), self.Q, max_Qs

        
    def update(self, action, r, prev_agent_location, next_agent_location):
        try:
            a2, q_max_s2a2 = max_dict(
                    self.Q[tuple(next_agent_location)])
            
            self.Q[tuple(prev_agent_location)][action] = self.Q[tuple(prev_agent_location)][action] + (self.alpha) * (
                    r + self.gamma * q_max_s2a2 - self.Q[tuple(prev_agent_location)][action])
            
        except:
            a2, q_max_s2a2 = max_dict(
                    self.Q[next_agent_location])
            
            self.Q[prev_agent_location][action] = self.Q[prev_agent_location][action] + (self.alpha) * (
                    r + self.gamma * q_max_s2a2 - self.Q[prev_agent_location][action])


if __name__ == "__main__":
    pass
