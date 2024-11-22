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
sys.path.append("/app/FRACOs_v6_ppo_hex_only")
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
from utils.clustering import find_goal_from_dirdis
from fracos_agents.fracos_base_agent import FraCOsAgent

from utils.clustering import find_goal_from_dirdis, visualize_clusters_deep, act_no_to_clstr, show_all_clusters

register( id="MetaGridEnv/metagrid-v0",
          entry_point="metagrid_gymnasium_wrapper:MetaGridEnv")

from utils.sync_vector_env import SyncVectorEnv

import time

# taken from https://github.com/AIcrowd/neurips2020-procgen-starter-kit/blob/142d09586d2272a17f44481a115c4bd817cf6a94/models/impala_cnn_torch.py
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv0 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)

    def forward(self, x):
        inputs = x
        x = nn.functional.relu(x)
        x = self.conv0(x)
        x = nn.functional.relu(x)
        x = self.conv1(x)
        return x + inputs

class ConvSequence(nn.Module):
    def __init__(self, input_shape, out_channels):
        super().__init__()
        self._input_shape = input_shape
        self._out_channels = out_channels
        self.conv = nn.Conv2d(in_channels=self._input_shape[0], out_channels=self._out_channels, kernel_size=3, padding=1)
        self.res_block0 = ResidualBlock(self._out_channels)
        self.res_block1 = ResidualBlock(self._out_channels)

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
            if args.FraCOs_bias_depth_anneal and (not args.top_only):
                if args.current_depth > 0:
                    number_of_options = total_actions_len-prim_len
                    splits = int(number_of_options/args.current_depth)
                    adder = 0
                    for spl in range(args.current_depth):
                        slice_to_modify = logits[:, prim_len + adder:logits.shape[1]]
                        positive_values = slice_to_modify[slice_to_modify > 0]
                        negative_values = slice_to_modify[slice_to_modify < 0]
                        
                        # Multiply positive values by args.FraCOs_bias_factor ** (1/args.current_depth)
                        positive_values *= args.FraCOs_bias_factor # ** (1 / args.current_depth)
                        
                        # Divide negative values by args.FraCOs_bias_factor ** (1/args.current_depth)
                        negative_values /= args.FraCOs_bias_factor # ** (1 / args.current_depth)
                        
                        # Assign the modified values back to the slice
                        slice_to_modify[slice_to_modify > 0] = positive_values
                        slice_to_modify[slice_to_modify < 0] = negative_values
                        adder += splits
                        
            else:
                logits[:, prim_len:logits.shape[1]] *= args.FraCOs_bias_factor
                
            logits = torch.where(torch.isinf(logits), self.mask_value, logits)
            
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


class FraCOsPPOAgent(FraCOsAgent):
    def __init__(self, envs, discrete_search_chache={}, args=None, top_only=False
                 ):
        
        super().__init__(envs, discrete_search_cache=discrete_search_chache, args=args, top_only=top_only)        
         
        # BELOW IS USED FOR GATHERING GOOD RESULTS WITH MG and LL
        if ("MetaGridEnv" in args.env_id) or ("LunarLander" in args.env_id):
            self.critic = nn.Sequential(
                layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 128)),
                nn.Tanh(),
                layer_init(nn.Linear(128, 128)),
                nn.Tanh(),
                layer_init(nn.Linear(128, 1), std=1.0),
            )
            self.actor = nn.Sequential(
                layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
                nn.Tanh(),
                layer_init(nn.Linear(64, 128)),
                nn.Tanh(),
                layer_init(nn.Linear(128, 256)),
                nn.Tanh(),
                layer_init(nn.Linear(256, 256)),
                nn.Tanh(),
                layer_init(nn.Linear(256, self.total_action_dims), std=0.01),
            )
            
        # the default from CleanRLs implementation.    
        elif ("procgen" in args.env_id):
            h, w, c = envs.single_observation_space.shape
            shape = (c, h, w)
            conv_seqs = []
            for out_channels in [16, 32, 32]:
                conv_seq = ConvSequence(shape, out_channels)
                shape = conv_seq.get_output_shape()
                conv_seqs.append(conv_seq)
            conv_seqs += [
                nn.Flatten(),
                nn.ReLU(),
                nn.Linear(in_features=shape[0] * shape[1] * shape[2], out_features=256),
                nn.ReLU(),
            ]
            self.network = nn.Sequential(*conv_seqs)
            self.actor = layer_init(nn.Linear(256, self.total_action_dims), std=0.01)
            self.critic = layer_init(nn.Linear(256, 1), std=1)
    
        elif ("atari" in args.env_id):
            self.network = nn.Sequential(
                layer_init(nn.Conv2d(4, 32, 8, stride=4)),
                nn.ReLU(),
                layer_init(nn.Conv2d(32, 64, 4, stride=2)),
                nn.ReLU(),
                layer_init(nn.Conv2d(64, 64, 3, stride=1)),
                nn.ReLU(),
                nn.Flatten(),
                layer_init(nn.Linear(64 * 7 * 7, 512)),
                nn.ReLU(),
            )
            self.actor = layer_init(nn.Linear(512, self.total_action_dims), std=0.01)
            self.critic = layer_init(nn.Linear(512, 1), std=1)


    def get_value(self, x):
        if "procgen" in self.env_id:
            return self.critic(self.network(x.permute((0, 3, 1, 2)) / 255.0))
        elif "atari" in self.env_id:
            return self.critic(self.network(x / 255.0))
        else:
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
    def get_action_and_value(self, x, action=None, fracos_bias_factor=1, ignore_print=False):
        
        device = torch.device("cuda" if torch.cuda.is_available() and self.args.cuda else "cpu")
        
        # begin procgen stuff
        
        if ("procgen" in self.env_id) and (x.shape[1] != 3):
            if torch.is_tensor(x):
                if x.shape[-1] == 3:
                    x = x.permute((0, 3, 1, 2)) # "bhwc" -> "bchw"
            else:
                if x.shape[-1] ==3:
                    x = x.transpose((0, 3, 1, 2))
                    x = torch.tensor(x).to(device)
            
            hidden = self.network(x/255.0)  
            logits = self.actor(hidden)

            # end procgen stuff
        
        elif "atari" in self.env_id:
            hidden = self.network(x / 255.0)
            logits = self.actor(hidden)
            probs = Categorical(logits=logits)
            # 0.0005
            
        else: # for everything other than procgen
            logits = self.actor(x)
        
        # 0.0015
            
        x_idx = 0
        batch_avail_actions = []
        for x_ind in x:
            # conduct our initial 
            
            if ("procgen" in self.env_id):
                # we need to turn this into a tuple, which is frustrating as it takes time
                x_tuple = x_ind.permute(1,2,0)
                x_tuple = tuple(x_tuple.view(-1).tolist())
                # 0.0003
                
            else:  
                x_tuple = tuple(x_ind.cpu().numpy())
            

            if x_tuple in self.discrete_search_cache.keys():
                pass
            else:
                # b4 = time.time()
                self.initial_search(x_ind)
                # after = time.time()
                # print("init search takes ", after-b4)
            
            # 0.00025
            
            
            
            available_actions = [pot_a for pot_a, values in self.discrete_search_cache[x_tuple].items() if isinstance(values[0], np.ndarray)]
            #0.0002
            
            
            
            if self.top_only:
                new_available_actions = []
                top_ac_helper = self.all_unrestricted_actions - self.total_action_dims
                for ac in available_actions:
                    top_only_ac = ac - top_ac_helper 
                    if top_only_ac > 0: 
                        new_available_actions.append(top_only_ac)
                available_actions = new_available_actions
                
            
                if self.args.debug and not ignore_print and "metagrid" in self.args.env_id:
                    plt.imshow(np.array(x_tuple)[:49].reshape(7,7))
                    plt.show()
                    for avact in available_actions:
                        avact += top_ac_helper
                        plt.imshow([[0],[0]])
                        plt.show()
                        clstrr_idx, clstr = act_no_to_clstr(avact, self)
                        visualize_clusters_deep(clstrr_idx+1, clstr, self)
                        
            else:
                if self.args.debug and not ignore_print and "metagrid" in self.args.env_id:
                    plt.imshow(np.array(x_tuple)[:49].reshape(7,7))
                    plt.show()
                    for avact in available_actions:
                        plt.imshow([[0],[0]])
                        plt.show()
                        clstrr_idx, clstr = act_no_to_clstr(avact, self)
                        visualize_clusters_deep(clstrr_idx+1, clstr, self)
            # nil
            
            
            available_actions.extend(range(self.action_prims))
            # nil
            
            # available_actions = torch.tensor(available_actions)
            
            # no processing needed for 0
            if self.current_depth == 0:
                pass
            
            # We need to adjust the logits for action not in initiation state.
            # we have tried several methods. 
            else:
                # Method 5 -- action masking ** THIS IS THE BEST WAY ** 
                batch_avail_actions.append(available_actions)
            
            x_idx += 1
         
        
        if self.current_depth > 0:
            action_mask = torch.zeros(x.shape[0], self.total_action_dims, dtype=torch.bool).to(device)
            for i, inner_list in enumerate(batch_avail_actions):
                action_mask[i][inner_list] = True
        
            # method 5 using this. -- will also adjust entropy!
            probs = CategoricalMasked(logits=logits, mask=action_mask, prim_len=self.action_prims,
                                      total_actions_len=self.total_action_dims, args=self.args)
            
        else:
            
            probs = Categorical(logits=logits)
            #0.0002
            
            
        if action is None:
            action = probs.sample()
                    
        if ("procgen" in self.env_id) or ("atari" in self.env_id): # because of conv hiddens
            return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)
       
        else:
            return action, probs.log_prob(action), probs.entropy(), self.critic(x)

        

if __name__ == "__main__":
    pass
