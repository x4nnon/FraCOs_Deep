# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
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
from utils.clustering_simple import feature_extraction_pipeline
from fracos_agents.fracos_base_agent import FraCOsAgent

from utils.clustering import find_goal_from_dirdis, visualize_clusters_deep, act_no_to_clstr, show_all_clusters


from utils.sync_vector_env import SyncVectorEnv
# from utils.default_networks import DefaultActor, ProcGenActor, ProcGenCritic
import torch.nn.functional as F

import time


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def logits_to_probs(logits):
    exp_logits = torch.exp(logits - torch.max(logits))  # Subtract max for numerical stability
    return exp_logits / torch.sum(exp_logits, axis=-1, keepdims=True)


def probs_to_logits(probs):
    # Use np.log with a small epsilon to prevent log(0)
    eps = np.finfo(float).eps
    return torch.log(probs + eps) - torch.log(1 - probs + eps)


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


class ProcGenActor(nn.Module):
    def __init__(self, input_channels, num_actions, hidden_dim):
        super(ProcGenActor, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=2)
        self.fc1 = nn.Linear(64 * 7 * 7, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_actions)
        
    def forward(self, state):
        x = F.relu(self.conv1(state))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.reshape(x.size(0), -1)  # Flatten the tensor
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    
    
class ProcGenCritic(nn.Module):
    def __init__(self, input_channels, hidden_dim):
        super(ProcGenCritic, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=2)
        self.fc1 = nn.Linear(64 * 7 * 7, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        
    def forward(self, state): #, action):
        x = F.relu(self.conv1(state))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.reshape(x.size(0), -1)  # Flatten the tensor
        
        # x = torch.cat([x, action], dim=-1)
        x = F.relu(self.fc1(x))
        q_value = self.fc2(x)
        return q_value


class ProcgenModel2:
    def __init__(self, env_id, envs, total_action_dims):
        self.env_id = env_id
        self.total_action_dims = total_action_dims

        if "procgen" in self.env_id:
            self._build_model(envs)

    def _build_model(self, envs):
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

    def save_model(self, file_path):
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict()
        }, file_path)
        
    def load_network_only(self, file_path):
        checkpoint = torch.load(file_path)
        self.network.load_state_dict(checkpoint['network_state_dict'])

    def load_model(self, file_path):
        checkpoint = torch.load(file_path)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])

    def set_eval_mode(self):
        self.network.eval()
        self.actor.eval()
        self.critic.eval()

    def set_train_mode(self):
        self.network.train()
        self.actor.train()
        self.critic.train()



class FraCOsPPOAgent(FraCOsAgent):
    def __init__(self, envs, discrete_search_chache={}, args=None, top_only=False
                 ):
        
        super().__init__(envs, discrete_search_cache=discrete_search_chache, args=args, top_only=top_only)        
         
        # BELOW IS USED FOR GATHERING GOOD RESULTS WITH MG and LL
            
        # the default from CleanRLs implementation.    
        if ("procgen" in args.env_id):
            h, w, c = envs.single_observation_space.shape
            # shape = (c, h, w)
            # conv_seqs = []
            # for out_channels in [16, 32, 32]:
            #     conv_seq = ConvSequence(shape, out_channels)
            #     shape = conv_seq.get_output_shape()
            #     conv_seqs.append(conv_seq)
            # conv_seqs += [
            #     nn.Flatten(),
            #     nn.ReLU(),
            #     nn.Linear(in_features=shape[0] * shape[1] * shape[2], out_features=256),
            #     nn.ReLU(),
            # ]
            # self.network = nn.Sequential(*conv_seqs)
            # self.actor = layer_init(nn.Linear(256, self.total_action_dims), std=0.01)
            # self.critic = layer_init(nn.Linear(256, 1), std=1)
            
            self.ProcGenModel = ProcgenModel2(args.env_id, envs, self.total_action_dims)
            
            self.network = self.ProcGenModel.network
            self.actor = self.ProcGenModel.actor
            self.critic = self.ProcGenModel.critic
            
    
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
            return self.critic(self.network((x.permute((0, 3, 1, 2)) / 255.0)))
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
    def get_action_and_value(self, x, x_np_flat, action=None, fracos_bias_factor=1, ignore_print=False, in_update=False, max_dict=False):
        
        # needs a complete re-do. Plan and then execute
        # Sort out the shapes and then complete predictions
        if ("procgen" in self.env_id) and (x.shape[1] != 3):
            if torch.is_tensor(x):
                if x.shape[-1] == 3:
                    x = x.permute((0, 3, 1, 2)) # "bhwc" -> "bchw"
            else:
                if x.shape[-1] ==3:
                    x = x.transpose((0, 3, 1, 2))
                    x = torch.tensor(x).to(device)
                    
            hidden = self.network(x / 255.0)
            logits = self.actor(hidden)

            # end procgen stuff
        
        elif "atari" in self.env_id:
            hidden = self.network(x / 255.0)
            logits = self.actor(hidden)
            probs = Categorical(logits=logits)
            
        else: # for everything other than procgen
            logits = self.actor(x)
        
        
        # Do vae if required
        x_critic = x
        if self.vae:
            if not torch.is_tensor(x):
                x = torch.tensor(x, dtype=torch.float32).to(device)
                if "procgen" in self.env_id:
                    if x.shape[-1] == 3:
                        x = x.permute(2,0,1)
            
            if len(x_critic.shape) == 3:
                x_critic = x_critic.unsqueeze(0)
            vae_path = f"vae_models/{self.env_id}/model.pth"
            # state = torch.unsqueeze(state, 0)
            # x = x.permute(0, 3, 1, 2)
            # if len(x.shape) == 3:
            #     x = x.unsqueeze(0)
            x = self.get_encodings(x)
            # x = np.squeeze(x)
            
        elif self.resnet_features:
            x = self.resnet_model(x)
        
        # else:
        #     if torch.is_tensor(x):
        #         x = x.cpu().numpy()
        #     else:
        #         x = np.array(x)
                
        # find available actions
        
        ############# This needs to be changed ########################
        
        batch_avail_actions = []
        # check the outputs from the initiation model and if the highest value is above the gen_strength 
        # then that action is available : needs to map correctly with the cypher.
        
        
        
        # pred_input = torch.as_tensor(x.view(x.shape[0], -1)).to(device)
        pred_input = torch.as_tensor(x).to(device)
        max_cluster_predicts_list = []
        for j in range(self.args.current_depth):
            cluster_logits = self.initiations[j](pred_input)
            max_cluster_predicts = torch.argmax(cluster_logits, dim=1)
            max_cluster_predicts_list.append(max_cluster_predicts)
        
        
        for env_count in range(x.shape[0]):
            available_actions = [i for i in range(self.action_prims)]
            j = 0
            for max_cluster_predicts in max_cluster_predicts_list:
                if max_cluster_predicts[env_count].item() in self.clusters[j]:
                    cluster_position = self.clusters[j].index(max_cluster_predicts[env_count].item())
                    action_cluster = 15 + (j*self.args.max_clusters_per_clusterer) + cluster_position
                    available_actions.append(action_cluster)
                j += 1
            batch_avail_actions.append(available_actions)
            
            
        ###############################################################

        if self.current_depth > 0:
            action_mask = torch.zeros(x.shape[0], self.total_action_dims, dtype=torch.bool).to(device)
            for i, inner_list in enumerate(batch_avail_actions):
                action_mask[i][inner_list] = True
        
        #     # method 5 using this. -- will also adjust entropy!
            probs = CategoricalMasked(logits=logits, mask=action_mask, prim_len=self.action_prims,
                                      total_actions_len=self.total_action_dims, args=self.args)
            
            
        else:
            
            probs = Categorical(logits=logits)
        #     #0.0002
        # probs = Categorical(logits=logits)
        if max_dict:
            logits = probs.probs
            action = torch.argmax(logits, dim=1)
            
        elif action is None:
            action = probs.sample()
            
        if (in_update) & (self.args.finetune_fracos):
            dt_ind = 0
            for dt in range(len(self.transformer_policies)):
                action_to_compare = self.action_prims + dt_ind
                x_mask = (action == action_to_compare).unsqueeze(1).unsqueeze(2).unsqueeze(3)
                masked_x = x*x_mask
                throwaway = self.transformer_policies[dt_ind](masked_x/255) # this is just to calculate the gradients to update the model
                dt_ind += 1
                
        if ("procgen" in self.env_id) or ("atari" in self.env_id): # because of conv hiddens
            return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)
       
        else:
            return action, probs.log_prob(action), probs.entropy(), self.critic(x)
        

        # end
        


        

if __name__ == "__main__":
    pass
