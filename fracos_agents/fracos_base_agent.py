#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 26 11:29:49 2024

@author: x4nno
"""
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime
import sys

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter
import pickle
from utils.clustering import torch_classifier
import hdbscan 
from typing import Optional
from torch import einsum
from einops import  reduce
import copy
from matplotlib import pyplot as plt
from itertools import product
from torchvision import models, transforms
import torch.nn.functional as F

from utils.VAE_creation_fracos import VAE, VAE_procgen

from utils.default_networks import DefaultActor, DefaultInitClassifier, MultiClassClassifier, ProcGenActor

from utils.clustering_dt import DecisionTransformer

CUDA = True
device = torch.device("cuda" if torch.cuda.is_available() and CUDA else "cpu")



def count_elements(nested_list):
    count = 0

    for element in nested_list:
        if isinstance(element, list):
            count += count_elements(element)
        else:
            count += 1

    return count


# def print_strengths(strengths, labels):
#     for i in range(len(strengths)):
#         if labels[i] != max(labels):
#             print(labels[i], strengths[i])


def print_strengths(strengths, labels):
    no_label = -1  # Compute the maximum once, before the loop
    for label, strength in zip(labels, strengths):
        if label != no_label:
            print(label, strength)
            
            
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
    
    
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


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
        

class FraCOsAgent(nn.Module):
    def __init__(self, envs,
                 discrete_search_cache={}, args=None, top_only=False
                 ):
        
        super().__init__()
        self.args = args
        self.top_only = top_only
        self.env_id = args.env_id
        self.style = args.style
        self.gen_strength = args.gen_strength
        self.NN_cluster_search = args.NN_cluster_search
        self.action_prims = envs.single_action_space.n
        self.chain_length = args.chain_length
        self.discrete_search_cache = discrete_search_cache
        self.max_clusters_per_clusterer = args.max_clusters_per_clusterer
        self.current_depth = args.current_depth
        self.envs = envs
        self.clusters, self.initiations, self.fracos_policies = self.get_clusters()
        
        
        self.resnet_features = args.resnet_features
        

        if self.resnet_features:
            self.resnet_model = models.resnet18(pretrained=True)
            self.resnet_model = nn.Sequential(*list(self.resnet_model.children())[:-1])  # Remove the last classification layer
            self.resnet_model.eval()
            self.resnet_model.to(device)
        
        try:
            if args.traj_refac:
                self.traj_refac = True
            else:
                self.traj_refac = False
        except:
            self.traj_refac = False
        
        self.total_action_dims = envs.single_action_space.n + count_elements(self.clusters)
            
        self.cypher, self.reverse_cypher = self.gen_cypher(self.current_depth)
            
        # no longer need this
        # self.all_possible_action_combs, self.apac_arr = self.get_all_possible_action_combs()
        
        self.vae = args.vae # now we can use this to do the encodings in the init search
        if self.vae:
            if "procgen" in self.env_id:
                vae_path = f"vae_models/{self.env_id}/model.pth"
                input_height = 64
                input_width = 64
                self.model = VAE_procgen(3, args.vae_latent_shape, input_height, input_width).to(device)
                self.model.load_state_dict(torch.load(vae_path))
                self.model.eval()
            else:
                print("You have selected a vae but it has not been set up for this environment, please adjust in code")
        
        try:
            self.vae_path = args.vae_path
        except:
            self.vae_path = None
        
        
        self.args = args
        
    def get_encodings(self, obs):
        if not self.vae:
            return 
        else:
            with torch.no_grad():
                
                # _, feature_mu, feature_logvar = self.model(obs/255)
                # feature = self.model.reparameterize(feature_mu, feature_logvar)
                
                obs = obs / 255.0
                h = self.model.encoder(obs)
                h = h.reshape(h.size(0), -1)
                mu = self.model.fc_mu(h)
                logvar = self.model.fc_logvar(h)
                comp_obs = self.model.reparameterize(mu, logvar)
                comp_obs = comp_obs.cpu().detach().numpy()
                return comp_obs
        
        
    def tensor_to_tuple(self, tensor):
        if tensor.dim() == 0:  # Scalar
            return tensor.item()
        return tuple(self.tensor_to_tuple(t) for t in tensor)
    
    def array_to_tuple(self, array):
        if array.ndim == 0:  # Scalar case
            return array.item()
        return tuple(self.array_to_tuple(subarray) for subarray in array)
        
    
    def gen_cypher(self, max_depth):

        cypher = {}
        reverse_cypher = {}
        cyph_count = 0 
        action_list = range(self.action_prims)
        
        # generate the hot_encoding baseline.
        
        ## start of new
        
        one_hot_length = max_depth*self.max_clusters_per_clusterer + self.action_prims
        for action in action_list:
            enc_temp = np.zeros(one_hot_length)
            enc_temp[cyph_count] = 1
            cypher[action] = enc_temp
            reverse_cypher[tuple(enc_temp)] = action
            cyph_count += 1
        for cl in range(len(self.clusters)):
            for i in range(self.max_clusters_per_clusterer):
                if i < len(self.clusters[cl]):
                    enc_temp = np.zeros(one_hot_length)
                    enc_temp[cyph_count] = 1
                    cypher[cyph_count] = enc_temp
                    reverse_cypher[tuple(enc_temp)] = cyph_count
                    cyph_count += 1
        
        return cypher, reverse_cypher
    
    # def gen_cypher(self, max_depth):
        
    #     # NEEDS CHANGING FOR "a" -- will always just be one_hot_length of action_prims + cluster_depth

    #     cypher = {}
    #     reverse_cypher = {}
    #     cyph_count = 0 
    #     action_list = range(self.action_prims+self.current_depth)
        
    #     # generate the hot_encoding baseline.
        
    #     ## start of new
        
    #     one_hot_length = self.action_prims + max_depth
    #     for action in action_list:
    #         enc_temp = np.zeros(one_hot_length)
    #         enc_temp[cyph_count] = 1
    #         cypher[action] = enc_temp
    #         reverse_cypher[tuple(enc_temp)] = action
    #         cyph_count += 1
        
    #     return cypher, reverse_cypher


    def get_all_possible_action_combs(self): # This doesn't seem to be much faster
        cluster_len_dict = {}
        cluster_len_dict[0] = self.action_prims
        for clusterer_idx in range(len(self.clusters)):  # self.clusters is a list of clusters at each level
            cluster_len_dict[clusterer_idx + 1] = len(self.clusters[clusterer_idx])  # because first idx is prim
    
        apac_arr = []
        all_possible_action_combs = []
        
        for idx_key in range(self.current_depth + 1):
            cluster_possible_action_combs = []
            # Create the search list
            cluster_action_len = sum(cluster_len_dict[i] for i in range(idx_key + 1))
            
            if self.chain_length > 5:
                print("WE HAVEN'T IMPLEMENTED PAST chain_length=5 YET")
                continue
    
            # Generate all combinations using itertools.product
            for comb in product(range(cluster_action_len), repeat=self.chain_length):
                cluster_possible_action_combs.append([self.cyphers[idx_key][p_a] for p_a in comb])
            
            all_possible_action_combs.append(cluster_possible_action_combs)
            
            first = True
            for inner_list in cluster_possible_action_combs:
                stacked_array = np.hstack(inner_list)
                if first:
                    stacked_arrays = stacked_array
                    first = False
                else:
                    stacked_arrays = np.vstack((stacked_arrays, stacked_array))
            
            apac_arr_temp = np.array(stacked_arrays)
            apac_arr.append(apac_arr_temp)
        
        return all_possible_action_combs, apac_arr
        
    
    def get_clusters(self):
        # print(os.getcwd())
        
        clusters_dir = f"fracos_clusters/{self.args.env_id}/a"
        initiations = []
        fracos_policies = []
        best_clusters = []
        
        for i in range(0, self.args.current_depth):
            with open(clusters_dir + f"/{i}/init_args.pkl", "rb") as file:
                init_nn_args = pickle.load(file)
                best_clusters.append(init_nn_args[2])
                
                init_nn_state_dict = torch.load(clusters_dir + f"/{i}/initiation.pth")
                # load the init_nn
                init_nn = MultiClassClassifier(init_nn_args[0], init_nn_args[1])
                init_nn.load_state_dict(init_nn_state_dict)
                initiations.append(init_nn.to(device))
                
                fracos_policy = ProcgenModel2(self.args.env_id, self.envs, 15 + (i)*self.args.max_clusters_per_clusterer)
                
                file_path = clusters_dir + f"/{i}/policy.pth"
                fracos_policy.load_model(file_path)
                fracos_policies.append(fracos_policy)
        
        # return the clusterers and top clusters.
        return best_clusters, initiations, fracos_policies     

    

    def initial_search(self, state, dsc_state):
        
        #this needs a complete re-do. I'm not sure we even need the initial search ... 
        
        for i in range(self.args.current_depth+1):
            if self.vae:
                if not torch.is_tensor(state):
                    state = torch.tensor(state, dtype=torch.float32).to(device)
                    if "procgen" in self.env_id:
                        if state.shape[-1] == 3:
                            state = state.permute(2,0,1)
                            
                vae_path = f"vae_models/{self.env_id}/model.pth"
                state = torch.unsqueeze(state, 0)
                # search_state = search_state.permute(0, 3, 1, 2)
                search_state = self.get_encodings(state)
                search_state = np.squeeze(search_state)
            
            else:
                if torch.is_tensor(state):
                    search_state = state.cpu().numpy()
                else:
                    search_state = state
                    search_state = np.array(search_state)
                    
            action = self.action_prims + i # think check this
            
        
        # finish
        
        with torch.no_grad():
            # if "procgen" in self.env_id:
            #     if state.shape[0] == 3:
            #         dsc_state = state.permute(1,2,0)
            #         dsc_state = tuple(dsc_state.view(-1).tolist())
            #     else:
            #         dsc_state = tuple(state.view(-1).tolist())
            # else:
            #     dsc_state = tuple(state.cpu().numpy())
            
                
            self.discrete_search_cache[dsc_state] = {}
            clstr_a_count = self.action_prims
            
            if self.vae:
                if not torch.is_tensor(state):
                    state = torch.tensor(state, dtype=torch.float32).to(device)
                    if "procgen" in self.env_id:
                        if state.shape[-1] == 3:
                            state = state.permute(2,0,1)
                            
                vae_path = f"vae_models/{self.env_id}/model.pth"
                state = torch.unsqueeze(state, 0)
                # search_state = search_state.permute(0, 3, 1, 2)
                search_state = self.get_encodings(state)
                search_state = np.squeeze(search_state)
            
            else:
                if torch.is_tensor(state):
                    search_state = state.cpu().numpy()
                else:
                    search_state = state
                    search_state = np.array(search_state)
    
            for clstrr_idx in range(len(self.clusterers)):
                # clustrr_idx will now correspond to those in the 
                # all possible action combs, and we want to search through all.
                search_terms = []
    
                apac_arr = self.apac_arr[clstrr_idx]
                
                                    
                # we should be able to speed this up? # does this need to be done everytime? ahhh it does
                search_state_tile = np.tile(search_state, 
                                            (len(self.all_possible_action_combs[clstrr_idx]),1))
                
                search_terms = np.hstack((search_state_tile, apac_arr))
    
                # Search within our indicative clusterer
                if self.NN_cluster_search:
                    search_terms = torch.tensor(search_terms)
                    search_terms = search_terms.float()
                    search_terms = search_terms.to(device)
                    with torch.inference_mode():
                        predict_proba = self.clstrr_NNs[clstrr_idx](search_terms).squeeze()
                    # print("after preds = ", time.perf_counter()-NN_before)
                    cluster_labels = torch.softmax(predict_proba, dim=1).argmax(dim=1)
                    
                    ## We need this because we have been labelling them all as 
                    max_value = cluster_labels.max()
                    cluster_labels[cluster_labels == max_value] = -1
                    
                    # this will be in indexes of the clusters so we need to now turn them all back to their originals.
                    clusters_arr = np.array(self.clusters[clstrr_idx])
                    clusters_arr = np.append(clusters_arr, -1) # needed for the new way the clustering works.
                    
                    # cluster_labels = clusters_arr[cluster_labels.cpu()] # think this is correct .... 
                    cluster_labels = cluster_labels.cpu()
                    
                    # print("after softmax =", time.perf_counter()-NN_before)
                    # cluster_labels = cluster_labels.cpu()
                    # print("after to cpu =", time.perf_counter()-NN_before)
                    strengths = np.max(np.array(torch.softmax(predict_proba.cpu().detach(), dim=1).cpu()), axis=1)
                    
                    if self.args.debug:
                        print(clstrr_idx)
                        print_strengths(strengths, cluster_labels)
                    
                else:
                    cluster_labels, strengths = hdbscan.approximate_predict(self.clusterers[clstrr_idx], search_terms)
    
                cluster_labels = np.array(cluster_labels)
                
                # update to the discrete search?
                # need to use the cypher at the current depth for this
                
                
                for clstr_idx in range(len(self.clusters[clstrr_idx])):
                    cypher_action = self.cyphers[self.current_depth][clstr_a_count]
                    cypher_action = tuple(cypher_action)
                    clstr_a_count += 1
                    
                    action = self.reverse_cyphers[self.current_depth][cypher_action]
                    self.discrete_search_cache[dsc_state][action] = [None, None]
                    top_strength = 0
                    best_action_pair_match = [None, None]
                    if (self.clusters[clstrr_idx][clstr_idx] in cluster_labels):

                            
                        indexes = np.where(cluster_labels == self.clusters[clstrr_idx][clstr_idx])
                        
                        
                        for idx in indexes[0]:
                            c_strength = strengths[idx]
                            action_pair = self.all_possible_action_combs[clstrr_idx][idx]
                            if (c_strength > top_strength) & (c_strength >= 1-self.gen_strength):
                                top_strength = c_strength
                                best_action_pair_match = action_pair
                            
                    else:
                        pass
                                
                    final_best_action_pair_match = []
                    if best_action_pair_match[0] is not None:
                        for ba in best_action_pair_match:
                            # Turn back to a number
                            ba_n = self.reverse_cyphers[clstrr_idx][tuple(ba)]
                            # Turn into the correct cypher 
                            ba_c = self.cyphers[self.current_depth][ba_n]
                            final_best_action_pair_match.append(ba_c)
                    else: final_best_action_pair_match = best_action_pair_match
                    
                    self.discrete_search_cache[dsc_state][action] = final_best_action_pair_match
                        


    def get_value(self, x):
        pass
    

    # @numba.jit()
    def get_action_and_value(self, x, action=None, fracos_bias_factor=1):
        "Should be defined in unique functions"
        pass
