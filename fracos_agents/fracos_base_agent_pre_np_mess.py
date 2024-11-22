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

from utils.VAE_creation_fracos import VAE, VAE_procgen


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

class FraCOsAgent(nn.Module):
    def __init__(self, envs,
                 discrete_search_cache={}, args=None, top_only=False
                 ):
        
        super().__init__()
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
        self.clusterers, self.clusters, self.clstrr_NNs, \
            self.cyphers, self.reverse_cyphers = self.get_clusters()
            
        try:
            if args.traj_refac:
                self.traj_refac = True
            else:
                self.traj_refac = False
        except:
            self.traj_refac = False
        
        if args.top_only and self.current_depth > 0:
            self.total_action_dims = envs.single_action_space.n + len(self.clusters[-1])
        else:
            self.total_action_dims = envs.single_action_space.n + count_elements(self.clusters)
            
        self.all_unrestricted_actions = envs.single_action_space.n + count_elements(self.clusters)
            
        self.cypher, self.reverse_cypher = self.gen_cypher(self.current_depth)
        
        #### Below should be able to handle building from offline and running real time.
        try:
            self.cyphers[self.current_depth] = self.cypher
            self.reverse_cyphers[self.current_depth] = self.reverse_cypher
        except:
            self.cyphers.append(self.cypher)
            self.reverse_cyphers.append(self.reverse_cypher)
            
        self.all_possible_action_combs, self.apac_arr = self.get_all_possible_action_combs()
        
        self.vae = args.vae # now we can use this to do the encodings in the init search
        if self.vae:
            if "procgen" in self.env_id:
                vae_path = f"vae_models/{self.env_id}/model.pth"
                input_height = 64
                input_width = 64
                self.model = VAE_procgen(3, 20, input_height, input_width).to(device)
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
        
        ## end of new
        
        # for action in action_list:
        #     enc_temp = np.zeros(max_depth+1)
        #     enc_temp[0] = cyph_count + 1 
        #     cypher[action] = enc_temp
        #     reverse_cypher[tuple(enc_temp)] = action
        #     cyph_count += 1
        
        # cluster_list_count = 0 # we want non zero index
        # for cluster_list in self.clusters:
        #     cluster_count = 0 # we want non zero for each cluster
        #     for cluster in cluster_list:
        #         enc_temp = np.zeros(max_depth+1) # The +1 is because the first is prim
        #         enc_temp[cluster_list_count+1] = cluster_count+1
        #         cypher[cyph_count] = enc_temp
        #         reverse_cypher[tuple(enc_temp)] = cyph_count
                
        #         cyph_count += 1
        #         cluster_count += 1
            # cluster_list_count += 1
        
        return cypher, reverse_cypher
        
    
    def get_all_possible_action_combs(self):
        
        cluster_len_dict = {}
        cluster_len_dict[0] = self.action_prims
        for clusterer_idx in range(len(self.clusters)): # self.clusters is a list of clusters at each level
            cluster_len_dict[clusterer_idx+1] = len(self.clusters[clusterer_idx]) # because first idx is prim
        
        apac_arr = []
        all_possible_action_combs = []
        for idx_key in range(self.current_depth+1):
            cluster_possible_action_combs = []
            # create each search list
            
            cluster_action_len = 0
            for i in range(idx_key+1):
                cluster_action_len += cluster_len_dict[i]
            
            
            # it's been a long day, and my brain is too tired to find an elegant
            # solution to the mess below. Please feel free to fix it.
            
            # Need to loop over each level of clustering and add all possible to a list
            
            if self.chain_length == 2:
                for p_a1 in range(cluster_action_len):
                    for p_a2 in range(cluster_action_len):
                        p_ca1 = self.cyphers[idx_key][p_a1]
                        p_ca2 = self.cyphers[idx_key][p_a2]
                        cluster_possible_action_combs.append([p_ca1, p_ca2])
                        
            elif self.chain_length == 3:
                for p_a1 in range(cluster_action_len):
                    for p_a2 in range(cluster_action_len):
                        for p_a3 in range(cluster_action_len):
                            p_ca1 = self.cyphers[idx_key][p_a1]
                            p_ca2 = self.cyphers[idx_key][p_a2]
                            p_ca3 = self.cyphers[idx_key][p_a3]
                            cluster_possible_action_combs.append([p_ca1, p_ca2, p_ca3])
                            
                            
            elif self.chain_length == 4:
                for p_a1 in range(cluster_action_len):
                    for p_a2 in range(cluster_action_len):
                        for p_a3 in range(cluster_action_len):
                            for p_a4 in range(cluster_action_len):
                                p_ca1 = self.cyphers[idx_key][p_a1]
                                p_ca2 = self.cyphers[idx_key][p_a2]
                                p_ca3 = self.cyphers[idx_key][p_a3]
                                p_ca4 = self.cyphers[idx_key][p_a4]
                                cluster_possible_action_combs.append([p_ca1, p_ca2, p_ca3, p_ca4])
            
            elif self.chain_length == 5:
                for p_a1 in range(cluster_action_len):
                    for p_a2 in range(cluster_action_len):
                        for p_a3 in range(cluster_action_len):
                            for p_a4 in range(cluster_action_len):
                                for p_a5 in range(cluster_action_len):
                                    p_ca1 = self.cyphers[idx_key][p_a1]
                                    p_ca2 = self.cyphers[idx_key][p_a2]
                                    p_ca3 = self.cyphers[idx_key][p_a3]
                                    p_ca4 = self.cyphers[idx_key][p_a4]
                                    p_ca5 = self.cyphers[idx_key][p_a5]
                                    cluster_possible_action_combs.append([p_ca1, p_ca2, p_ca3, p_ca4, p_ca5])
            
            else:
                print("WE HAVEN'T IMPLEMENTED PAST chain_length=5 YET")
            
            all_possible_action_combs.append(cluster_possible_action_combs)
            
            first = True
            for inner_list in cluster_possible_action_combs:
                stacked_array = np.hstack(inner_list)
                if first:
                    stacked_arrays = stacked_array
                    first=False
                else:
                    stacked_arrays = np.vstack((stacked_arrays, stacked_array))
            apac_arr_temp = np.array(stacked_arrays)
            apac_arr.append(apac_arr_temp)
            
        return all_possible_action_combs, apac_arr
        
    def get_clusters(self):
        # print(os.getcwd())
        
        
        if self.style != "grid":
            cluster_dir = "fracos_clusters/{}/{}".format(self.env_id, self.style)
        else:
            cluster_dir = "fracos_clusters/{}".format(self.env_id)
            
            
        # check if exists and then make if not 
        if not os.path.exists(cluster_dir + "/clusters/"):
              os.makedirs(cluster_dir + "/clusters/")
              
        if not os.path.exists(cluster_dir + "/clusterers/"):
              os.makedirs(cluster_dir  + "/clusterers/")
        
        if not os.path.exists(cluster_dir  + "/other/"):
              os.makedirs(cluster_dir  + "/other/")
        
        if not os.path.exists(cluster_dir  + "/NNs/"):
              os.makedirs(cluster_dir  + "/NNs/")
              
        if not os.path.exists(cluster_dir  + "/NN_args/"):
              os.makedirs(cluster_dir  + "/NN_args/")
              
        if not os.path.exists(cluster_dir  + "/cluster_cyphers/"):
              os.makedirs(cluster_dir  + "/cluster_cyphers/")
              
        if not os.path.exists(cluster_dir  + "/cluster_reverse_cyphers/"):
              os.makedirs(cluster_dir  + "/cluster_reverse_cyphers/")
        
        
        # get all clustering saved
        clusters_path_list = os.listdir(cluster_dir  + "/clusters/")
        clusterers_path_list = os.listdir(cluster_dir  + "/clusterers/")
        clusterers_NN_path_list = os.listdir(cluster_dir  + "/NNs/")
        clusterers_NN_args_path_list = os.listdir(cluster_dir  + "/NN_args/")
        cluster_cyphers_path_list = os.listdir(cluster_dir  + "/cluster_cyphers/")
        cluster_reverse_cyphers_path_list = os.listdir(cluster_dir  + "/cluster_reverse_cyphers/")
        
        clusters_path_list.sort()
        clusterers_path_list.sort()
        clusterers_NN_path_list.sort()
        clusterers_NN_args_path_list.sort()
        cluster_cyphers_path_list.sort()
        cluster_reverse_cyphers_path_list.sort()
        
        # loop to get the clusters which are available.
        
        clusterers_list = [pickle.load(open(os.path.join(cluster_dir \
                            +  "/clusterers/", clusterer), "rb"))\
                               for clusterer in clusterers_path_list]
        
        clusters_list = [pickle.load(open(os.path.join(cluster_dir \
                             + "/clusters/", cluster), "rb"))\
                               for cluster in clusters_path_list]
        
        NNs_list = [torch.load(os.path.join(cluster_dir \
                             + "/NNs/", NN))\
                               for NN in clusterers_NN_path_list]
         
        
        NN_args_list = [pickle.load(open(os.path.join(cluster_dir \
                             + "/NN_args/", NN_args), "rb"))\
                               for NN_args in clusterers_NN_args_path_list]
            
            
        cypher_list = [pickle.load(open(os.path.join(cluster_dir \
                             + "/cluster_cyphers/", cyphers), "rb"))\
                               for cyphers in cluster_cyphers_path_list]
            
        reverse_cypher_list = [pickle.load(open(os.path.join(cluster_dir \
                             + "/cluster_reverse_cyphers/", r_cyphers), "rb"))\
                               for r_cyphers in cluster_reverse_cyphers_path_list]
        
        
        new_NN_list = []
        
        for i in range(len(NNs_list)):
            NN = torch_classifier(NN_args_list[i][0], NN_args_list[i][1])
            NN.load_state_dict(torch.load(os.path.join(cluster_dir \
                                +  "/NNs/", clusterers_NN_path_list[i])))
            NN.to(device)
            for param in NN.parameters():
                param.grad = None
            NN.eval()
            new_NN_list.append(NN)
                
        
        
        
        new_clusters_list = []
        for cl in clusters_list:
            if len(cl) > self.max_clusters_per_clusterer:
                cl = cl[:self.max_clusters_per_clusterer]
            new_clusters_list.append(cl)
        
        # return the clusterers and top clusters.
        return clusterers_list[:self.current_depth], \
            new_clusters_list[:self.current_depth], \
                    new_NN_list[:self.current_depth], \
                        cypher_list[:self.current_depth+1], \
                            reverse_cypher_list[:self.current_depth+1] 
                        
    
    
    def initial_search(self, state):
        with torch.no_grad():
            if "procgen" in self.env_id:
                if state.shape[0] == 3:
                    dsc_state = state.permute(1,2,0)
                    dsc_state = tuple(dsc_state.view(-1).tolist())
                else:
                    dsc_state = tuple(state.view(-1).tolist())
            else:
                dsc_state = tuple(state.cpu().numpy())
                
            self.discrete_search_cache[dsc_state] = {}
            clstr_a_count = self.action_prims
    
            for clstrr_idx in range(len(self.clusterers)):
                # clustrr_idx will now correspond to those in the 
                # all possible action combs, and we want to search through all.
                search_terms = []
    
                apac_arr = self.apac_arr[clstrr_idx]
                
                if torch.is_tensor(state):
                    search_state = state.cpu().numpy()
                else:
                    search_state = state
                    search_state = np.array(search_state)
                
                if self.vae:
                    search_state = torch.tensor(search_state, dtype=torch.float32).to(device)
                    vae_path = f"vae_models/{self.env_id}/model.pth"
                    search_state = torch.unsqueeze(search_state, 0)
                    # search_state = search_state.permute(0, 3, 1, 2)
                    search_state = self.get_encodings(search_state)
                    search_state = np.squeeze(search_state)
                                    
                # we should be able to speed this up?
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
