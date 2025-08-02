# CPU fallback implementation for noise generation
# Replaces the CUDA-only noise_cuda module for Apple Silicon compatibility

import torch
import numpy as np
import math

PHI = 1.61803398874989484820459 * 0.00001
PI = 3.14159265358979323846264 * 0.00001
THETA = (3.14159265358979323846264 / 4.0) * 0.00001
SQ2 = 1.41421356237309504880169 * 10000.0

def get_neighbour_offset(i, j):
    """Get neighbour offset for bilinear interpolation"""
    return (i >> j) & 1

def get_nearest_noise(position, seed, dim):
    """Generate nearest noise value"""
    d = 0.0
    
    for index_dim in range(dim):
        if index_dim == 0:
            a = PHI
        elif index_dim == 1:
            a = PI
        elif index_dim == 2:
            a = THETA
        else:
            a = PHI
            
        p = position[index_dim]
        p_floor = torch.floor(p)
        b = p_floor * (seed + PHI) - a
        d += b * b
    
    s = torch.sqrt(d + 1.0e-8)
    t = torch.tan(s) * SQ2
    noise = t - torch.floor(t)
    
    return noise

def get_bilinear_noise(position, seed, dim):
    """Generate bilinear interpolated noise"""
    noise = 0.0
    
    # Calculate bilinear noise
    for j in range(int(2**dim)):
        weight = 1.0
        
        # Calculate weights for interpolation
        for i in range(dim):
            lambda_val = (position[i] - 0.5) - torch.floor(position[i] - 0.5)
            offset = get_neighbour_offset(j, i)
            
            if offset == 0:
                weight = weight * (1 - lambda_val)
            else:
                weight = weight * lambda_val
        
        # Modify position for current neighbor
        for p in range(dim):
            offset = get_neighbour_offset(j, p)
            position[p] += offset - 0.5
        
        nearest_noise = get_nearest_noise(position, seed, dim)
        noise = noise + weight * nearest_noise
        
        # Restore position
        for q in range(dim):
            offset = get_neighbour_offset(j, q)
            position[q] -= offset - 0.5
    
    return noise

def forward(position, seed):
    """Forward pass - generate noise"""
    batch_size = position.size(0)
    dim = position.size(1)
    
    nearest_noise = torch.zeros(batch_size, dtype=position.dtype, device=position.device)
    bilinear_noise = torch.zeros(batch_size, dtype=position.dtype, device=position.device)
    
    for index in range(batch_size):
        current_position = position[index].clone()
        current_seed = seed[index]
        
        nearest_noise[index] = get_nearest_noise(current_position, current_seed, dim)
        bilinear_noise[index] = get_bilinear_noise(current_position, current_seed, dim)
    
    return torch.stack([nearest_noise, bilinear_noise], 0)

def backward(position, seed):
    """Backward pass - compute gradients"""
    batch_size = position.size(0)
    dim = position.size(1)
    
    d_position = torch.zeros_like(position)
    
    for index in range(batch_size):
        current_position = position[index].clone()
        current_seed = seed[index]
        
        for j in range(int(2**dim)):
            weight = 1.0
            d_weight = [1.0] * dim
            
            for i in range(dim):
                offset = get_neighbour_offset(j, i)
                lambda_val = (current_position[i] - 0.5) - torch.floor(current_position[i] - 0.5)
                
                if offset == 0:
                    weight = weight * (1 - lambda_val)
                else:
                    weight = weight * lambda_val
                
                # Calculate gradients with respect to each dim
                for p in range(dim):
                    pos = current_position[p] - 0.5
                    
                    if offset == 0:
                        if p == i:
                            d_weight[p] *= -1.0  # d_floor is 0
                        else:
                            d_weight[p] *= 1 - (pos - torch.floor(pos))
                    else:
                        if p != i:
                            d_weight[p] *= pos - torch.floor(pos)
            
            # Modify position for current neighbor
            for p in range(dim):
                offset = get_neighbour_offset(j, p)
                current_position[p] += offset - 0.5
            
            nearest_noise = get_nearest_noise(current_position, current_seed, dim)
            
            # Product rule: (weight * nearest)' = weight * d_nearest + d_weight[i] * nearest
            for i in range(dim):
                d_position[index][i] += d_weight[i] * nearest_noise
            
            # Restore position
            for q in range(dim):
                offset = get_neighbour_offset(j, q)
                current_position[q] -= offset - 0.5
    
    return d_position