"""
LibSignal CoLight Agent - Graph Attentional Network for Traffic Signal Control
8-head GAT with 64 hidden dimensions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class GATLayer(nn.Module):
    """Graph Attention Network Layer."""
    
    def __init__(self, in_features: int, out_features: int, num_heads: int = 8,
                 attention_dropout: float = 0.1, feature_dropout: float = 0.0):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.requested_out_features = out_features
        self.out_features = out_features
        self.num_heads = num_heads
        
        # Ensure projected features are divisible by num_heads for proper head allocation.
        # Keep the requested output width so downstream layers receive the expected dimension.
        if out_features % num_heads != 0:
            # Adjust out_features to be divisible by num_heads
            self.out_features = ((out_features // num_heads) + 1) * num_heads
            logger.info(f"Adjusted out_features from {out_features} to {self.out_features} to be divisible by {num_heads} heads")
        
        # Linear transformations
        self.W = nn.Parameter(torch.FloatTensor(in_features, self.out_features))
        self.a = nn.Parameter(torch.FloatTensor(2 * (self.out_features // num_heads), 1))
        
        # Dropout layers
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.feature_dropout = nn.Dropout(feature_dropout)

        # Last forward attention snapshot [num_nodes, num_nodes, num_heads]
        self.last_attention_heads: Optional[torch.Tensor] = None
        
        # Initialize parameters
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a)
    
    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            h: Node features [num_nodes, in_features]
            adj: Adjacency matrix [num_nodes, num_nodes]
            
        Returns:
            Updated node features [num_nodes, out_features * num_heads]
        """
        # Ensure h is 2D matrix
        if h.dim() == 1:
            h = h.unsqueeze(0)  # [1, in_features]
        
        # Ensure adj is 2D matrix
        if adj.dim() == 1:
            adj = adj.unsqueeze(0)  # [1, 1]
        
        num_nodes = h.size(0)
        features_per_head = self.out_features // self.num_heads
        
        # Guard against accidental shape drift between stacked GAT layers.
        if h.size(1) != self.in_features:
            if h.size(1) > self.in_features:
                h = h[:, :self.in_features]
            else:
                pad = torch.zeros((num_nodes, self.in_features - h.size(1)), device=h.device, dtype=h.dtype)
                h = torch.cat([h, pad], dim=1)

        # Linear transformation using matmul for broadcasting support
        Wh = torch.matmul(h, self.W)  # [num_nodes, out_features]
        
        # Debug logging
        logger.debug(f"GAT forward: num_nodes={num_nodes}, num_heads={self.num_heads}, features_per_head={features_per_head}")
        logger.debug(f"Wh shape: {Wh.shape}, Wh numel: {Wh.numel()}")
        logger.debug(f"Expected view shape: [{num_nodes}, {self.num_heads}, {features_per_head}] = {num_nodes * self.num_heads * features_per_head}")
        
        # Reshape to [num_nodes, num_heads, features_per_head]
        Wh = Wh.view(num_nodes, self.num_heads, features_per_head)  # [num_nodes, num_heads, features_per_head]
        
        # Apply feature dropout
        Wh = self.feature_dropout(Wh)
        
        # Attention mechanism
        a_input = torch.cat([Wh.repeat(1, 1, num_nodes).view(num_nodes * num_nodes, self.num_heads, features_per_head),
                           Wh.repeat(num_nodes, 1, 1).view(num_nodes * num_nodes, self.num_heads, features_per_head)], dim=2)
        # [num_nodes * num_nodes, num_heads, 2 * features_per_head]
        
        e = F.leaky_relu(torch.matmul(a_input, self.a).squeeze(2))  # [num_nodes * num_nodes, num_heads]
        e = e.view(num_nodes, num_nodes, self.num_heads)  # [num_nodes, num_nodes, num_heads]
        
        # Mask attention
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj.unsqueeze(2) > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)  # [num_nodes, num_nodes, num_heads]
        
        # Apply attention dropout
        attention = self.attention_dropout(attention)
        self.last_attention_heads = attention.detach().cpu()
        
        # Aggregate neighbors per attention head: i <- sum_j(alpha_ijh * Wh_jh)
        h_prime = torch.einsum("ijh,jhf->ihf", attention, Wh)  # [num_nodes, num_heads, features_per_head]

        # Preserve full hidden width by concatenating all heads per node.
        h_prime = h_prime.reshape(num_nodes, self.out_features)  # [num_nodes, projected_out_features]

        # Return the originally requested output width.
        if h_prime.size(1) > self.requested_out_features:
            h_prime = h_prime[:, :self.requested_out_features]
        elif h_prime.size(1) < self.requested_out_features:
            pad = torch.zeros((num_nodes, self.requested_out_features - h_prime.size(1)), device=h_prime.device, dtype=h_prime.dtype)
            h_prime = torch.cat([h_prime, pad], dim=1)
        
        return h_prime

class CoLightAgent(nn.Module):
    """
    CoLight Agent with dynamic GAT architecture.
    Number of attention heads can be configured (default: 5 based on CoLight paper).
    """
    
    def __init__(self, num_intersections: int = 5, num_phases: int = 4, 
                 hidden_dim: int = 64, num_heads: int = 5, device: str = "cuda",
                 attention_dropout: float = 0.1, feature_dropout: float = 0.0):
        super(CoLightAgent, self).__init__()
        
        self.num_intersections = num_intersections
        self.num_phases = num_phases
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.device = device
        self.latest_attention_heads: Optional[torch.Tensor] = None
        
        # Feature dimensions
        self.input_dim = 16  # queue_length, avg_speed, incoming_vehicles, etc.
        
        # GAT layers with dropout
        self.gat1 = GATLayer(self.input_dim, hidden_dim, num_heads, attention_dropout, feature_dropout)
        self.gat2 = GATLayer(hidden_dim, hidden_dim, num_heads, attention_dropout, feature_dropout)
        
        # Phase selection head
        self.phase_head = nn.Linear(hidden_dim, num_phases)
        
        # Value head for advantage actor-critic
        self.value_head = nn.Linear(hidden_dim, 1)
        
        # Move to device
        self.to(device)
        
        logger.info(f"CoLight Agent initialized: {num_intersections} intersections, "
                   f"{num_heads}-head GAT, {hidden_dim} hidden dim, device={device}")
    
    def forward(self, observation: Dict, adjacency: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            observation: Dictionary of intersection observations
            adjacency: Adjacency matrix [num_intersections, num_intersections]
            
        Returns:
            Dictionary with action logits and value estimates
        """
        # Build feature matrix
        features = self._build_features(observation)  # [num_intersections, input_dim]
        features = features.to(self.device)
        adjacency = self._normalize_adjacency(adjacency, features.size(0), features.dtype)
        
        # GAT layers
        h = F.relu(self.gat1(features, adjacency))
        h = F.relu(self.gat2(h, adjacency))
        self.latest_attention_heads = self.gat2.last_attention_heads
        
        # Phase selection
        phase_logits = self.phase_head(h)  # [num_intersections, num_phases]
        phase_probs = F.softmax(phase_logits, dim=1)
        
        # Value estimation
        values = self.value_head(h)  # [num_intersections, 1]
        
        return {
            "phase_logits": phase_logits,
            "phase_probs": phase_probs,
            "values": values
        }

    def _normalize_adjacency(self, adjacency: torch.Tensor, num_nodes: int, dtype: torch.dtype) -> torch.Tensor:
        """Ensure adjacency is square, binary, and self-connected for stable attention."""
        if adjacency is None or adjacency.dim() != 2:
            return torch.eye(num_nodes, device=self.device, dtype=dtype)

        adjacency = adjacency.to(self.device, dtype=dtype)
        if adjacency.size(0) != num_nodes or adjacency.size(1) != num_nodes:
            return torch.eye(num_nodes, device=self.device, dtype=dtype)

        adjacency = (adjacency > 0).to(dtype=dtype)
        adjacency.fill_diagonal_(1.0)
        return adjacency
    
    def _build_features(self, observation: Dict) -> torch.Tensor:
        """Build feature matrix from observations."""
        features = []
        
        for intersection_id in sorted(observation.keys()):
            obs = observation[intersection_id]
            
            # Feature vector: [queue_length, avg_speed, current_phase, incoming_vehicles, ...]
            feature_vec = [
                obs.get("queue_length", 0) / 20.0,  # Normalized
                obs.get("avg_speed", 0) / 15.0,  # Normalized
                obs.get("current_phase", 0) / 4.0,  # Normalized
                obs.get("incoming_vehicles", 0) / 15.0  # Normalized
            ]
            
            # Pad to input_dim
            while len(feature_vec) < self.input_dim:
                feature_vec.append(0.0)
            
            features.append(feature_vec[:self.input_dim])
        
        # Ensure 2D tensor even if only one intersection
        feature_tensor = torch.FloatTensor(features)
        if feature_tensor.dim() == 1:
            feature_tensor = feature_tensor.unsqueeze(0)
        
        return feature_tensor
    
    def select_action(self, observation: Dict, adjacency: torch.Tensor) -> Dict:
        """
        Select action using current policy.
        
        Args:
            observation: Dictionary of intersection observations
            adjacency: Adjacency matrix
            
        Returns:
            Dictionary with selected actions and log probabilities
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(observation, adjacency)
            phase_probs = output["phase_probs"]
            
            # Sample actions - use actual number of intersections from observation
            num_actual_intersections = len(observation)
            actions = []
            log_probs = []

            if num_actual_intersections == 0:
                return {
                    "actions": actions,
                    "log_probs": torch.empty(0, device=self.device),
                    "values": output["values"]
                }
            
            for i in range(num_actual_intersections):
                dist = torch.distributions.Categorical(phase_probs[i])
                action = dist.sample()
                log_prob = dist.log_prob(action)
                actions.append(action.item())
                log_probs.append(log_prob)
        
        return {
            "actions": actions,
            "log_probs": torch.stack(log_probs),
            "values": output["values"]
        }
    
    def get_action_values(self, observation: Dict, adjacency: torch.Tensor) -> Dict:
        """
        Get action values for training.
        
        Args:
            observation: Dictionary of intersection observations
            adjacency: Adjacency matrix
            
        Returns:
            Dictionary with action logits and values
        """
        self.train()
        output = self.forward(observation, adjacency)
        return output

    def predict_phases(self, observation: Dict, adjacency: torch.Tensor) -> Dict:
        """
        Deterministic phase prediction used for inference/testing automation.

        Returns:
            Dict with argmax phases per intersection and phase probabilities.
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(observation, adjacency)
            phase_probs = output["phase_probs"]
            phase_indices = torch.argmax(phase_probs, dim=1)

        return {
            "phases": phase_indices.detach().cpu().tolist(),
            "phase_probs": phase_probs.detach().cpu(),
            "values": output["values"].detach().cpu()
        }

    def get_latest_attention(self, aggregate_heads: bool = False) -> Optional[torch.Tensor]:
        """
        Get latest GAT attention weights from the most recent forward pass.

        Args:
            aggregate_heads: If True, average across heads and return [N, N].
                             If False, return [N, N, H].
        """
        if self.latest_attention_heads is None:
            return None

        if aggregate_heads:
            return self.latest_attention_heads.mean(dim=2)

        return self.latest_attention_heads

class CoLightAgentWarehouse:
    """Model warehouse for pre-trained CoLight agents."""
    
    @staticmethod
    def load_pretrained(model_path: str, device: str = "cuda") -> CoLightAgent:
        """Load pre-trained CoLight agent."""
        agent = CoLightAgent(device=device)
        
        if Path(model_path).exists():
            agent.load_state_dict(torch.load(model_path, map_location=device))
            logger.info(f"Loaded pre-trained agent from {model_path}")
        else:
            logger.warning(f"Pre-trained model not found at {model_path}, using random initialization")
        
        return agent
    
    @staticmethod
    def create_default_agent(device: str = "cuda") -> CoLightAgent:
        """Create default CoLight agent with standard architecture."""
        return CoLightAgent(
            num_intersections=5,
            num_phases=4,
            hidden_dim=64,
            num_heads=8,
            device=device
        )
