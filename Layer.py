import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import GATConv
from torch.nn import Parameter
import math
import warnings
import gc

warnings.filterwarnings('ignore')


class MultiGPUWrapper:
    """Wrapper for multi-GPU training support"""

    def __init__(self, device_ids=None):
        """
        Initialize multi-GPU wrapper

        Args:
            device_ids: List of GPU device IDs to use
        """
        self.device_ids = device_ids or [0]
        self.primary_device = f'cuda:{self.device_ids[0]}' if torch.cuda.is_available() else 'cpu'

    def wrap_model(self, model):
        """
        Wrap model for multi-GPU training

        Args:
            model: PyTorch model to wrap

        Returns:
            Wrapped model (DataParallel if multiple GPUs, otherwise original)
        """
        # Move model to primary device first
        model = model.to(self.primary_device)

        # Only use DataParallel if we have multiple GPUs
        if len(self.device_ids) > 1 and torch.cuda.is_available():
            # Check if all device IDs are valid
            available_gpus = torch.cuda.device_count()
            valid_ids = [i for i in self.device_ids if i < available_gpus]

            if len(valid_ids) > 1:
                print(f"Using DataParallel with GPUs: {valid_ids}")
                model = nn.DataParallel(model, device_ids=valid_ids)
            else:
                print(f"Only one valid GPU found, not using DataParallel")

        return model

    def prepare_input(self, data):
        """
        Prepare input data for multi-GPU training

        Args:
            data: Input data (tensor, list of tensors, or dict of tensors)

        Returns:
            Data moved to appropriate device
        """
        if isinstance(data, torch.Tensor):
            return data.to(self.primary_device)
        elif isinstance(data, (list, tuple)):
            return [self.prepare_input(d) for d in data]
        elif isinstance(data, dict):
            return {k: self.prepare_input(v) for k, v in data.items()}
        else:
            return data


class GraphAttentionLayer(nn.Module):
    """
    Simple Graph Attention Layer with stability improvements
    """

    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat
        self.eps = 1e-8  # For numerical stability

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        Wh = torch.mm(h, self.W)
        e = self._prepare_attentional_mechanism_input(Wh)

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        e = Wh1 + Wh2.T
        return self.leakyrelu(e)

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'


class MultiHeadGATLayer(nn.Module):
    """Multi-head GAT layer with improved stability and efficiency"""

    def __init__(self, in_dim, out_dim, num_heads=8, dropout=0.6, alpha=0.2,
                 residual=True, layer_norm=True):
        super(MultiHeadGATLayer, self).__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.residual = residual
        self.layer_norm = layer_norm

        # Multi-head attention layers
        self.attention_heads = nn.ModuleList([
            GATConv(in_dim, out_dim, dropout=dropout, negative_slope=alpha)
            for _ in range(num_heads)
        ])

        # Optional residual connection
        if residual and in_dim != out_dim * num_heads:
            self.residual_proj = nn.Linear(in_dim, out_dim * num_heads)
        else:
            self.residual_proj = None

        # Optional layer normalization
        if layer_norm:
            self.norm = nn.LayerNorm(out_dim * num_heads)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        # Multi-head attention
        head_outputs = []
        for att_head in self.attention_heads:
            head_out = att_head(x, edge_index)
            head_outputs.append(head_out)

        # Concatenate all heads
        x_new = torch.cat(head_outputs, dim=1)

        # Residual connection
        if self.residual:
            if self.residual_proj is not None:
                x_res = self.residual_proj(x)
            else:
                x_res = x
            x_new = x_new + x_res

        # Layer normalization
        if self.layer_norm:
            x_new = self.norm(x_new)

        # Dropout
        x_new = self.dropout(x_new)

        return x_new


class TaskSpecificAttention(nn.Module):
    """Task-specific attention mechanism"""

    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super(TaskSpecificAttention, self).__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Ensure x has 3 dimensions (batch, seq, features)
        if x.dim() == 2:
            x = x.unsqueeze(0)  # Add batch dimension

        # Self-attention
        attn_output, _ = self.attention(x, x, x)

        # Add & Norm
        x = self.norm(x + self.dropout(attn_output))

        # Remove batch dimension if we added it
        if x.size(0) == 1:
            x = x.squeeze(0)

        return x


class EnhancedTaskDecoder(nn.Module):
    """Enhanced task-specific decoder with skip connections"""

    def __init__(self, in_dim, hidden_dim, dropout=0.3):
        super(EnhancedTaskDecoder, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.norm2 = nn.LayerNorm(hidden_dim // 2)
        self.dropout2 = nn.Dropout(dropout * 0.8)

        self.fc3 = nn.Linear(hidden_dim // 2, hidden_dim // 4)
        self.norm3 = nn.LayerNorm(hidden_dim // 4)
        self.dropout3 = nn.Dropout(dropout * 0.6)

        # Skip connection
        self.skip = nn.Linear(in_dim, hidden_dim // 4)

        self.fc_out = nn.Linear(hidden_dim // 4, 1)

    def forward(self, x):
        # Main path
        out = F.relu(self.norm1(self.fc1(x)))
        out = self.dropout1(out)

        out = F.relu(self.norm2(self.fc2(out)))
        out = self.dropout2(out)

        out = F.relu(self.norm3(self.fc3(out)))
        out = self.dropout3(out)

        # Add skip connection
        skip_out = self.skip(x)
        out = out + skip_out

        return self.fc_out(out)


class DMGLMD(nn.Module):
    """
    Dual-View Multi-Task Graph Attention Network with RL enhancements and stability improvements
    """

    def __init__(self, args, n_lnc, n_dis, n_mi, use_rl=True):
        super(DMGLMD, self).__init__()
        self.args = args
        self.use_rl = use_rl
        self.eps = 1e-8  # Numerical stability
        self.edge_index_cache = {}
        self.cache_size_limit = 10

        # Entity counts
        self.n_lnc = n_lnc
        self.n_dis = n_dis
        self.n_mi = n_mi
        self.num_entities = n_lnc + n_dis + n_mi

        # Architecture parameters
        self.in_dim = args.in_dim
        self.hid_dim = args.hid_dim
        self.out_dim = args.out_dim
        self.decoder1 = args.decoder1
        self.dropout = args.dropout

        # Ensure embeddings match expected dimensions
        self.embedding_dim = self.in_dim

        # GAT parameters
        self.use_gat = args.use_gat
        self.gat_heads = args.gat_heads if self.use_gat else 1
        self.gat_layers = args.gat_layers if self.use_gat else 2
        self.combine_alpha = args.combine_alpha

        # Additional features
        self.use_residual = getattr(args, 'use_residual', True)
        self.use_layer_norm = getattr(args, 'use_layer_norm', True)

        # Initialize embeddings
        self._init_embeddings()

        # Build network architecture
        self._build_network()

        # RL components - MUST be initialized BEFORE reset_parameters
        if self.use_rl:
            self._init_rl_components()

        # Initialize parameters
        self.reset_parameters()

    def _init_embeddings(self):
        """Initialize entity embeddings with correct dimensions"""
        self.lnc_embeddings = nn.Parameter(torch.randn(self.n_lnc, self.in_dim) * 0.01)
        self.dis_embeddings = nn.Parameter(torch.randn(self.n_dis, self.in_dim) * 0.01)
        self.mi_embeddings = nn.Parameter(torch.randn(self.n_mi, self.in_dim) * 0.01)

        # Optional: learnable projection if dimensions don't match
        if self.in_dim != self.hid_dim:
            self.input_projection = nn.Linear(self.in_dim, self.hid_dim)
        else:
            self.input_projection = nn.Identity()

    def _build_network(self):
        """Build the network architecture with stability features"""
        # GAT layers for structure view
        gat_input_dim = self.hid_dim if hasattr(self,
                                                'input_projection') and self.in_dim != self.hid_dim else self.in_dim

        if self.use_gat:
            self.gat_layers_s = nn.ModuleList()
            in_channels = gat_input_dim

            for i in range(self.gat_layers):
                out_channels = self.hid_dim if i < self.gat_layers - 1 else self.out_dim
                # Ensure dimensions are divisible by number of heads
                if out_channels % self.gat_heads != 0:
                    out_channels = (out_channels // self.gat_heads) * self.gat_heads
                self.gat_layers_s.append(
                    MultiHeadGATLayer(
                        in_channels,
                        out_channels // self.gat_heads,
                        num_heads=self.gat_heads,
                        dropout=self.dropout,
                        residual=self.use_residual,
                        layer_norm=self.use_layer_norm
                    )
                )
                in_channels = out_channels

        # GAT layers for feature view
        if self.use_gat:
            self.gat_layers_f = nn.ModuleList()
            in_channels = gat_input_dim

            for i in range(self.gat_layers):
                out_channels = self.hid_dim if i < self.gat_layers - 1 else self.out_dim
                # Ensure dimensions are divisible by number of heads
                if out_channels % self.gat_heads != 0:
                    out_channels = (out_channels // self.gat_heads) * self.gat_heads
                self.gat_layers_f.append(
                    MultiHeadGATLayer(
                        in_channels,
                        out_channels // self.gat_heads,
                        num_heads=self.gat_heads,
                        dropout=self.dropout,
                        residual=self.use_residual,
                        layer_norm=self.use_layer_norm
                    )
                )
                in_channels = out_channels

        # View combination layer - accepts 4*out_dim (2*out_dim from each view)
        self.combine_layer = nn.Sequential(
            nn.Linear(self.out_dim * 4, self.out_dim),
            nn.LayerNorm(self.out_dim) if self.use_layer_norm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(self.dropout)
        )

        # Task-specific decoders
        self._build_decoders()

        # Additional stability layers
        self.gradient_checkpointing = getattr(self.args, 'gradient_checkpointing', False)

    def _build_decoders(self):
        """Build task-specific decoders with proper initialization"""
        if not hasattr(self, 'decoder1'):
            self.decoder1 = 256

        # Shared decoder layers
        self.shared_decoder = nn.Sequential(
            nn.Linear(self.out_dim, self.decoder1),
            nn.LayerNorm(self.decoder1) if self.use_layer_norm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.decoder1, self.decoder1 // 2),
            nn.LayerNorm(self.decoder1 // 2) if self.use_layer_norm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(self.dropout)
        )

        # Task-specific heads
        self.lda_head = nn.Linear(self.decoder1 // 2, 1)
        self.mda_head = nn.Linear(self.decoder1 // 2, 1)
        self.lmi_head = nn.Linear(self.decoder1 // 2, 1)

        # Initialize with small values for stability
        for head in [self.lda_head, self.mda_head, self.lmi_head]:
            nn.init.normal_(head.weight, mean=0.0, std=0.01)
            if head.bias is not None:
                nn.init.zeros_(head.bias)

    def _init_rl_components(self):
        """Initialize RL-specific components with proper dimensions"""
        # RL state encoder: encodes 5-dim state to rl_state_dim
        rl_state_dim = 32
        self.rl_state_encoder = nn.Sequential(
            nn.Linear(5, rl_state_dim),
            nn.ReLU(),
            nn.Linear(rl_state_dim, rl_state_dim)
        )

        # RL state projector: projects rl_state_dim to out_dim
        # This ensures RL features can be added to node representations
        self.rl_projector = nn.Linear(rl_state_dim, self.out_dim)

        # Initialize RL components with Xavier initialization
        for module in [self.rl_state_encoder, self.rl_projector]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

        print(f"RL components initialized: encoder={rl_state_dim}d, projector={rl_state_dim}->{self.out_dim}")

        # Hyperparameter embeddings for RL
        self.hp_embedding = nn.Parameter(torch.randn(5, 32))

        # Adaptive components
        self.adaptive_dropout = nn.Dropout(p=self.dropout)
        self.task_attention_weights = nn.Parameter(torch.ones(3) / 3)  # For 3 tasks

    def reset_parameters(self):
        """Initialize parameters with RL-aware strategies"""
        for name, param in self.named_parameters():
            if param.requires_grad:
                if 'weight' in name:
                    # Check dimensionality before applying kaiming
                    if param.dim() >= 2:
                        nn.init.kaiming_normal_(param, mode='fan_out', nonlinearity='relu')
                    else:
                        # For 1D weights, use normal initialization
                        nn.init.normal_(param, mean=0, std=0.01)
                elif 'bias' in name:
                    nn.init.zeros_(param)
                elif 'embedding' in name:
                    nn.init.normal_(param, mean=0, std=0.01)
                elif any(rl_term in name for rl_term in ['alpha', 'beta', 'gamma']):
                    # RL-specific parameters
                    if param.dim() >= 2:
                        nn.init.xavier_uniform_(param)
                    else:
                        nn.init.uniform_(param, a=0.0, b=1.0)
                else:
                    # Default initialization for other parameters
                    if param.dim() >= 2:
                        nn.init.xavier_normal_(param)
                    else:
                        nn.init.normal_(param, mean=0, std=0.01)

    def get_node_features(self):
        """Get all node features concatenated"""
        return torch.cat([self.lnc_embeddings, self.dis_embeddings, self.mi_embeddings], dim=0)

    def get_edge_index_sparse(self, adj_matrix, threshold=None, graph_type='structure'):
        """Cached edge index computation with validation - handles sparse tensors"""
        cache_key = (id(adj_matrix), threshold, graph_type)

        if cache_key in self.edge_index_cache:
            return self.edge_index_cache[cache_key]

        device = adj_matrix.device

        # Handle sparse tensors
        if hasattr(adj_matrix, '_indices') and hasattr(adj_matrix, '_values'):
            # PyTorch sparse COO tensor
            indices = adj_matrix._indices()
            values = adj_matrix._values()

            if threshold is not None:
                # Apply threshold to values
                mask = values > threshold
                filtered_indices = indices[:, mask]
                edge_index = filtered_indices
            else:
                edge_index = indices

            # Ensure we have edges
            if edge_index.size(1) == 0:
                print(f"Warning: No edges found for {graph_type} with threshold {threshold}")
                edge_index = torch.tensor([[0], [0]], device=device, dtype=torch.long)

        else:
            # Dense tensor
            if threshold is not None:
                adj_matrix_thresholded = (adj_matrix > threshold).float() * adj_matrix
            else:
                adj_matrix_thresholded = adj_matrix

            edge_indices = torch.nonzero(adj_matrix_thresholded, as_tuple=False)

            if edge_indices.numel() == 0:
                print(f"Warning: No edges found for {graph_type} with threshold {threshold}")
                edge_index = torch.tensor([[0], [0]], device=device, dtype=torch.long)
            else:
                edge_index = edge_indices.t().contiguous()

        # Validate edge indices
        if edge_index.size(1) > 0:
            max_idx = edge_index.max().item()
            if max_idx >= adj_matrix.size(0):
                print(
                    f"Warning: Invalid edge indices detected. Max index: {max_idx}, Matrix size: {adj_matrix.size(0)}")
                valid_mask = (edge_index[0] < adj_matrix.size(0)) & (edge_index[1] < adj_matrix.size(0))
                edge_index = edge_index[:, valid_mask]

                if edge_index.size(1) == 0:
                    edge_index = torch.tensor([[0], [0]], device=device, dtype=torch.long)

        # Cache the result
        self.edge_index_cache[cache_key] = edge_index
        if len(self.edge_index_cache) > self.cache_size_limit:
            first_key = next(iter(self.edge_index_cache))
            del self.edge_index_cache[first_key]

        return edge_index

    def _gat_forward(self, node_features, edge_index, gat_layers):
        """Forward pass through GAT layers with gradient checkpointing option"""
        h = node_features

        for i, gat_layer in enumerate(gat_layers):
            if self.training and self.gradient_checkpointing and i > 0:
                # Use gradient checkpointing for memory efficiency
                h = torch.utils.checkpoint.checkpoint(gat_layer, h, edge_index)
            else:
                h = gat_layer(h, edge_index)

        return h

    def forward(self, data_s, data_f, idx=None, task_type=None,
                current_performance=0.5, rl_enhanced=False):
        """Enhanced forward pass with proper edge feature extraction"""
        device = next(self.parameters()).device

        # Ensure graph data is on correct device
        if data_s.device != device:
            data_s = data_s.to(device)
        if data_f.device != device:
            data_f = data_f.to(device)

        # Get node features
        node_features = self.get_node_features()
        # Apply input projection if dimensions don't match
        if hasattr(self, 'input_projection'):
            node_features = self.input_projection(node_features)

        # Process structure view
        edge_index_s = self.get_edge_index_sparse(
            data_s,
            threshold=self.args.structure_edge_threshold if hasattr(self.args, 'structure_edge_threshold') else None,
            graph_type='structure'
        )

        if self.use_gat:
            h_s = self._gat_forward(node_features, edge_index_s, self.gat_layers_s)
        else:
            h_s = node_features

        # Process feature view
        edge_index_f = self.get_edge_index_sparse(
            data_f,
            threshold=self.args.feature_edge_threshold if hasattr(self.args, 'feature_edge_threshold') else None,
            graph_type='feature'
        )

        if self.use_gat:
            h_f = self._gat_forward(node_features, edge_index_f, self.gat_layers_f)
        else:
            h_f = node_features

        # Extract edge features based on provided indices
        if idx is not None:
            # idx should be a list of [source_indices, target_indices]
            if isinstance(idx, list) and len(idx) == 2:
                src_indices = idx[0].to(device) if hasattr(idx[0], 'to') else torch.tensor(idx[0], device=device)
                dst_indices = idx[1].to(device) if hasattr(idx[1], 'to') else torch.tensor(idx[1], device=device)

                # Ensure indices are long type
                src_indices = src_indices.long()
                dst_indices = dst_indices.long()

                # Extract node features for source and destination nodes
                h_s_src = h_s[src_indices]  # [batch_size, out_dim]
                h_s_dst = h_s[dst_indices]  # [batch_size, out_dim]
                h_f_src = h_f[src_indices]  # [batch_size, out_dim]
                h_f_dst = h_f[dst_indices]  # [batch_size, out_dim]

                # Concatenate all features
                h_s_edge = torch.cat([h_s_src, h_s_dst], dim=1)  # [batch_size, 2*out_dim]
                h_f_edge = torch.cat([h_f_src, h_f_dst], dim=1)  # [batch_size, 2*out_dim]
                h_combined = self.combine_layer(
                    torch.cat([h_s_edge, h_f_edge], dim=1))  # Input: [batch_size, 4*out_dim]

            else:
                # Fallback for different idx format
                if hasattr(idx, 'shape') and len(idx.shape) == 1:
                    # Single index array - assume it's node indices
                    h_s_batch = h_s[idx]
                    h_f_batch = h_f[idx]
                    h_combined = self.combine_layer(torch.cat([h_s_batch, h_f_batch], dim=1))
                else:
                    raise ValueError(
                        f"Unexpected idx format: {type(idx)}, shape: {idx.shape if hasattr(idx, 'shape') else 'N/A'}")

            # RL-enhanced processing
            if self.use_rl and rl_enhanced:
                h_combined = self._apply_rl_enhancements(h_combined, current_performance)

            # Shared decoder
            h_decoded = self.shared_decoder(h_combined)  # [batch_size, decoder1//2]

            # Task-specific predictions
            if task_type is not None:
                # Ensure task_type is on correct device
                if hasattr(task_type, 'to'):
                    task_type = task_type.to(device)

                batch_size = h_decoded.size(0)
                outputs = torch.zeros(batch_size, 1, device=device)

                # Process each task
                for task_id in range(3):  # LDA, MDA, LMI
                    task_mask = (task_type == task_id)
                    if task_mask.any():
                        task_features = h_decoded[task_mask]

                        if task_id == 0:
                            task_output = self.lda_head(task_features)
                        elif task_id == 1:
                            task_output = self.mda_head(task_features)
                        else:
                            task_output = self.lmi_head(task_features)

                        # Clip outputs for stability
                        task_output = torch.clamp(task_output, min=-10, max=10)
                        outputs[task_mask] = task_output

                return outputs.squeeze(-1)  # Return [batch_size] tensor
            else:
                # Return all predictions
                lda_out = self.lda_head(h_decoded)
                mda_out = self.mda_head(h_decoded)
                lmi_out = self.lmi_head(h_decoded)

                # Clip outputs
                lda_out = torch.clamp(lda_out, min=-10, max=10)
                mda_out = torch.clamp(mda_out, min=-10, max=10)
                lmi_out = torch.clamp(lmi_out, min=-10, max=10)

                return lda_out, mda_out, lmi_out
        else:
            # Return node embeddings
            return h_s, h_f

    def _extract_embeddings(self, h, idx):
        """Extract embeddings for specific indices (handles list of indices)"""
        if isinstance(idx, list):
            embeddings = []
            for indices in idx:
                if len(indices) > 0:
                    embeddings.append(h[indices])
            if embeddings:
                return torch.cat(embeddings, dim=0)
            else:
                return torch.zeros(0, h.size(1), device=h.device)
        else:
            return h[idx]

    def _apply_rl_enhancements(self, h, current_performance):
        """Apply RL-based enhancements to hidden representations

        The RL state encodes current training dynamics (performance, hyperparameters, etc.)
        and is projected into the same space as node features, then added as a residual.

        Args:
            h: Hidden features [num_entities, out_dim]
            current_performance: Current model performance (scalar, 0-1)

        Returns:
            Enhanced hidden features [num_entities, out_dim]
        """
        if not self.use_rl or not hasattr(self, 'rl_state_encoder') or not hasattr(self, 'rl_projector'):
            return h

        if self.rl_state_encoder is None or self.rl_projector is None:
            return h

        batch_size, hidden_dim = h.shape

        # Create RL state vector capturing current training state
        # Features: [performance, dropout, combine_alpha, epoch_progress, grad_norm]
        rl_state_vector = torch.tensor([
            float(current_performance),  # Model performance [0, 1]
            float(self.dropout),  # Current dropout rate
            float(self.combine_alpha),  # Graph combination weight
            0.0,  # Epoch progress (can be updated dynamically)
            0.1  # Gradient norm (can be updated dynamically)
        ], dtype=torch.float32, device=h.device)

        # Encode RL state to a latent representation
        # Shape: [5] -> [rl_state_dim]
        rl_state_encoded = self.rl_state_encoder(rl_state_vector)

        # Project RL state to match node feature dimension
        # Shape: [rl_state_dim] -> [hidden_dim]
        rl_state_projected = self.rl_projector(rl_state_encoded)

        # Broadcast to all entities in batch
        # Shape: [hidden_dim] -> [batch_size, hidden_dim]
        rl_state_broadcasted = rl_state_projected.unsqueeze(0).expand(batch_size, -1)

        # Apply as weak residual connection (10% weight)
        # This gently guides the representations based on training state
        h_enhanced = h + 0.1 * rl_state_broadcasted

        return h_enhanced

    def get_rl_state_info(self):
        """Get current RL state information for monitoring"""
        if not self.use_rl:
            return {}

        info = {
            'use_rl': self.use_rl,
            'dropout': self.dropout,
            'combine_alpha': self.combine_alpha,
            'has_rl_encoder': hasattr(self, 'rl_state_encoder') and self.rl_state_encoder is not None,
            'has_rl_projector': hasattr(self, 'rl_projector') and self.rl_projector is not None,
        }

        if hasattr(self, 'rl_state_encoder') and self.rl_state_encoder is not None:
            # Count RL parameters
            rl_params = sum(p.numel() for p in self.rl_state_encoder.parameters())
            if hasattr(self, 'rl_projector') and self.rl_projector is not None:
                rl_params += sum(p.numel() for p in self.rl_projector.parameters())
            info['rl_parameters'] = rl_params

        return info

    def apply_rl_hyperparameters(self, hyperparams):
        """Apply RL-suggested hyperparameters

        Args:
            hyperparams: Dictionary with keys like 'dropout', 'combine_alpha', etc.
        """
        if 'dropout' in hyperparams:
            new_dropout = float(hyperparams['dropout'])
            # Update all dropout layers
            for module in self.modules():
                if isinstance(module, nn.Dropout):
                    module.p = new_dropout
            self.dropout = new_dropout

        if 'gat_heads' in hyperparams and self.use_gat:
            # Note: Changing GAT heads requires architecture change
            # Store for next model initialization
            self.suggested_gat_heads = int(hyperparams['gat_heads'])

        if 'combine_alpha' in hyperparams:
            self.combine_alpha = float(hyperparams['combine_alpha'])

        if self.use_rl:
            print(f"Applied RL hyperparameters: dropout={self.dropout:.3f}, "
                  f"combine_alpha={self.combine_alpha:.3f}")

    def get_rl_state_info_detailed(self):
        """Get detailed state information for RL agent"""
        state_info = {
            'dropout': self.dropout,
            'gat_heads': self.gat_heads,
            'combine_alpha': self.combine_alpha,
            'grad_norm': self._get_gradient_norm(),
            'param_norm': self._get_parameter_norm(),
            'num_edges_s': len(self.edge_index_cache) if self.edge_index_cache else 0,
            'cache_size': len(self.edge_index_cache)
        }
        return state_info

    def _get_gradient_norm(self):
        """Calculate total gradient norm"""
        total_norm = 0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        return total_norm ** 0.5

    def _get_parameter_norm(self):
        """Calculate total parameter norm"""
        total_norm = 0
        for p in self.parameters():
            param_norm = p.data.norm(2)
            total_norm += param_norm.item() ** 2
        return total_norm ** 0.5

    def clear_cache(self):
        """Clear edge index cache to free memory"""
        self.edge_index_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class SimpleNN(nn.Module):
    """Simple neural network baseline for comparison"""

    def __init__(self, in_dim, hid_dim, out_dim, dropout=0.5):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.fc2 = nn.Linear(hid_dim, hid_dim // 2)
        self.fc3 = nn.Linear(hid_dim // 2, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


class TaskSpecificDecoder(nn.Module):
    """Task-specific decoder module with enhanced features"""

    def __init__(self, in_dim, hid_dim, dropout=0.5, use_layer_norm=True):
        super(TaskSpecificDecoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim) if use_layer_norm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim // 2),
            nn.LayerNorm(hid_dim // 2) if use_layer_norm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim // 2, 1)
        )

        # Initialize final layer with small values
        final_layer = self.decoder[-1]
        nn.init.normal_(final_layer.weight, mean=0.0, std=0.01)
        if final_layer.bias is not None:
            nn.init.zeros_(final_layer.bias)

    def forward(self, x):
        return self.decoder(x)


class AttentionPooling(nn.Module):
    """Attention-based pooling layer"""

    def __init__(self, in_dim, temperature=1.0):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Linear(in_dim, 1)
        self.temperature = temperature

    def forward(self, x, mask=None):
        # x shape: (batch_size, num_nodes, in_dim)
        scores = self.attention(x) / self.temperature  # (batch_size, num_nodes, 1)

        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-1), -1e9)

        weights = F.softmax(scores, dim=1)  # (batch_size, num_nodes, 1)
        pooled = torch.sum(x * weights, dim=1)  # (batch_size, in_dim)

        return pooled, weights.squeeze(-1)


class GraphNorm(nn.Module):
    """Graph normalization layer"""

    def __init__(self, num_features, eps=1e-5):
        super(GraphNorm, self).__init__()
        self.eps = eps
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, batch=None):
        if batch is None:
            # Global normalization
            mean = x.mean()
            var = x.var()
        else:
            # Batch-wise normalization
            batch_size = batch.max().item() + 1
            mean = torch.zeros(batch_size, device=x.device)
            var = torch.zeros(batch_size, device=x.device)

            for i in range(batch_size):
                mask = (batch == i)
                mean[i] = x[mask].mean()
                var[i] = x[mask].var()

            mean = mean[batch]
            var = var[batch]

        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight * x_norm + self.bias


# Factory for creating models with RL enhancements
class RLEnhancedModelFactory:
    """Factory for creating models with RL enhancements"""

    @staticmethod
    def create_model(model_type, args, n_lnc, n_dis, n_mi, rl_config=None):
        """Create a model with optional RL enhancements"""
        use_rl = rl_config.get('use_rl', True) if rl_config else True

        if model_type == 'DMGLMD':
            model = DMGLMD(args, n_lnc, n_dis, n_mi, use_rl=use_rl)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Apply RL configuration if provided
        if rl_config and use_rl:
            if 'initial_hyperparams' in rl_config:
                model.apply_rl_hyperparameters(rl_config['initial_hyperparams'])

        return model


# Utility functions
def get_model_summary(model, sample_input=None):
    """Get model summary including parameter count"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary = {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_type': model.__class__.__name__,
        'use_gat': getattr(model, 'use_gat', False),
        'gat_heads': getattr(model, 'gat_heads', 0),
        'gat_layers': getattr(model, 'gat_layers', 0),
        'use_rl': getattr(model, 'use_rl', False)
    }

    # Add layer information
    layer_info = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d, GATConv)):
            layer_info.append({
                'name': name,
                'type': module.__class__.__name__,
                'parameters': sum(p.numel() for p in module.parameters())
            })

    summary['layers'] = layer_info

    return summary


def test_model_stability(model, data_s, data_f, idx, task_type, num_iterations=10):
    """Test model stability by running multiple forward passes"""
    model.eval()
    outputs = []

    with torch.no_grad():
        for _ in range(num_iterations):
            output = model(data_s, data_f, idx, task_type)
            outputs.append(output.cpu())

    # Calculate variance
    outputs_tensor = torch.stack(outputs)
    variance = outputs_tensor.var(dim=0).mean().item()

    return {
        'variance': variance,
        'stable': variance < 1e-6,
        'outputs': outputs
    }


# Test the module
if __name__ == "__main__":
    print("Testing enhanced DMGLMD model...")


    # Create dummy arguments
    class Args:
        def __init__(self):
            self.in_dim = 768
            self.hid_dim = 768
            self.out_dim = 384
            self.decoder1 = 256
            self.dropout = 0.3
            self.use_gat = True
            self.gat_heads = 12
            self.gat_layers = 5
            self.combine_alpha = 0.7
            self.use_residual = True
            self.use_layer_norm = True
            self.structure_edge_threshold = 0.1
            self.feature_edge_threshold = 0.4
            self.gradient_checkpointing = False


    args = Args()

    # Create model
    model = DMGLMD(args, n_lnc=200, n_dis=100, n_mi=50, use_rl=True)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    # Print RL state info
    rl_info = model.get_rl_state_info()
    print(f"\nRL State Info:")
    for key, value in rl_info.items():
        print(f"  {key}: {value}")

    # Test forward pass
    batch_size = 32
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Create dummy data
    num_entities = 350
    data_s = torch.randn(num_entities, num_entities).to(device)
    data_f = torch.randn(num_entities, num_entities).to(device)

    # Create proper idx format: [source_indices, target_indices]
    src_idx = torch.randint(0, num_entities, (batch_size,)).to(device)
    dst_idx = torch.randint(0, num_entities, (batch_size,)).to(device)
    idx = [src_idx, dst_idx]

    task_type = torch.randint(0, 3, (batch_size,)).to(device)

    # Test forward pass
    try:
        output = model(data_s, data_f, idx, task_type, current_performance=0.7, rl_enhanced=True)
        print(f"\n✓ Forward pass successful! Output shape: {output.shape}")

        # Test stability
        stability_results = test_model_stability(model, data_s, data_f, idx, task_type)
        print(f"✓ Model stability test: {stability_results['stable']} (variance: {stability_results['variance']:.2e})")

        # Get model summary
        summary = get_model_summary(model)
        print(f"\n✓ Model Summary:")
        for key, value in summary.items():
            if key != 'layers':
                print(f"  {key}: {value}")

    except Exception as e:
        print(f"\n✗ Error during forward pass: {e}")
        import traceback

        traceback.print_exc()
