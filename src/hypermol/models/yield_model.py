from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from hypermol.models.backbone import FusionBackbone
from hypermol.models.reaction_repr import ReactionRepresentationBackbone, build_encoder_args


AUX_FUSION_MODES = {"mean", "attention", "role_attention"}
BACKBONE_TYPES = {"reaction_repr", "hypergraph"}
ROLE_INTERACTION_HEAD_VERSIONS = {"v1", "v2"}
ROLE_INTERACTION_CONTEXT_ROLE_IDS = {
    "pd_source": 2,
    "base": 3,
    "solvent": 4,
    "additive": 5,
}
ROLE_INTERACTION_ORDER = (
    "reactant",
    "product",
    "pd_source",
    "base",
    "solvent",
    "additive",
)


class YieldPredictionModel(nn.Module):
    def __init__(
        self,
        model_cfg: Dict | None = None,
        reaction_repr_mode: str = "center",
        center_source: str = "auto",
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self._backbone_frozen = False
        model_cfg = model_cfg or {}
        requested_backbone = str(model_cfg.get("backbone_type", "reaction_repr")).lower()
        if requested_backbone in {"fusion", "fusion_hypergt", "hypergt", "directed_hypergt"}:
            requested_backbone = "hypergraph"
        if requested_backbone not in BACKBONE_TYPES:
            raise ValueError(f"Unsupported backbone_type: {requested_backbone}. Choose from {sorted(BACKBONE_TYPES)}.")
        self.backbone_type = requested_backbone
        self.aux_input_mode = str(model_cfg.get("aux_input_mode", "edge")).lower()
        if self.aux_input_mode not in {"edge", "context_node"}:
            raise ValueError("aux_input_mode must be 'edge' or 'context_node'.")
        if self.aux_input_mode == "context_node" and self.backbone_type != "hypergraph":
            raise ValueError("aux_input_mode='context_node' requires backbone_type='hypergraph'.")
        requested_aux_edge_features = bool(model_cfg.get("use_aux_edge_features", True))
        if self.aux_input_mode == "context_node" and requested_aux_edge_features:
            raise ValueError(
                "Context-node auxiliary inputs must set use_aux_edge_features=false "
                "to avoid feeding the same condition molecules twice."
            )
        self.use_aux_edge_features = requested_aux_edge_features
        self.aux_fusion = str(model_cfg.get("aux_fusion", "mean")).lower()
        self.role_aware_aux = bool(model_cfg.get("role_aware_aux", False))
        self.aux_role_vocab_size = int(model_cfg.get("aux_role_vocab_size", 6))
        self.additive_query_enabled = bool(model_cfg.get("additive_query_enabled", False))
        self.role_interaction_head_enabled = bool(
            model_cfg.get("role_interaction_head_enabled", False)
        )
        self.role_interaction_head_version = str(
            model_cfg.get("role_interaction_head_version", "v1")
        ).strip().lower()
        self.additive_role_id = int(model_cfg.get("additive_role_id", 5))
        if self.role_aware_aux and self.aux_role_vocab_size <= 0:
            raise ValueError("aux_role_vocab_size must be > 0 when role_aware_aux is enabled.")
        if self.aux_fusion not in AUX_FUSION_MODES:
            raise ValueError(f"Unsupported aux_fusion: {self.aux_fusion}. Choose from {sorted(AUX_FUSION_MODES)}.")
        if self.backbone_type == "reaction_repr" and self.aux_fusion == "role_attention":
            raise ValueError("aux_fusion='role_attention' is implemented for backbone_type='hypergraph'.")
        if self.additive_query_enabled and self.backbone_type != "hypergraph":
            raise ValueError("additive_query_enabled requires backbone_type='hypergraph'.")
        if self.additive_query_enabled and self.aux_input_mode != "context_node":
            raise ValueError("additive_query_enabled requires aux_input_mode='context_node'.")
        if self.role_interaction_head_enabled and self.backbone_type != "hypergraph":
            raise ValueError("role_interaction_head_enabled requires backbone_type='hypergraph'.")
        if self.role_interaction_head_enabled and self.aux_input_mode != "context_node":
            raise ValueError(
                "role_interaction_head_enabled requires aux_input_mode='context_node'."
            )
        if self.role_interaction_head_enabled and self.additive_query_enabled:
            raise ValueError(
                "Use either role_interaction_head_enabled or additive_query_enabled, not both."
            )
        if (
            self.role_interaction_head_enabled
            and self.role_interaction_head_version not in ROLE_INTERACTION_HEAD_VERSIONS
        ):
            raise ValueError(
                "role_interaction_head_version must be one of "
                f"{sorted(ROLE_INTERACTION_HEAD_VERSIONS)}."
            )
        if self.role_interaction_head_enabled and self.aux_role_vocab_size <= max(
            ROLE_INTERACTION_CONTEXT_ROLE_IDS.values()
        ):
            raise ValueError(
                "role_interaction_head_enabled requires aux_role_vocab_size >= 6."
            )
        if not 0 <= self.additive_role_id < self.aux_role_vocab_size:
            raise ValueError("additive_role_id must be inside aux_role_vocab_size.")

        if self.backbone_type == "hypergraph":
            self.backbone = FusionBackbone(
                mode="finetune",
                input_num=int(model_cfg.get("input_num", 2)),
                feature=str(model_cfg.get("feature", "hyperedge")),
                mol_embed_dim=int(model_cfg.get("mol_embed_dim", model_cfg.get("embed_dim", 256))),
                mol_num_kernel=int(model_cfg.get("mol_num_kernel", model_cfg.get("num_kernel", 256))),
                mol_num_heads=int(model_cfg.get("mol_num_heads", model_cfg.get("num_heads", 16))),
                mol_num_layers=int(model_cfg.get("mol_num_layers", model_cfg.get("layer_num", 6))),
                mol_hidden_size=int(model_cfg.get("mol_hidden_size", model_cfg.get("hidden_size", 256))),
                hg_embed_dim=int(model_cfg.get("hg_embed_dim", model_cfg.get("mol_embed_dim", 256))),
                hg_num_heads=int(model_cfg.get("hg_num_heads", model_cfg.get("mol_num_heads", 16))),
                hg_layers=int(model_cfg.get("hg_layers", model_cfg.get("mol_num_layers", 6))),
                dropout=dropout,
                num_tasks=1,
                condition_enabled=bool(model_cfg.get("condition_enabled", False)),
                condition_dim=int(model_cfg.get("condition_dim", 514)),
                condition_dropout_prob=float(model_cfg.get("condition_dropout_prob", 0.0)),
                context_role_enabled=bool(
                    model_cfg.get(
                        "context_role_enabled",
                        self.aux_input_mode == "context_node",
                    )
                ),
                context_role_aware=bool(model_cfg.get("context_role_aware", False)),
                aux_edge_features_enabled=self.use_aux_edge_features,
                aux_edge_fusion=self.aux_fusion,
                aux_num_heads=int(model_cfg.get("aux_num_heads", 8)),
                role_aware_aux=self.role_aware_aux,
                aux_role_vocab_size=self.aux_role_vocab_size,
            )
            self.embed_dim = int(model_cfg.get("mol_embed_dim", model_cfg.get("embed_dim", 256)))
            self.output_dim = int(model_cfg.get("hg_embed_dim", model_cfg.get("mol_embed_dim", 256)))
            fusion_input_dim = self.output_dim
            self.aux_proj = None
            self.aux_attention = None
            self.aux_context_norm = None
            if self.additive_query_enabled:
                additive_heads = int(model_cfg.get("additive_query_num_heads", 8))
                if additive_heads <= 0 or self.output_dim % additive_heads != 0:
                    raise ValueError(
                        "additive_query_num_heads must be positive and divide hg_embed_dim."
                    )
                self.additive_query_attention = nn.MultiheadAttention(
                    embed_dim=self.output_dim,
                    num_heads=additive_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                self.additive_query_norm = nn.LayerNorm(self.output_dim)
                self.additive_query_interaction = nn.Sequential(
                    nn.Linear(self.output_dim * 5, self.output_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.output_dim, self.output_dim),
                    nn.LayerNorm(self.output_dim),
                )
                self.additive_query_gate = nn.Sequential(
                    nn.Linear(self.output_dim * 3, self.output_dim),
                    nn.Sigmoid(),
                )
            else:
                self.additive_query_attention = None
                self.additive_query_norm = None
                self.additive_query_interaction = None
                self.additive_query_gate = None
            if self.role_interaction_head_enabled:
                role_heads = int(model_cfg.get("role_interaction_num_heads", 8))
                if role_heads <= 0 or self.output_dim % role_heads != 0:
                    raise ValueError(
                        "role_interaction_num_heads must be positive and divide hg_embed_dim."
                    )
                self.role_interaction_role_embedding = nn.Embedding(
                    len(ROLE_INTERACTION_ORDER),
                    self.output_dim,
                )
                if self.role_interaction_head_version == "v1":
                    self.role_interaction_attention = nn.MultiheadAttention(
                        embed_dim=self.output_dim,
                        num_heads=role_heads,
                        dropout=dropout,
                        batch_first=True,
                    )
                    self.role_interaction_norm = nn.LayerNorm(self.output_dim)
                    self.role_interaction_projection = nn.Sequential(
                        nn.Linear(self.output_dim * 8, self.output_dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(self.output_dim, self.output_dim),
                        nn.LayerNorm(self.output_dim),
                    )
                    self.role_interaction_gate = nn.Sequential(
                        nn.Linear(self.output_dim * 3, self.output_dim),
                        nn.Sigmoid(),
                    )
                    self.role_interaction_source_projection = None
                    self.role_interaction_token_encoder = None
                    self.role_interaction_edge_attention = None
                    self.role_interaction_output_norm = None
                else:
                    role_layers = int(model_cfg.get("role_interaction_num_layers", 1))
                    role_ffn_dim = int(
                        model_cfg.get("role_interaction_ffn_dim", self.output_dim * 2)
                    )
                    if role_layers <= 0 or role_ffn_dim < self.output_dim:
                        raise ValueError(
                            "role_interaction_num_layers must be positive and "
                            "role_interaction_ffn_dim must be >= hg_embed_dim."
                        )
                    self.role_interaction_source_projection = nn.Sequential(
                        nn.Linear(self.output_dim * 2, self.output_dim),
                        nn.GELU(),
                        nn.LayerNorm(self.output_dim),
                    )
                    encoder_layer = nn.TransformerEncoderLayer(
                        d_model=self.output_dim,
                        nhead=role_heads,
                        dim_feedforward=role_ffn_dim,
                        dropout=dropout,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    self.role_interaction_token_encoder = nn.TransformerEncoder(
                        encoder_layer,
                        num_layers=role_layers,
                        enable_nested_tensor=False,
                    )
                    self.role_interaction_edge_attention = nn.MultiheadAttention(
                        embed_dim=self.output_dim,
                        num_heads=role_heads,
                        dropout=dropout,
                        batch_first=True,
                    )
                    self.role_interaction_norm = nn.LayerNorm(self.output_dim)
                    self.role_interaction_projection = nn.Sequential(
                        nn.Linear(self.output_dim * 18, role_ffn_dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(role_ffn_dim, self.output_dim),
                        nn.LayerNorm(self.output_dim),
                    )
                    self.role_interaction_gate = nn.Sequential(
                        nn.Linear(self.output_dim * 3, self.output_dim),
                        nn.Sigmoid(),
                    )
                    self.role_interaction_attention = None
                    self.role_interaction_output_norm = nn.LayerNorm(self.output_dim)
            else:
                self.role_interaction_role_embedding = None
                self.role_interaction_attention = None
                self.role_interaction_norm = None
                self.role_interaction_projection = None
                self.role_interaction_gate = None
                self.role_interaction_source_projection = None
                self.role_interaction_token_encoder = None
                self.role_interaction_edge_attention = None
                self.role_interaction_output_norm = None
        else:
            encoder_args = build_encoder_args({**model_cfg, "dropout": dropout})
            self.backbone = ReactionRepresentationBackbone(
                encoder_args=encoder_args,
                reaction_repr_mode=reaction_repr_mode,
                center_source=center_source,
            )
            self.embed_dim = self.backbone.embed_dim
            self.output_dim = self.backbone.output_dim
            fusion_input_dim = self.backbone.output_dim
            if self.use_aux_edge_features:
                fusion_input_dim = self.backbone.output_dim * 3

        if self.backbone_type == "reaction_repr" and self.use_aux_edge_features:
            if self.aux_fusion == "attention":
                aux_num_heads = int(model_cfg.get("aux_num_heads", 8))
                if aux_num_heads <= 0:
                    raise ValueError("aux_num_heads must be > 0.")
                if self.backbone.output_dim % aux_num_heads != 0:
                    raise ValueError(
                        f"backbone output_dim={self.backbone.output_dim} must be divisible by aux_num_heads={aux_num_heads}."
                    )
                self.aux_proj = None
                self.aux_attention = nn.MultiheadAttention(
                    embed_dim=self.backbone.output_dim,
                    num_heads=aux_num_heads,
                    dropout=dropout,
                    batch_first=True,
                    kdim=self.backbone.embed_dim,
                    vdim=self.backbone.embed_dim,
                )
                self.aux_context_norm = nn.LayerNorm(self.backbone.output_dim)
            else:
                self.aux_proj = nn.Sequential(
                    nn.Linear(self.backbone.embed_dim, self.backbone.output_dim),
                    nn.GELU(),
                    nn.LayerNorm(self.backbone.output_dim),
                )
                self.aux_attention = None
                self.aux_context_norm = None
        elif self.backbone_type == "reaction_repr":
            self.aux_proj = None
            self.aux_attention = None
            self.aux_context_norm = None
        self.aux_role_embedding = (
            nn.Embedding(self.aux_role_vocab_size, self.embed_dim)
            if self.backbone_type == "reaction_repr" and self.use_aux_edge_features and self.role_aware_aux
            else None
        )
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.logvar_head = nn.Linear(hidden_dim, 1)

    def set_backbone_frozen(self, frozen: bool = True) -> Dict[str, int]:
        """Freeze the backbone while leaving task heads trainable."""

        self._backbone_frozen = bool(frozen)
        total = 0
        frozen_parameters = 0
        for parameter in self.backbone.parameters():
            count = int(parameter.numel())
            total += count
            parameter.requires_grad = not self._backbone_frozen
            if self._backbone_frozen:
                frozen_parameters += count
        if self._backbone_frozen:
            self.backbone.eval()
        return {
            "total_params": total,
            "frozen_params": frozen_parameters,
        }

    def train(self, mode: bool = True):
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def _role_masks(
        self,
        features: Dict[str, torch.Tensor],
        graph_batch: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_mask = features.get("node_padding_mask")
        context_role_ids = features.get("padded_context_role_ids")
        if node_mask is None or context_role_ids is None:
            raise ValueError(
                "Role-interaction head requires padded node masks and context role ids."
            )
        padded_h_in = graph_batch.get("padded_H_in")
        padded_h_out = graph_batch.get("padded_H_out")
        if padded_h_in is None or padded_h_out is None:
            raise ValueError(
                "Role-interaction head requires reactant/product incidence tensors."
            )
        device = node_mask.device
        node_mask = node_mask.to(device=device, dtype=torch.bool)
        context_role_ids = context_role_ids.to(device=device, dtype=torch.long)
        reactant_mask = (
            padded_h_in[..., 0].to(device=device) > 0
        ) & node_mask
        product_mask = (
            padded_h_out[..., 0].to(device=device) > 0
        ) & node_mask
        role_masks = [reactant_mask, product_mask]
        for role in ROLE_INTERACTION_ORDER[2:]:
            role_masks.append(
                (context_role_ids == ROLE_INTERACTION_CONTEXT_ROLE_IDS[role])
                & node_mask
            )
        stacked_masks = torch.stack(role_masks, dim=1)
        return stacked_masks, stacked_masks.any(dim=-1)

    @staticmethod
    def _masked_role_pool(
        nodes: torch.Tensor,
        stacked_masks: torch.Tensor,
    ) -> torch.Tensor:
        counts = stacked_masks.sum(dim=-1)
        weights = stacked_masks.to(dtype=nodes.dtype)
        pooled = torch.einsum("brn,bnd->brd", weights, nodes)
        pooled = pooled / counts.clamp_min(1).to(dtype=nodes.dtype).unsqueeze(-1)
        return pooled

    def _pool_role_features(
        self,
        features: Dict[str, torch.Tensor],
        graph_batch: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        final_nodes = features.get("final_node_embeddings_padded")
        if final_nodes is None:
            raise ValueError("Role-interaction head requires final padded node embeddings.")
        stacked_masks, present = self._role_masks(features, graph_batch)
        if self.role_interaction_head_version == "v1":
            return self._masked_role_pool(final_nodes, stacked_masks), present

        initial_nodes = features.get("initial_node_embeddings_padded")
        if initial_nodes is None or initial_nodes.shape != final_nodes.shape:
            raise ValueError(
                "Role-interaction v2 requires aligned initial and final padded node embeddings."
            )
        dual_source_nodes = self.role_interaction_source_projection(
            torch.cat([initial_nodes, final_nodes], dim=-1)
        )
        return self._masked_role_pool(dual_source_nodes, stacked_masks), present

    def _apply_role_interaction_head(
        self,
        features: Dict[str, torch.Tensor],
        graph_batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        edge = features["final_edge_features"]
        if not self.role_interaction_head_enabled:
            return edge
        pooled, present = self._pool_role_features(features, graph_batch)
        role_ids = torch.arange(
            len(ROLE_INTERACTION_ORDER),
            device=pooled.device,
            dtype=torch.long,
        )
        role_tokens = pooled + self.role_interaction_role_embedding(role_ids).unsqueeze(0)
        role_tokens = role_tokens * present.to(dtype=pooled.dtype).unsqueeze(-1)
        key_padding_mask = ~present
        additive_index = ROLE_INTERACTION_ORDER.index("additive")
        if self.role_interaction_head_version == "v2":
            contextual_roles = self.role_interaction_token_encoder(
                role_tokens,
                src_key_padding_mask=key_padding_mask,
            )
            contextual_roles = contextual_roles * present.to(
                dtype=contextual_roles.dtype
            ).unsqueeze(-1)
            interaction_context, _ = self.role_interaction_edge_attention(
                query=edge.unsqueeze(1),
                key=contextual_roles,
                value=contextual_roles,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            interaction_context = self.role_interaction_norm(
                interaction_context.squeeze(1)
            )
            additive = contextual_roles[:, additive_index]
            partner_features = contextual_roles[:, :additive_index]
            pair_products = (
                additive.unsqueeze(1) * partner_features
            ).reshape(additive.shape[0], -1)
            pair_distances = torch.abs(
                additive.unsqueeze(1) - partner_features
            ).reshape(additive.shape[0], -1)
            role_readout = self.role_interaction_projection(
                torch.cat(
                    [
                        edge,
                        interaction_context,
                        contextual_roles.reshape(edge.shape[0], -1),
                        pair_products,
                        pair_distances,
                    ],
                    dim=-1,
                )
            )
            gate = self.role_interaction_gate(
                torch.cat([edge, additive, interaction_context], dim=-1)
            )
            has_additive = present[:, additive_index].to(dtype=edge.dtype).unsqueeze(-1)
            mixed = (1.0 - gate) * edge + gate * role_readout
            mixed = self.role_interaction_output_norm(mixed)
            return mixed * has_additive + edge * (1.0 - has_additive)

        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[:, additive_index] = True
        if torch.any(key_padding_mask.all(dim=1)):
            raise ValueError(
                "Role-interaction attention requires at least one non-additive role."
            )
        additive = pooled[:, additive_index]
        additive_query = role_tokens[:, additive_index : additive_index + 1]
        interaction_context, _ = self.role_interaction_attention(
            query=additive_query,
            key=role_tokens,
            value=role_tokens,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        interaction_context = self.role_interaction_norm(
            interaction_context.squeeze(1)
        )
        partner_features = pooled[:, :additive_index]
        pair_products = (
            additive.unsqueeze(1) * partner_features
        ).reshape(additive.shape[0], -1)
        interaction_input = torch.cat(
            [
                edge,
                additive,
                interaction_context,
                pair_products,
            ],
            dim=-1,
        )
        delta = self.role_interaction_projection(interaction_input)
        gate = self.role_interaction_gate(
            torch.cat([edge, additive, interaction_context], dim=-1)
        )
        has_additive = present[:, additive_index].to(dtype=edge.dtype).unsqueeze(-1)
        return edge + gate * delta * has_additive

    def _apply_additive_query(
        self,
        features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        edge = features["final_edge_features"]
        if not self.additive_query_enabled:
            return edge
        nodes = features.get("final_node_embeddings_padded")
        node_mask = features.get("node_padding_mask")
        role_ids = features.get("padded_context_role_ids")
        if nodes is None or node_mask is None or role_ids is None:
            raise ValueError(
                "Additive-query fusion requires padded node embeddings, masks, and context role ids."
            )
        role_ids = role_ids.to(device=nodes.device, dtype=torch.long)
        node_mask = node_mask.to(device=nodes.device, dtype=torch.bool)
        additive_mask = node_mask & (role_ids == self.additive_role_id)
        additive_count = additive_mask.sum(dim=1)
        additive_repr = (
            nodes * additive_mask.to(dtype=nodes.dtype).unsqueeze(-1)
        ).sum(dim=1) / additive_count.clamp_min(1).to(dtype=nodes.dtype).unsqueeze(-1)
        has_additive = additive_count > 0

        interaction_sequence = torch.cat([edge.unsqueeze(1), nodes], dim=1)
        key_padding_mask = torch.cat(
            [
                torch.zeros(edge.shape[0], 1, dtype=torch.bool, device=edge.device),
                ~node_mask,
            ],
            dim=1,
        )
        key_padding_mask[:, 1:] |= additive_mask
        interaction_context, _ = self.additive_query_attention(
            query=additive_repr.unsqueeze(1),
            key=interaction_sequence,
            value=interaction_sequence,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        interaction_context = self.additive_query_norm(interaction_context.squeeze(1))
        interaction_input = torch.cat(
            [
                edge,
                additive_repr,
                interaction_context,
                edge * additive_repr,
                additive_repr * interaction_context,
            ],
            dim=-1,
        )
        delta = self.additive_query_interaction(interaction_input)
        gate = self.additive_query_gate(
            torch.cat([edge, additive_repr, interaction_context], dim=-1)
        )
        return edge + gate * delta * has_additive.to(dtype=edge.dtype).unsqueeze(-1)

    def _encode_aux_molecules(self, batch: Dict[str, Dict[str, torch.Tensor]], batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        aux_batch = batch.get("aux_batch") or {}
        aux_owner = batch.get("aux_owner")
        if not aux_batch or aux_owner is None or aux_owner.numel() == 0:
            device = next(self.parameters()).device
            return (
                torch.zeros(0, self.embed_dim, device=device),
                torch.zeros(0, dtype=torch.long, device=device),
            )
        aux_outputs = self.backbone.encoder(aux_batch)
        aux_features = aux_outputs["mol_features"]
        aux_owner = aux_owner.to(device=aux_features.device, dtype=torch.long)
        valid_owner = (aux_owner >= 0) & (aux_owner < batch_size)
        aux_features = aux_features[valid_owner]
        aux_owner = aux_owner[valid_owner]
        if self.aux_role_embedding is not None:
            role_ids = batch.get("aux_role_ids")
            if role_ids is None or role_ids.numel() != valid_owner.numel():
                role_ids = torch.zeros(valid_owner.numel(), dtype=torch.long, device=aux_features.device)
            else:
                role_ids = role_ids.to(device=aux_features.device, dtype=torch.long)
            role_ids = role_ids[valid_owner].clamp(min=0, max=self.aux_role_vocab_size - 1)
            aux_features = aux_features + self.aux_role_embedding(role_ids)
        return aux_features, aux_owner

    def _mean_pool_aux_features(
        self,
        aux_features: torch.Tensor,
        aux_owner: torch.Tensor,
        batch_size: int,
        reaction_repr: torch.Tensor,
    ) -> torch.Tensor:
        aux_mol_repr = reaction_repr.new_zeros(batch_size, self.embed_dim)
        if aux_owner.numel() > 0:
            aux_mol_repr.index_add_(0, aux_owner, aux_features)
            aux_counts = torch.bincount(aux_owner, minlength=batch_size).clamp_min(1)
            aux_mol_repr = aux_mol_repr / aux_counts.to(aux_mol_repr.dtype).unsqueeze(-1)
        return self.aux_proj(aux_mol_repr)

    def _build_aux_sequence(
        self,
        aux_features: torch.Tensor,
        aux_owner: torch.Tensor,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        counts = torch.bincount(aux_owner, minlength=batch_size) if aux_owner.numel() > 0 else aux_owner.new_zeros(batch_size)
        max_aux = max(int(counts.max().item()) if counts.numel() > 0 else 0, 1)
        aux_seq = aux_features.new_zeros(batch_size, max_aux, self.embed_dim)
        key_padding_mask = torch.ones(batch_size, max_aux, dtype=torch.bool, device=aux_features.device)
        cursor = torch.zeros(batch_size, dtype=torch.long, device=aux_features.device)
        for feature, owner in zip(aux_features, aux_owner):
            owner_idx = int(owner.item())
            position = int(cursor[owner_idx].item())
            aux_seq[owner_idx, position] = feature
            key_padding_mask[owner_idx, position] = False
            cursor[owner_idx] += 1
        has_aux = counts > 0
        if torch.any(~has_aux):
            key_padding_mask[~has_aux, 0] = False
        return aux_seq, key_padding_mask, has_aux

    def _attention_pool_aux_features(
        self,
        aux_features: torch.Tensor,
        aux_owner: torch.Tensor,
        batch_size: int,
        reaction_repr: torch.Tensor,
    ) -> torch.Tensor:
        if aux_features.numel() == 0:
            return reaction_repr.new_zeros(batch_size, self.backbone.output_dim)
        aux_seq, key_padding_mask, has_aux = self._build_aux_sequence(aux_features, aux_owner, batch_size)
        query = reaction_repr.unsqueeze(1)
        aux_context, _ = self.aux_attention(
            query=query,
            key=aux_seq,
            value=aux_seq,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        aux_context = self.aux_context_norm(aux_context.squeeze(1))
        return aux_context * has_aux.to(dtype=aux_context.dtype).unsqueeze(-1)

    def _encode_aux_edge_features(self, batch: Dict[str, Dict[str, torch.Tensor]], reaction_repr: torch.Tensor) -> torch.Tensor:
        batch_size = reaction_repr.shape[0]
        aux_features, aux_owner = self._encode_aux_molecules(batch, batch_size)
        if self.aux_fusion == "attention":
            return self._attention_pool_aux_features(aux_features, aux_owner, batch_size, reaction_repr)
        return self._mean_pool_aux_features(aux_features, aux_owner, batch_size, reaction_repr)

    def forward(self, batch: Dict[str, Dict[str, torch.Tensor]], aux_feat: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if self.backbone_type == "hypergraph":
            graph_batch = batch.get("reaction_graph_batch")
            if not graph_batch:
                raise ValueError("YieldPredictionModel with backbone_type='hypergraph' requires reaction_graph_batch.")
            if self._backbone_frozen:
                with torch.no_grad():
                    features = self.backbone(graph_batch)
            else:
                features = self.backbone(graph_batch)
            if self.role_interaction_head_enabled:
                x = self._apply_role_interaction_head(features, graph_batch)
            else:
                x = self._apply_additive_query(features)
        else:
            features = self.backbone(batch["reactant_batch"], batch["product_batch"])
            reaction_repr = features["reaction_repr"]
            if self.use_aux_edge_features:
                aux_repr = aux_feat if aux_feat is not None else self._encode_aux_edge_features(batch, reaction_repr)
                x = torch.cat([reaction_repr, aux_repr, reaction_repr * aux_repr], dim=-1)
            else:
                x = reaction_repr
        x = self.fusion(x)
        return {
            "mean": self.mean_head(x).squeeze(-1),
            "logvar": self.logvar_head(x).squeeze(-1),
        }
