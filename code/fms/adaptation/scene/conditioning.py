"""Scene, goal, and clock encoders with residual attention on the denoiser."""
import torch
from torch import nn
from torch.nn import functional as F

from fms.adaptation.lora import install_lora
from fms.adaptation.scene.interaction_attention import InterAdapterBasicTransformerBlock
from fms.adaptation.scene.occupancy_encoder import OccupancyViT


def occupancy_encoder():
    return OccupancyViT(image_size=32, patch_size=8, channels=64, num_classes=512,
               dim=512, depth=6, heads=16, mlp_dim=1024, dropout=.1, emb_dropout=.1)


def scene_tokens(encoder, occupancy):
    patches = encoder.to_patch_embedding(occupancy)
    sequence = torch.cat((encoder.cls_token.expand(len(occupancy), -1, -1), patches), 1)
    return encoder.transformer(encoder.dropout(sequence + encoder.pos_embedding[:, :sequence.shape[1]]))


def projection(inputs):
    return nn.Sequential(nn.Linear(inputs, 512), nn.SiLU(), nn.Linear(512, 512))


class JointOccEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = occupancy_encoder()
        self.center_embedding = projection(4)

    def forward(self, occupancy, centers):
        patches = scene_tokens(self.vit, occupancy)[:, 1:]
        centers = centers[:, :, [0, 2]].reshape(len(centers), 4)
        return self.vit.mlp_head(self.vit.to_latent(patches)) + self.center_embedding(centers)[:, None]


class SceneGoal(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = occupancy_encoder()
        self.goal = projection(3)
        self.clock = projection(2)

    def forward(self, context):
        valid = torch.stack((context["present"], context["goal_valid"], context["clock"][:, 1].bool()), 1)
        goal = self.goal(context["goal"])
        pooled = torch.zeros_like(goal)
        patches = goal.new_zeros(len(goal), 16, 512)
        ids = valid[:, 0].nonzero().flatten()
        if len(ids):
            tokens = scene_tokens(self.scene, context["occupancy"][ids])
            pooled = pooled.index_copy(0, ids, self.scene.mlp_head(self.scene.to_latent(tokens[:, 0])).to(pooled.dtype))
            patches = patches.index_copy(0, ids, tokens[:, 1:].to(patches.dtype))
        memory = torch.stack((pooled, goal, self.clock(context["clock"])), 1)
        return memory.masked_fill(~valid[..., None], 0), valid, patches


class SceneAttention(nn.Module):
    def __init__(self, memory_norm="knorm"):
        super().__init__()
        self.qnorm = nn.LayerNorm(512)
        self.add_module(memory_norm, nn.LayerNorm(512))
        self.memory_norm = memory_norm
        self.attn = nn.MultiheadAttention(512, 8)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def prepare(self, memory, valid, indices):
        # The window's scene keys and values are constant across diffusion rounds.
        keys = self.get_submodule(self.memory_norm)(memory[indices]).transpose(0, 1)
        width, heads = self.attn.embed_dim, self.attn.num_heads
        packed = F.linear(keys, self.attn.in_proj_weight[width:], self.attn.in_proj_bias[width:])
        packed = packed.unflatten(-1, (2, width)).permute(2, 0, 1, 3).contiguous()
        shape = (keys.shape[0], len(indices) * heads, width // heads)
        keys, values = (item.view(shape).transpose(0, 1) for item in packed.unbind(0))
        bias = memory.new_zeros(valid[indices].shape).masked_fill(~valid[indices], float("-inf"))
        bias = bias[:, None, None, :].expand(-1, heads, -1, -1)
        return keys, values, bias

    def forward(self, hidden, memory, valid, future_valid, indices=None, projected=None):
        if indices is None:
            indices = valid.any(-1).nonzero().flatten()
        if not len(indices):
            return hidden
        query = self.qnorm(hidden[:, indices])
        if projected is None:
            keys = self.get_submodule(self.memory_norm)(memory[indices]).transpose(0, 1)
            residual = self.attn(query, keys, keys, key_padding_mask=~valid[indices], need_weights=False)[0]
        else:
            keys, values, bias = projected
            rows, batch, width = query.shape
            heads, depth = self.attn.num_heads, self.attn.head_dim
            query = F.linear(query, self.attn.in_proj_weight[:width], self.attn.in_proj_bias[:width])
            query = query.view(rows, batch * heads, depth).transpose(0, 1).view(batch, heads, rows, depth)
            keys = keys.view(batch, heads, -1, depth)
            values = values.view(batch, heads, -1, depth)
            attended = F.scaled_dot_product_attention(query, keys, values, attn_mask=bias)
            residual = self.attn.out_proj(attended.permute(2, 0, 1, 3).contiguous().view(rows * batch, width))
            residual = residual.view(rows, batch, width)
        residual = residual.masked_fill(~future_valid[indices].T[..., None], 0)
        return hidden.index_add(1, indices, residual.to(hidden.dtype))


class SceneModel(nn.Module):
    """Add scene and goal memory to the low-rank-adapted DFoT backbone."""

    def __init__(self, base, rank, *, joint_patches=False, full_attention=False):
        super().__init__()
        self.base = base
        install_lora(self.base, rank)
        self.joint_patches = joint_patches
        self.full_attention = full_attention
        decoder = self.base.decoder
        layers = [*decoder.input_blocks, decoder.middle_block, *decoder.output_blocks]
        if joint_patches:
            self.scene_encoder = JointOccEncoder()
            self.scene_layers = nn.ModuleList(SceneAttention("kvnorm") for _ in layers)
            self.null_scene = nn.Parameter(torch.randn(1, 16, 512) * .02)
        else:
            self.condition_encoder = SceneGoal()
            self.adapters = nn.ModuleList(
                InterAdapterBasicTransformerBlock(512, 8, 64, 512, dropout=.1, rel_bias_dim=48, film=True)
                for _ in range(6)
            )
            for adapter in self.adapters:
                for gate in (adapter.alpha_self, adapter.alpha_cross, adapter.alpha_ff):
                    nn.init.zeros_(gate)
            self.cross_adapters = nn.ModuleList(SceneAttention() for _ in range(7))
            if full_attention:
                self.full_adapters = nn.ModuleList(SceneAttention() for _ in layers)
        self.context = None
        for index, layer in enumerate(layers):
            layer.register_forward_hook(self._residual_branches(index))

    def _residual_branches(self, index):
        def apply(_module, _inputs, hidden):
            memory, valid, future_valid, full, indices, projected, full_projected = self.context
            if self.joint_patches:
                kv = None if projected is None else projected[index]
                return self.scene_layers[index](hidden, memory, valid, future_valid, indices, kv)
            # Alternate lightweight scene attention and interaction adapters by block index.
            if index % 2 == 0:
                kv = None if projected is None else projected[index // 2]
                hidden = self.cross_adapters[index // 2](hidden, memory, valid, future_valid, indices, kv)
            else:
                hidden = self._interaction(self.adapters[index // 2], hidden, memory, valid, future_valid, indices=indices)
            if full is not None:
                kv = None if full_projected is None else full_projected[index]
                hidden = self.full_adapters[index](hidden, *full, future_valid, indices, kv)
            return hidden
        return apply

    def _interaction(self, adapter, hidden, memory, valid, future_valid, indices=None):
        if indices is None:
            indices = valid.any(-1).nonzero().flatten()
        if not len(indices):
            return hidden
        selected, allowed_future = hidden.transpose(0, 1)[indices], future_valid[indices]
        memory, valid = memory[indices], valid[indices]
        blocked = self.base.causal[None] | ~allowed_future[:, None, :]
        mask = selected.new_zeros(blocked.shape).masked_fill(blocked, float("-inf"))
        updated = adapter(hidden_states=selected, encoder_hidden_states=memory,
                          attention_mask=mask.repeat_interleave(8, 0),
                          encoder_attention_mask=~valid)
        updated = updated.masked_fill(~allowed_future[..., None], 0).to(hidden.dtype)
        return hidden.transpose(0, 1).index_copy(0, indices, updated).transpose(0, 1)

    def _scene_memory(self, context):
        if self.joint_patches:
            memory = self.null_scene.expand(len(context["present"]), -1, -1)
            ids = context["present"].nonzero().flatten()
            if len(ids):
                tokens = self.scene_encoder(context["occupancy"][ids], context["centers"][ids])
                memory = memory.index_copy(0, ids, tokens.to(memory.dtype))
            valid = torch.ones(memory.shape[:2], dtype=torch.bool, device=memory.device)
            return memory, valid, None
        return self.condition_encoder(context)

    def prepare_inference_context(self, context, boundary):
        memory, valid, patches = self._scene_memory(context)
        if not bool(valid.any(-1).all()):
            return None
        indices = torch.arange(len(valid), device=valid.device)
        return {"present": context["present"], "scene_memory": (memory, valid, patches, indices)}

    def _full_memory(self, memory, valid, patches, present, text, command, dtype):
        commands, active = self.base.control_tokens(command, dtype)
        words = self.base.emb_proj(text[:, None])
        patch_valid = present[:, None].expand(-1, patches.shape[1])
        return (torch.cat((memory, patches, words, commands), 1),
                torch.cat((valid, patch_valid, torch.ones_like(valid[:, :1]), active), 1))

    def prepare_diffusion_context(self, context, text, command):
        memory, valid, patches, indices = context["scene_memory"]
        layers = self.scene_layers if self.joint_patches else self.cross_adapters
        projected = tuple(layer.prepare(memory, valid, indices) for layer in layers)
        full = full_projected = None
        if self.full_attention:
            full = self._full_memory(memory, valid, patches, context["present"], text, command, memory.dtype)
            full_projected = tuple(layer.prepare(*full, indices) for layer in self.full_adapters)
        return {**context, "prepared_attention": (projected, full, full_projected)}

    def forward(self, noisy, levels, history, text, history_levels, history_valid,
                future_valid, boundary, command, context):
        prepared = context.get("scene_memory")
        if prepared is None:
            memory, valid, patches = self._scene_memory(context)
            indices = None
        else:
            memory, valid, patches, indices = prepared
        projected, full, full_projected = context.get("prepared_attention", (None, None, None))
        if self.full_attention and full is None:
            full = self._full_memory(memory, valid, patches, context["present"], text, command, noisy.dtype)
        self.context = memory, valid, future_valid, full, indices, projected, full_projected
        try:
            return self.base(noisy, levels, history, text, history_levels, history_valid,
                             future_valid, boundary, command, context)
        finally:
            self.context = None

    def train_spatial_attention(self, train_projection):
        """Freeze the scene, goal, and clock branches for the spatial-control phase."""
        self.requires_grad_(False)
        self.full_adapters.requires_grad_(True)
        if train_projection:
            for name, parameter in self.base.named_parameters():
                if ".parametrizations." in name and not name.endswith(".original"):
                    parameter.requires_grad_(True)
