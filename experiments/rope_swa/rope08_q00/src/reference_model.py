import torch
from torch import nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, Optional, Literal, Tuple, Iterator
@dataclass
class ModelArgs:
    vocab_size: int
    embed_dim: int
    inter_dim: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    rope_dim: int

    n_layers: int
    rope_theta: float

class KVCache:
    def __init__(self):
        # 层号 -> (这一层的 K, 这一层的 V)
        self.cache = {}

    def get_seq_length(self, layer_idx=0):
        if layer_idx not in self.cache:
            return 0

        K, V = self.cache[layer_idx]
        return K.size(-2)

    def update(self, layer_idx, K_new, V_new):
        if layer_idx in self.cache:
            K_old, V_old = self.cache[layer_idx]

            # 沿序列长度维度拼接
            K = torch.cat([K_old, K_new], dim=-2)
            V = torch.cat([V_old, V_new], dim=-2)
        else:
            K = K_new
            V = V_new

        self.cache[layer_idx] = (K, V)
        return K, V

class Embedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        weight = torch.empty(vocab_size, dim)
        nn.init.normal_(weight, mean=0.0, std=0.02)
        self.weight = nn.Parameter(weight)   

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #embedding = torch.empty(x.size(0), x.size(1), self.weight.size(1))
        #for i in range(x.size(0)):
        #    for j in range(x.size(1)):
        #        embedding[i, j] = self.weight[x[i, j]]
        #return embedding
        return self.weight[x]

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        weight = torch.empty(out_features, in_features)
        nn.init.normal_(weight, mean=0.0, std=0.02)
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        weight = torch.empty(dim)
        nn.init.ones_(weight)
        self.weight = nn.Parameter(weight)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #output = torch.empty(x.size(0), x.size(1), x.size(2))
        #for i in range(x.size(0)):
        #    for j in range(x.size(1)):
        #        norm = torch.sqrt(torch.mean(x[i, j] ** 2) + self.eps)
        #        output[i, j] = x[i, j] / norm * self.weight
        #return output 不应该把x写死成三维
        mean_square = torch.mean(x ** 2, dim=-1, keepdim=True) #对最后一维做归一化
        norm = torch.sqrt(mean_square + self.eps)
        return x / norm * self.weight

class MLP(nn.Module):
    def __init__(self, embed_dim: int, inter_dim: int):
        super().__init__()
        self.gate_proj = Linear(embed_dim, inter_dim)
        self.up_proj = Linear(embed_dim, inter_dim)
        self.down_proj = Linear(inter_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #output = torch.empty(x.size(0), x.size(1), x.size(2))
        #for i in range(x.size(0)):
        #    for j in range(x.size(1)):
        #        gate = torch.sigmoid(self.gate_proj(x[i, j])) * self.gate_proj(x[i, j])
        #        up = self.up_proj(x[i, j]) # y = layer(x)
        #        output[i, j] = self.down_proj(gate * up)
        #return output
        z = self.gate_proj(x)             # (B, L, inter_dim)
        gate = z * torch.sigmoid(z)       # (B, L, inter_dim)
        up = self.up_proj(x)              # (B, L, inter_dim)
        output = self.down_proj(gate * up)  # (B, L, embed_dim)
        return output

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    MHA = torch.empty(q.size(0), q.size(1), q.size(2), q.size(3))
    K = q.size(1)//k.size(1)
    for i in range(q.size(0)):
        for j in range(q.size(1)):
            g = int(j/K)
            S = torch.matmul(q[i, j], k[i, int(g)].T) / q.size(-1)**0.5
            if attention_mask is not None:
                has_valid_key = attention_mask[i].any(dim=-1, keepdim=True)
                S = S.masked_fill(~attention_mask[i], float('-inf'))
                S = S.masked_fill(~has_valid_key, 0.0)

            A = torch.softmax(S, dim=-1)
            if attention_mask is not None:
                A = A.masked_fill(~has_valid_key, 0.0)
            MHA[i, j] = torch.matmul(A, v[i, g])
    return MHA

class RotaryEmbedding(nn.Module):
    def __init__(self, rope_dim: int, theta: float):
        super().__init__()
        self.rope_dim = rope_dim
        self.theta = theta
        freqs = torch.empty(rope_dim//2)
        for i in range(rope_dim//2):
            freqs[i] = 1.0 / (theta ** (2 * i / rope_dim))
        self.register_buffer("inv_freq", freqs, persistent=False) #register_buffer是从nn.Module继承来的方法，persistent=False指不放入state_dict()中

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        #C_pos = torch.empty(position_ids.size(0), position_ids.size(1), self.head_dim//2)
        #S_pos = torch.empty(position_ids.size(0), position_ids.size(1), self.head_dim//2)

        #for i in range(position_ids.size(0)):
        #    for t in range(position_ids.size(1)):
        #        for k in range(self.head_dim//2):
        #            C_pos[i, t, k] = torch.cos(position_ids[i, t] * self.inv_freq[k])
        #            S_pos[i, t, k] = torch.sin(position_ids[i, t] * self.inv_freq[k])
        #return C_pos, S_pos
        angles = position_ids.unsqueeze(-1) * self.inv_freq
        C_pos = torch.cos(angles)
        S_pos = torch.sin(angles)
        return C_pos, S_pos


class MHA(nn.Module):
    def __init__(self, embed_dim: int, head_dim: int, rope_dim: int, num_attention_heads: int, num_key_value_heads: int, layer_idx: int):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx

        self.rope_dim = rope_dim

        self.q_proj = Linear(embed_dim, head_dim * num_attention_heads)
        self.k_proj = Linear(embed_dim, head_dim * num_key_value_heads)
        self.v_proj = Linear(embed_dim, head_dim * num_key_value_heads)
        self.o_proj = Linear(head_dim * num_attention_heads, embed_dim)

        self.g_proj = Linear(embed_dim, head_dim * num_attention_heads)

        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
   
    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor], 
    position_embeddings: Tuple[torch.Tensor, torch.Tensor], past_key_values: Optional[KVCache] = None
    , cu_seqlens: Optional[torch.Tensor] = None, max_seqlen: Optional[int] = None
    ) -> torch.Tensor:
        Q_hat = self.q_proj(x)
        K_hat = self.k_proj(x)
        V_hat = self.v_proj(x)

        G_hat = self.g_proj(x)

        G = torch.sigmoid(G_hat)

        Q_split = torch.reshape(Q_hat, (Q_hat.size(0), Q_hat.size(1), self.num_attention_heads, self.head_dim)) #B*L*H*d
        K_split = torch.reshape(K_hat, (K_hat.size(0), K_hat.size(1), self.num_key_value_heads, self.head_dim)) #B*L*H_KV*d
        V_split = torch.reshape(V_hat, (V_hat.size(0), V_hat.size(1), self.num_key_value_heads, self.head_dim)) #B*L*H_KV*d
        Q = Q_split.transpose(1, 2)
        K = K_split.transpose(1, 2)
        V = V_split.transpose(1, 2)

        Q_normed = self.q_norm(Q)   
        K_normed = self.k_norm(K)

        Q_normed_rope_left = Q_normed[:, :, :, :self.rope_dim//2]
        Q_normed_rope_right = Q_normed[:, :, :, self.rope_dim//2:self.rope_dim]
        Q_normed_rest = Q_normed[:, :, :, self.rope_dim:]
        K_normed_rope_left = K_normed[:, :, :, :self.rope_dim//2]
        K_normed_rope_right = K_normed[:, :, :, self.rope_dim//2:self.rope_dim]
        K_normed_rest = K_normed[:, :, :, self.rope_dim:]

        C_pos, S_pos = position_embeddings
        C_pos = C_pos.unsqueeze(1)
        S_pos = S_pos.unsqueeze(1)

        Rot_Q_p_left = C_pos * Q_normed_rope_left - S_pos * Q_normed_rope_right
        Rot_Q_p_right = C_pos * Q_normed_rope_right + S_pos * Q_normed_rope_left
        Rot_Q_p = torch.cat([Rot_Q_p_left, Rot_Q_p_right], dim=-1)
        Rot_Q = torch.cat([Rot_Q_p, Q_normed_rest], dim=-1)

        Rot_K_p_left = C_pos * K_normed_rope_left - S_pos * K_normed_rope_right
        Rot_K_p_right = C_pos * K_normed_rope_right + S_pos * K_normed_rope_left
        Rot_K_p = torch.cat([Rot_K_p_left, Rot_K_p_right], dim=-1)
        Rot_K = torch.cat([Rot_K_p, K_normed_rest], dim=-1)

        is_full_attention = (self.layer_idx + 1) % 4 == 0

        if cu_seqlens is not None:
            from flash_attn_interface import flash_attn_varlen_func

            # [B, H, L, d] → [B, L, H, d] → [B*L, H, d]
            q = Rot_Q.transpose(1, 2).flatten(0, 1).to(torch.bfloat16)
            k = Rot_K.transpose(1, 2).flatten(0, 1).to(torch.bfloat16)
            v = V.transpose(1, 2).flatten(0, 1).to(torch.bfloat16)

            window = (-1, -1) if is_full_attention else (512, 0)
            out = flash_attn_varlen_func(
                q, k, v,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                seqused_q = None,
                seqused_k = None,
                causal=True,
                window_size=window,
            )

            if isinstance(out, tuple):
                out = out[0]

            return self.o_proj(out.reshape_as(G) * G)


        if past_key_values is not None:
            Rot_K, V = past_key_values.update(self.layer_idx, Rot_K, V,)
        if is_full_attention:
            Y = scaled_dot_product_attention(Rot_Q, Rot_K, V, attention_mask)
        else:
            q_len = Rot_Q.size(-2)
            k_len = Rot_K.size(-2)

            # 每一行是一个 query 的位置，每一列是一个 key 的位置
            #k_len = 旧 token 数 + 本次新 token 数，因为 update 过
            #q_len = 本次新 token 数
            #k_len - q_len = 旧 token 数 = 第一个新 token 的位置
            q_pos = torch.arange(k_len - q_len, k_len, device=Rot_Q.device)[:, None]
            k_pos = torch.arange(k_len, device=Rot_Q.device)[None, :]

            distance = q_pos - k_pos
            window_mask = (distance >= 0) & (distance <= 512)
            swa_mask = attention_mask & window_mask

            Y = scaled_dot_product_attention(Rot_Q, Rot_K, V, swa_mask)
        Y_t = Y.transpose(1, 2)
        Y_hat = Y_t.reshape(Y_t.size(0), Y_t.size(1), self.num_attention_heads * self.head_dim)

        output = self.o_proj(Y_hat * G)

        return output

class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed = Embedding(args.vocab_size, args.embed_dim)
        self.layers = torch.nn.ModuleList([Block(args, i) for i in range(args.n_layers)])
        self.norm = RMSNorm(args.embed_dim)
        self.lm_head = Linear(args.embed_dim, args.vocab_size)
        self.rotary_emb = RotaryEmbedding(args.rope_dim, args.rope_theta)

    def forward(self, *, input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor]=None,
    position_ids: Optional[torch.Tensor]=None,
    past_key_values: Optional[KVCache]=None,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: Optional[int] = None,
    ) -> torch.Tensor: # *后面的参数，调用时必须写参数名

        B, L = input_ids.shape

        if cu_seqlens is not None: # train/validate
            # 训练或验证：数据加载器提供了文档边界
            M = None
            if position_ids is None:
                lengths = cu_seqlens.diff().long()
                starts = cu_seqlens[:-1].long().repeat_interleave(lengths)
                positions = torch.arange(B * L, device=input_ids.device)
                position_ids = (positions - starts).reshape(B, L)

        else: # generate

            past_len = 0
            if past_key_values is not None:
                past_len = past_key_values.get_seq_length()

            total_len = past_len + L

            if attention_mask is None:
                attention_mask = torch.ones(B, total_len, dtype=torch.bool)
            if position_ids is None:
                position_ids = torch.empty(input_ids.size(0), input_ids.size(1), dtype=torch.long)
                #position_ids = torch.arange(input_ids.size(1), dtype=torch.long).unsqueeze(0).expand(input_ids.size(0), -1)
                for i in range(input_ids.size(0)):
                    next_position = int(
                    attention_mask[i, :past_len].sum()
                    )

                    for j in range(input_ids.size(1)):

                        if ( not attention_mask[i, past_len + j]):
                            position_ids[i, j] = 0  # padding 的占位编号
                        else:
                            position_ids[i, j] = next_position
                            next_position += 1

            query_index = torch.arange(past_len, total_len)  # (L,)

            # 所有 key 在完整序列中的列位置
            key_index = torch.arange(total_len)  # (total_len,)

            causal = (query_index.unsqueeze(1) >= key_index.unsqueeze(0))  # (L, total_len)

            query_valid = attention_mask[:, past_len:total_len]

            M = (query_valid.unsqueeze(2)       # (B, L, 1)
                & attention_mask.unsqueeze(1)     # (B, 1, total_len)
                & causal.unsqueeze(0)   # (1, L, total_len)
            )                           # (B, L, L)

        E_pos = self.rotary_emb(position_ids)
        X = self.embed(input_ids)
        for i in range(self.layers.__len__()):
            X = self.layers[i](X, 
                               attention_mask=M, 
                               position_embeddings=E_pos, 
                               past_key_values=past_key_values,
                               cu_seqlens=cu_seqlens,
                               max_seqlen=max_seqlen,
            )
        return self.lm_head(self.norm(X))

    @torch.inference_mode()
    def generate(self, *,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                max_new_tokens: int=-1,
                temperature: float=1.0,
                top_k: int=0,
                eos_token_id: Optional[int]=None) -> Iterator[torch.Tensor]:
        generated = 0
        B = input_ids.size(0)
        finished = torch.zeros(B, dtype=torch.bool)

        past_key_values = KVCache()
        current_input_ids = input_ids

        while(max_new_tokens == -1 or generated < max_new_tokens):
            logits = self(input_ids=current_input_ids, attention_mask=attention_mask, past_key_values=past_key_values,) # (B, L, vocab_size)
            s = logits[:, -1, :] # (B, vocab_size)
            if top_k == 0:
                probs = torch.softmax(s / temperature, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)#按照概率随机给一个下标
                next_tokens = next_tokens.squeeze(-1) 
            else:
                top_k = min(top_k, s.size(-1))
                top_k_values, top_k_indices = torch.topk(s, k=top_k, dim=-1)
                probs = torch.softmax(top_k_values / temperature, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)
                next_tokens = top_k_indices.gather(-1, next_tokens).squeeze(-1) 
                #gather函数：根据每一行抽到的位置，从这一行的候选列表中取出真正的 token ID
            if eos_token_id is not None:
                finished |= (next_tokens == eos_token_id)
                for i in range(B):
                    if finished[i]:
                        next_tokens[i] = eos_token_id

            if eos_token_id is not None:
                if (next_tokens == eos_token_id).all():
                    break

            yield next_tokens

            current_input_ids = next_tokens.unsqueeze(-1)
            attention_mask = torch.cat([attention_mask, torch.ones(B, 1, dtype=torch.bool)], dim=-1)

            generated += 1
            

            



class Block(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.attn = MHA(args.embed_dim, args.head_dim, args.rope_dim, args.num_attention_heads, args.num_key_value_heads, layer_idx)
        self.mlp = MLP(args.embed_dim, args.inter_dim)
        self.attn_norm = RMSNorm(args.embed_dim)
        self.mlp_norm = RMSNorm(args.embed_dim)

    def forward(self, x: torch.Tensor, **attention_kwargs) -> torch.Tensor:
        x_prime = x + self.attn(self.attn_norm(x), **attention_kwargs)
        x_double_prime = x_prime + self.mlp(self.mlp_norm(x_prime))
        return x_double_prime
