from torch import nn
import torch
import math
from einops import rearrange

class PositionalEmbedding(nn.Module):
    pass

class PatchNorm(nn.Module):
    pass

class SDPA(nn.Module):
    """ Scaled Dot Product Attention """
    def __init__(self, dropout: float)-> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)


    def forward(
        self,
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor, 
        additive_mask: torch.Tensor | None,
    )-> tuple[torch.Tensor, torch.Tensor]: 
        """
        Computes scaled dot-product attention:

            Attention(Q, K, V) = softmax(QK^T / sqrt(d_k) + M) V

        Dimensions:
            B       : batch size
            H       : number of attention heads (optional)
            Lq      : query sequence length
            Lk      : key/value sequence length
            d_k     : query/key feature dimension
            d_v     : value feature dimension

        Args:
            q: Query tensor, shape (..., Lq, d_k).
            k: Key tensor, shape (..., Lk, d_k).
            v: Value tensor, shape (..., Lk, d_v).
            additive_mask: Additive mask, broadcastable to (..., Lq, Lk).

        Returns:
            attn_output: shape (..., Lq, d_v).
            attn_weights: shape (..., Lq, Lk).
        """
        d_k = k.size(-1)
        score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if additive_mask is not None:
            score = score + additive_mask
        attn_weights = torch.softmax(score, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        return attn_output, attn_weights

class MHA(nn.Module):
    """ Multi-Head Attention """
    def __init__(
        self,
        d_model: int, 
        num_heads: int,
        dropout: float
    )-> None:
        super().__init__()
        self.d_model = d_model # input dimension of the (embedded) data
        self.num_heads = num_heads 
   
        # in the original paper, there was a design choice to keep the inner dimension of the 
        # concatenated heads equal to the input dimension of the data, and its enforced by 
        # setting head_dim = d_model // num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.head_dim = d_model // num_heads

        self.inner_dim = d_model # dimension of the concatenated heads
        self.Wq = nn.Linear(d_model, self.inner_dim) 
        self.Wk = nn.Linear(d_model, self.inner_dim) 
        self.Wv = nn.Linear(d_model, self.inner_dim) 

        # casting the concatenated heads back to the input dimension of the (embedded) data
        self.Wo = nn.Linear(self.inner_dim, d_model)

        self.sdpa = SDPA(dropout)

    def forward(
        self,
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor, 
        additive_mask: torch.Tensor | None = None,
    )-> tuple[torch.Tensor, torch.Tensor]: 

        """
        Multi-Head Self-Attention.

            MHA(X) = Concat(head_1, ..., head_H) Wo

            head_i = SDPA(X Wq_i, X Wk_i, X Wv_i)

        Dimensions:
            B         : batch size
            L         : sequence length
            d_model   : input/output embedding dimension
            H         : number of attention heads
            d_head    : feature dimension per head = d_model / H
            d_inner   : concatenated head dimension = H * d_head = d_model

        Args:
            q, k, v: Input representations, each of shape (B, L, d_model).
            additive_mask: Additive attention mask, broadcastable to (B, H, L, L).

        Returns:
            attn_output: shape (B, L, d_model).
            attn_weights: shape (B, H, L, L).
        """
        # reshape q,k,v to the shape of concatenated heads
        q, k, v = self.Wq(q), self.Wk(k), self.Wv(v)
        # now we can safely split to multiple heads. rearranging the concatenard heads to batch x num_heads x seq_len x head_dim
        q = rearrange(q, 'b l (h d) -> b h l d', h=self.num_heads, d=self.head_dim)
        k = rearrange(k, 'b l (h d) -> b h l d', h=self.num_heads, d=self.head_dim)
        v = rearrange(v, 'b l (h d) -> b h l d', h=self.num_heads, d=self.head_dim)
        # sdpa works on the last two dims so it works out of the box:
        attn_output, attn_weights = self.sdpa(q, k, v, additive_mask)
        # rearranging the output of the concatenated heads back to batch x seq_len x inner_dim
        attn_output = rearrange(attn_output, 'b h l d -> b l (h d)')

        attn_output = self.Wo(attn_output)
        return attn_output, attn_weights

class TransformerBlock(nn.Module):
    pass

class Transformer(nn.Module):
    pass


if __name__ == "__main__":

    torch.manual_seed(42)
    batch_size = 2
    seq_len = 10
    d_model = 64
    num_heads = 4
    mha = MHA(d_model=d_model, num_heads=num_heads, dropout=0.0)
    x = torch.randn(batch_size, seq_len, d_model)
    output, weights = mha(x, x, x)
    # Shape checks
    assert output.shape == (batch_size, seq_len, d_model)
    assert weights.shape == (batch_size, num_heads, seq_len, seq_len)
    # Attention weights should sum to 1 across keys (before dropout)
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(batch_size, num_heads, seq_len),
        atol=1e-6,
    )
    # Numerical stability
    assert torch.isfinite(output).all() and torch.isfinite(weights).all()
    print("pass")
    print(f"Input:   {x.shape}")
    print(f"Output:  {output.shape}")
    print(f"Weights: {weights.shape}")