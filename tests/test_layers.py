import pytest
import torch

from tsfm.layers import MHA, SDPA

BATCH_SIZE = 2
SEQ_LEN = 10
D_MODEL = 64
NUM_HEADS = 4


@pytest.fixture
def mha() -> MHA:
    return MHA(d_model=D_MODEL, num_heads=NUM_HEADS, dropout=0.0)


@pytest.fixture
def x() -> torch.Tensor:
    return torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)


class TestMHA:
    def test_output_shapes(self, mha: MHA, x: torch.Tensor) -> None:
        output, weights = mha(x, x, x)
        assert output.shape == (BATCH_SIZE, SEQ_LEN, D_MODEL)
        assert weights.shape == (BATCH_SIZE, NUM_HEADS, SEQ_LEN, SEQ_LEN)

    def test_attention_weights_sum_to_one(self, mha: MHA, x: torch.Tensor) -> None:
        _, weights = mha(x, x, x)
        torch.testing.assert_close(
            weights.sum(dim=-1),
            torch.ones(BATCH_SIZE, NUM_HEADS, SEQ_LEN),
            atol=1e-6,
            rtol=0,
        )

    def test_outputs_are_finite(self, mha: MHA, x: torch.Tensor) -> None:
        output, weights = mha(x, x, x)
        assert torch.isfinite(output).all()
        assert torch.isfinite(weights).all()

    def test_param_count(self, mha: MHA) -> None:
        # 4 linear layers (Wq, Wk, Wv, Wo), each D_MODEL x D_MODEL + bias
        expected = 4 * (D_MODEL * D_MODEL + D_MODEL)
        actual = sum(p.numel() for p in mha.parameters() if p.requires_grad)
        assert actual == expected

    def test_d_model_must_be_divisible_by_num_heads(self) -> None:
        with pytest.raises(AssertionError):
            MHA(d_model=10, num_heads=3, dropout=0.0)

    def test_additive_mask_blocks_attention(self, mha: MHA, x: torch.Tensor) -> None:
        causal = torch.triu(torch.full((SEQ_LEN, SEQ_LEN), float("-inf")), diagonal=1)
        _, weights = mha(x, x, x, additive_mask=causal)
        assert torch.all(weights.triu(diagonal=1) == 0)
        torch.testing.assert_close(
            weights.sum(dim=-1),
            torch.ones(BATCH_SIZE, NUM_HEADS, SEQ_LEN),
            atol=1e-6,
            rtol=0,
        )


class TestSDPA:
    def test_matches_torch_reference(self) -> None:
        q = torch.randn(BATCH_SIZE, NUM_HEADS, SEQ_LEN, 16)
        k = torch.randn(BATCH_SIZE, NUM_HEADS, SEQ_LEN, 16)
        v = torch.randn(BATCH_SIZE, NUM_HEADS, SEQ_LEN, 16)
        out, _ = SDPA(dropout=0.0)(q, k, v, None)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
