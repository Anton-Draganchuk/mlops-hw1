import argparse
from typing import Dict, List, Tuple

BYTES_FP32 = 4

# ViT Base patch16/224 (google/vit-base-patch16-224)
MODEL_CFG = {
    "seq_len": 197,          # 14x14 patches + cls token
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_heads": 12,
}

BATCH_SIZES = [1, 4, 32, 128, 512]


def matmul_flops_bytes(m: int, n: int, k: int) -> Tuple[int, int]:
    """Return (flops, bytes) for GEMM with shapes (m, k) x (k, n)."""
    flops = 2 * m * n * k
    bytes_rw = BYTES_FP32 * (m * k + k * n + m * n)
    return flops, bytes_rw


def linear_cost(batch: int, seq_len: int, in_dim: int, out_dim: int) -> Tuple[int, int]:
    m = batch * seq_len
    n = out_dim
    k = in_dim
    return matmul_flops_bytes(m, n, k)


def gelu_cost(elements: int) -> Tuple[int, int]:
    # Approximate GELU as ~8 flops per element (tanh approx)
    flops = 8 * elements
    bytes_rw = BYTES_FP32 * 2 * elements  # read + write
    return flops, bytes_rw


def layernorm_cost(elements: int) -> Tuple[int, int]:
    # Mean + variance + normalize (~5 ops/elem), read/write once
    flops = 5 * elements
    bytes_rw = BYTES_FP32 * 2 * elements
    return flops, bytes_rw


def block_ai(batch: int) -> Dict[str, Tuple[int, int, float]]:
    cfg = MODEL_CFG
    s = cfg["seq_len"]
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    heads = cfg["num_heads"]
    head_dim = h // heads

    parts: List[Tuple[str, int, int]] = []

    # Attention projections
    for name in ("attn_q", "attn_k", "attn_v"):
        flops, bytes_rw = linear_cost(batch, s, h, h)
        parts.append((name, flops, bytes_rw))

    # QK^T
    flops_qk = 2 * batch * heads * s * s * head_dim
    bytes_qk = BYTES_FP32 * (
        2 * batch * heads * s * head_dim  # Q + K
        + batch * heads * s * s           # output scores
    )
    parts.append(("attn_qk^T", flops_qk, bytes_qk))

    # Softmax over scores
    scores = batch * heads * s * s
    parts.append(("softmax", 5 * scores, BYTES_FP32 * 3 * scores))

    # Attention * V
    flops_ctx = 2 * batch * heads * s * s * head_dim
    bytes_ctx = BYTES_FP32 * (
        batch * heads * s * s +          # attention probs
        batch * heads * s * head_dim +   # V
        batch * heads * s * head_dim     # output
    )
    parts.append(("attn_ctx", flops_ctx, bytes_ctx))

    # Output projection
    flops, bytes_rw = linear_cost(batch, s, h, h)
    parts.append(("attn_out_proj", flops, bytes_rw))

    # MLP
    flops, bytes_rw = linear_cost(batch, s, h, inter)
    parts.append(("mlp_fc1", flops, bytes_rw))

    gelu_elems = batch * s * inter
    flops, bytes_rw = gelu_cost(gelu_elems)
    parts.append(("mlp_gelu", flops, bytes_rw))

    flops, bytes_rw = linear_cost(batch, s, inter, h)
    parts.append(("mlp_fc2", flops, bytes_rw))

    # LayerNorm x2
    ln_elems = batch * s * h
    flops, bytes_rw = layernorm_cost(ln_elems)
    parts.append(("ln1", flops, bytes_rw))
    parts.append(("ln2", flops, bytes_rw))

    result: Dict[str, Tuple[int, int, float]] = {}
    for name, flops, bytes_rw in parts:
        result[name] = (flops, bytes_rw, flops / bytes_rw)
    return result


def render(batch: int, stats: Dict[str, Tuple[int, int, float]]) -> None:
    total_flops = sum(v[0] for v in stats.values())
    total_bytes = sum(v[1] for v in stats.values())
    total_ai = total_flops / total_bytes

    print(f"\nBatch={batch}")
    print(f"{'part':18s} {'GFLOPs':>12s} {'GB_rw':>12s} {'AI':>10s}")
    for name, (flops, bytes_rw, ai) in stats.items():
        print(f"{name:18s} {flops/1e9:12.3f} {bytes_rw/1e9:12.3f} {ai:10.3f}")
    print("-" * 56)
    print(f"{'total':18s} {total_flops/1e9:12.3f} {total_bytes/1e9:12.3f} {total_ai:10.3f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Arithmetic intensity per ViT block.")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=BATCH_SIZES,
        help="Batch sizes to evaluate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for bsz in args.batch_sizes:
        stats = block_ai(bsz)
        render(bsz, stats)


if __name__ == "__main__":
    main()
