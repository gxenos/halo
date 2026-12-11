"""Extend Gemma-4-26B-A4B-it with +258 byte tokens and LBM sub-token embedding initialization."""

from __future__ import annotations

import argparse
import logging
import os

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoProcessor

from binary_writing.byte_tokens import (
    ALL_NEW_TOKENS,
    BYTES_END,
    BYTES_START,
    build_added_tokens,
    decode_bytes,
    encode_bytes,
)
from halo.checkpoint.tools.offline_export import resolve_checkpoint_source, save_full_checkpoint
from halo.log import configure_cli_logging
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.model_preparation import auto_load_model
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "google/gemma-4-26B-A4B-it"
DEFAULT_HUB_REPO_ID = "gxenos/gemma4-26b-byte258-init"


def _unit(vec: torch.Tensor) -> torch.Tensor:
    return vec / (vec.norm() + 1e-8)


def _compute_lbm_row(
    base_w: torch.Tensor,
    target_norm: torch.Tensor,
    *token_id_groups: list[int],
) -> torch.Tensor:
    """Average embedding vectors across sub-token groups and normalize to target_norm."""
    group_means = [base_w[ids].mean(dim=0) for ids in token_id_groups]
    vec = torch.stack(group_means, dim=0).mean(dim=0)
    return vec * (target_norm / (vec.norm() + 1e-8))


def _initialize_rows_on_weight(
    weight: torch.Tensor,
    orig_vocab_size: int,
    new_vocab_size: int,
    tok_count: int,
    byte_ids: list[int],
    start_id: int,
    end_id: int,
    ids_space: list[list[int]],
    ids_hex: list[list[int]],
    ids_hi: list[list[int]],
    ids_lo: list[list[int]],
    native_byte_ids: list[int],
    ids_start: list[int],
    ids_end: list[int],
) -> dict[str, float]:
    """Apply asymmetric nibble-weighted LBM + native byte-fallback init in float32."""
    base_w = weight[:orig_vocab_size].detach().float()
    norms = base_w.norm(dim=-1)
    target_norm = norms[norms > 0].mean()

    for i in range(256):
        e_space = _unit(base_w[ids_space[i]].mean(dim=0))
        e_hex = _unit(base_w[ids_hex[i]].mean(dim=0))
        e_hi = _unit(base_w[ids_hi[i]].mean(dim=0))
        e_lo = _unit(base_w[ids_lo[i]].mean(dim=0))
        e_native = base_w[native_byte_ids[i]]
        if e_native.norm() > 0:
            vec = 0.35 * e_space + 0.25 * e_hex + 0.22 * e_hi + 0.08 * e_lo + 0.10 * _unit(e_native)
        else:
            vec = 0.38 * e_space + 0.28 * e_hex + 0.24 * e_hi + 0.10 * e_lo
        vec = vec * (target_norm / (vec.norm() + 1e-8))
        weight[byte_ids[i]].copy_(vec.to(weight.dtype))

    start_vec = _compute_lbm_row(base_w, target_norm, ids_start)
    end_vec = _compute_lbm_row(base_w, target_norm, ids_end)
    weight[start_id].copy_(start_vec.to(weight.dtype))
    weight[end_id].copy_(end_vec.to(weight.dtype))

    if new_vocab_size > tok_count:
        pad_vec = base_w.mean(dim=0).to(weight.dtype)
        weight[tok_count:new_vocab_size].copy_(pad_vec.unsqueeze(0).expand(new_vocab_size - tok_count, -1))

    all_new_ids = byte_ids + [start_id, end_id]
    written = weight[all_new_ids].detach().float()
    if not torch.isfinite(written).all():
        raise RuntimeError("Non-finite values found in initialized byte/delimiter embeddings.")

    written_norms = written.norm(dim=-1)
    rel_err = ((written_norms - target_norm).abs() / target_norm).max().item()
    if rel_err > 0.05:
        raise RuntimeError(f"Initialized embedding norm drift {rel_err:.4f} exceeds 5% tolerance.")

    byte_mat = F.normalize(weight[byte_ids].detach().float(), dim=-1)
    cos = byte_mat @ byte_mat.T
    cos_off = cos.masked_fill(torch.eye(256, dtype=torch.bool), -2.0)
    flat_idx = int(cos_off.argmax().item())
    bad_i, bad_j = divmod(flat_idx, 256)
    off_max = cos_off[bad_i, bad_j].item()
    off_mean = cos[~torch.eye(256, dtype=torch.bool)].mean().item()
    if off_max >= 0.999:
        raise RuntimeError(
            f"Byte embeddings are degenerate: max off-diagonal cosine={off_max:.6f} "
            f"at pair (0x{bad_i:02x}, 0x{bad_j:02x})."
        )

    return {
        "target_norm": target_norm.item(),
        "written_norm_min": written_norms.min().item(),
        "written_norm_max": written_norms.max().item(),
        "max_rel_norm_err": rel_err,
        "byte_cos_mean": off_mean,
        "byte_cos_max": off_max,
    }


def init_tokenizer_and_model(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    output_dir: str,
    pad_to_multiple_of: int = 64,
    dtype: str = "bfloat16",
    push_to_hub: bool = False,
    hub_repo_id: str = DEFAULT_HUB_REPO_ID,
    private: bool = True,
) -> None:
    """Extend tokenizer, resize and initialize embeddings, verify, save, and optionally push."""
    resolved_source = resolve_checkpoint_source(model_id)
    logger.info("Resolved source checkpoint: %s", resolved_source)

    processing_class = load_processing_class(resolved_source)
    if processing_class is None:
        raise RuntimeError(f"Failed to load processing_class from {resolved_source}")
    tokenizer = resolve_tokenizer(processing_class)

    orig_vocab_size = len(tokenizer)
    logger.info("Original tokenizer length: %d", orig_vocab_size)
    if orig_vocab_size != 262144:
        logger.warning("Expected orig_vocab_size=262144 for Gemma 4 26B, got %d", orig_vocab_size)

    # Pre-extension baselines for parity verification.
    probe_texts = {
        "english": "Write a standalone Linux x86-64 ELF64 binary that reads stdin and prints the byte count.",
        "math_1": "2 + 2 = 4",
        "math_2": "17 * 23 = 391",
        "code": "int main(void) { return 0; }\n\ndef solve(x: int) -> int:\n    return x * 2\n",
    }
    baseline_ids = {k: tokenizer.encode(v, add_special_tokens=False) for k, v in probe_texts.items()}
    chat_conv = [
        {"role": "user", "content": "What is 17 * 23? Show brief reasoning."},
        {"role": "assistant", "content": "17 * 20 = 340 and 17 * 3 = 51, so 340 + 51 = 391."},
    ]
    baseline_chat_rendered = tokenizer.apply_chat_template(chat_conv, tokenize=False, add_generation_prompt=False)
    baseline_chat_ids = tokenizer.encode(baseline_chat_rendered, add_special_tokens=False)

    # Pre-compute sub-token IDs for asymmetric nibble-weighted LBM + native byte-fallback init.
    ids_space = [tokenizer.encode(f" {i:02x}", add_special_tokens=False) for i in range(256)]
    ids_hex = [tokenizer.encode(f"0x{i:02x}", add_special_tokens=False) for i in range(256)]
    ids_hi = [tokenizer.encode(f"{i:02x}"[0], add_special_tokens=False) for i in range(256)]
    ids_lo = [tokenizer.encode(f"{i:02x}"[1], add_special_tokens=False) for i in range(256)]
    native_byte_ids = [tokenizer.convert_tokens_to_ids(f"<0x{i:02X}>") for i in range(256)]
    ids_start = tokenizer.encode("binary ELF start", add_special_tokens=False)
    ids_end = tokenizer.encode("binary ELF end", add_special_tokens=False)

    for idx, (s_ids, h_ids, hi_ids, lo_ids, nat_id) in enumerate(
        zip(ids_space, ids_hex, ids_hi, ids_lo, native_byte_ids, strict=True)
    ):
        if not s_ids or not h_ids or not hi_ids or not lo_ids:
            raise RuntimeError(f"Empty sub-token encoding for byte 0x{idx:02x}")
        if max(s_ids + h_ids + hi_ids + lo_ids) >= orig_vocab_size:
            raise RuntimeError(f"Out-of-range sub-token ID for byte 0x{idx:02x}")
        if not (0 <= nat_id < orig_vocab_size):
            raise RuntimeError(f"Missing or out-of-range native byte token <0x{idx:02X}>: {nat_id}")
    if not ids_start or not ids_end:
        raise RuntimeError("Empty sub-token encoding for delimiter phrases")

    # Add the 258 new tokens with special=False, normalized=False, lstrip=False, rstrip=False.
    num_added = tokenizer.add_tokens(build_added_tokens())
    tok_count = len(tokenizer)
    logger.info("Added %d tokens; new len(tokenizer)=%d", num_added, tok_count)
    if num_added != 258 or tok_count != orig_vocab_size + 258:
        raise RuntimeError(f"Expected +258 tokens, got num_added={num_added}, len={tok_count}")

    # Verify non-byte tokenization is 100% identical.
    for key, text in probe_texts.items():
        after_ids = tokenizer.encode(text, add_special_tokens=False)
        if after_ids != baseline_ids[key]:
            raise RuntimeError(f"Tokenization drift on {key}: {baseline_ids[key]} != {after_ids}")
    after_chat_rendered = tokenizer.apply_chat_template(chat_conv, tokenize=False, add_generation_prompt=False)
    after_chat_ids = tokenizer.encode(after_chat_rendered, add_special_tokens=False)
    if after_chat_rendered != baseline_chat_rendered or after_chat_ids != baseline_chat_ids:
        raise RuntimeError("Chat-template tokenization changed after adding byte tokens!")

    # Verify every new token is a single token and survives skip_special_tokens=True.
    for tok in ALL_NEW_TOKENS:
        enc = tokenizer.encode(tok, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"Token {tok!r} encoded to {len(enc)} tokens: {enc}")
        for skip_special in (False, True):
            dec = tokenizer.decode(enc, skip_special_tokens=skip_special)
            if dec != tok:
                raise RuntimeError(f"Token {tok!r} decoded to {dec!r} with skip_special_tokens={skip_special}")

    all_bytes_str = encode_bytes(bytes(range(256)))
    all_bytes_ids = tokenizer.encode(all_bytes_str, add_special_tokens=False)
    if len(all_bytes_ids) != 258:
        raise RuntimeError(f"Expected 258 tokens for 256 bytes + delimiters, got {len(all_bytes_ids)}")
    decoded_str = tokenizer.decode(all_bytes_ids, skip_special_tokens=True)
    if decode_bytes(decoded_str) != bytes(range(256)):
        raise RuntimeError("256-byte tokenizer encode/decode round-trip failed!")
    logger.info("Tokenizer verification passed: 1.0 token/byte, zero drift on English/math/code/chat.")

    # Load full multimodal model on CPU.
    logger.info("Loading model %s on CPU in dtype=%s...", resolved_source, dtype)
    model = auto_load_model(
        resolved_source,
        trust_remote_code=False,
        dtype=DTYPE_BY_NAME[dtype],
        device_map="cpu",
    )
    in_emb = model.get_input_embeddings()
    orig_embed_scale = getattr(in_emb, "embed_scale", None)
    orig_embed_scale_val = orig_embed_scale.clone() if isinstance(orig_embed_scale, torch.Tensor) else orig_embed_scale
    orig_scalar_embed_scale = getattr(in_emb, "scalar_embed_scale", None)
    logger.info(
        "Loaded %s; orig embed_shape=%s, embed_scale=%s, scalar_embed_scale=%s",
        type(model).__name__,
        tuple(in_emb.weight.shape),
        orig_embed_scale_val,
        orig_scalar_embed_scale,
    )

    model.resize_token_embeddings(tok_count, pad_to_multiple_of=pad_to_multiple_of, mean_resizing=False)
    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    new_vocab_size = in_emb.weight.shape[0]
    expected_padded = ((tok_count + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    if new_vocab_size != expected_padded:
        raise RuntimeError(f"Expected resized vocab_size={expected_padded}, got {new_vocab_size}")
    text_cfg = model.config.get_text_config()
    if text_cfg.vocab_size != new_vocab_size:
        raise RuntimeError(f"text_config.vocab_size={text_cfg.vocab_size} != {new_vocab_size}")

    tied = out_emb is not None and (out_emb.weight is in_emb.weight)
    logger.info(
        "Resized embeddings to %s (text_config.vocab_size=%d, vocab_size_per_layer_input=%s, tied=%s)",
        tuple(in_emb.weight.shape),
        text_cfg.vocab_size,
        getattr(text_cfg, "vocab_size_per_layer_input", None),
        tied,
    )

    # Verify embed_scale preserved.
    cur_embed_scale = getattr(in_emb, "embed_scale", None)
    if isinstance(orig_embed_scale_val, torch.Tensor) and isinstance(cur_embed_scale, torch.Tensor):
        if not torch.equal(orig_embed_scale_val, cur_embed_scale):
            logger.warning("embed_scale changed during resize; restoring original value.")
            cur_embed_scale.copy_(orig_embed_scale_val)

    byte_ids = [tokenizer.convert_tokens_to_ids(f"<b:{i:02x}>") for i in range(256)]
    start_id = tokenizer.convert_tokens_to_ids(BYTES_START)
    end_id = tokenizer.convert_tokens_to_ids(BYTES_END)

    with torch.no_grad():
        in_stats = _initialize_rows_on_weight(
            in_emb.weight,
            orig_vocab_size,
            new_vocab_size,
            tok_count,
            byte_ids,
            start_id,
            end_id,
            ids_space,
            ids_hex,
            ids_hi,
            ids_lo,
            native_byte_ids,
            ids_start,
            ids_end,
        )
        logger.info("Initialized input embeddings (LBM stats): %s", in_stats)
        if out_emb is not None and not tied:
            out_stats = _initialize_rows_on_weight(
                out_emb.weight,
                orig_vocab_size,
                new_vocab_size,
                tok_count,
                byte_ids,
                start_id,
                end_id,
                ids_space,
                ids_hex,
                ids_hi,
                ids_lo,
                native_byte_ids,
                ids_start,
                ids_end,
            )
            logger.info("Initialized untied output embeddings (LBM stats): %s", out_stats)

    os.makedirs(output_dir, exist_ok=True)
    logger.info("Saving full checkpoint via Halo save_full_checkpoint to %s...", output_dir)
    save_full_checkpoint(
        model,
        output_dir,
        processing_class=processing_class,
        source_dir=resolved_source,
        include_resume_sidecars=False,
    )

    # Reload processor/tokenizer from disk to verify persisted artifact.
    reloaded_proc = AutoProcessor.from_pretrained(output_dir)
    reloaded_tok = resolve_tokenizer(reloaded_proc)
    if len(reloaded_tok) != tok_count:
        raise RuntimeError(f"Reloaded tokenizer len={len(reloaded_tok)} != {tok_count}")
    reloaded_ids = reloaded_tok.encode(all_bytes_str, add_special_tokens=False)
    if len(reloaded_ids) != 258 or decode_bytes(reloaded_tok.decode(reloaded_ids, skip_special_tokens=True)) != bytes(range(256)):
        raise RuntimeError("Reloaded tokenizer 256-byte round-trip failed!")
    logger.info("Reloaded processor/tokenizer verified cleanly from %s.", output_dir)

    if push_to_hub:
        api = HfApi()
        api.create_repo(repo_id=hub_repo_id, repo_type="model", private=private, exist_ok=True)
        logger.info("Uploading %s to HF repo %s (private=%s)...", output_dir, hub_repo_id, private)
        commit_info = api.upload_folder(
            folder_path=output_dir,
            repo_id=hub_repo_id,
            repo_type="model",
            commit_message=(
                f"Initialize {model_id} with +258 byte tokens "
                f"(LBM sub-token avg init, len={tok_count}, padded_vocab={new_vocab_size})"
            ),
        )
        logger.info("Uploaded checkpoint to %s: %s", hub_repo_id, commit_info.commit_url)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extend Gemma-4 tokenizer with +258 byte tokens and LBM init")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--pad_to_multiple_of", type=int, default=64)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=sorted(DTYPE_BY_NAME.keys()))
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_repo_id", type=str, default=DEFAULT_HUB_REPO_ID)
    parser.add_argument("--public", action="store_true", help="Make HF repo public (default is private)")
    return parser.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    init_tokenizer_and_model(
        model_id=args.model_id,
        output_dir=args.output_dir,
        pad_to_multiple_of=args.pad_to_multiple_of,
        dtype=args.dtype,
        push_to_hub=args.push_to_hub,
        hub_repo_id=args.hub_repo_id,
        private=not args.public,
    )


if __name__ == "__main__":
    main()
