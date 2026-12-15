"""
Bits per byte of base models on FIXED validation sets of chosen sources, so that models pretrained on different
mixtures are compared on the same text (base_train's own val bpb uses the val split of its own mixture, which
differs between data variants). Used by docs/dedup_code_experiment.md.

    python -m scripts.base_bpb --models base:d12_fb_proxy base:d12_dedup_proxy \
        --sources fineweb_6 finemath codeparrot codeparrot_dedup --output results/dedup_code_bpb.json
"""
import json
import argparse
import torch

from nanochat.common import compute_init, autodetect_device_type
from nanochat.checkpoint_manager import load_model_spec
from nanochat.tokenizer import get_token_bytes
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.loss_eval import evaluate_bpb

parser = argparse.ArgumentParser(description="val bpb of base models on fixed validation sources")
parser.add_argument("--models", nargs="+", required=True, help="model specs, e.g. base:d12_fb_proxy")
parser.add_argument("--sources", nargs="+", required=True, help="built pretraining sources (their val split)")
parser.add_argument("--eval-tokens", type=int, default=2**21, help="tokens per (model, source)")
parser.add_argument("--device-batch-size", type=int, default=16)
parser.add_argument("--output", default=None)
args = parser.parse_args()

_, _, _, _, device = compute_init(autodetect_device_type())
results = {}
for spec in args.models:
    try:
        model, tokenizer, meta = load_model_spec(spec, device, phase="eval")
    except Exception as e:  # e.g. a run of a study that failed: skip it, evaluate the others
        print(f"{spec}: cannot load ({type(e).__name__}: {e}), skipped", flush=True)
        continue
    seq_len = meta["model_config"]["sequence_len"]
    token_bytes = get_token_bytes(device=device)
    steps = args.eval_tokens // (args.device_batch_size * seq_len)
    results[spec] = {}
    for src in args.sources:
        loader = tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, seq_len,
                                                                 split="val", mixture=[(src, 1.0)], device=device)
        with torch.no_grad():
            bpb = evaluate_bpb(model, loader, steps, token_bytes)
        results[spec][src] = float(bpb)
        print(f"{spec:<28} {src:<18} val bpb {bpb:.4f}", flush=True)
    del model
    torch.cuda.empty_cache()

if args.output:
    with open(args.output, "w") as f:
        json.dump({"eval_tokens": args.eval_tokens, "bpb": results}, f, indent=1)
    print(f"written to {args.output}")
