"""
Count the training tokens of built SFT sources, rendered exactly as scripts/chat_sft.py renders them
(each conversation truncated to max_seq_len + 1 tokens). Used to size SFT mixtures for a fixed number of SFT steps
(see docs/full_budget_baseline.md).

    python -m scripts.sft_token_stats gsm8k mbpp smoltalk tinygsm_200k metamathqa magicoder
"""
import argparse
from nanochat.tokenizer import get_tokenizer
from tasks.registry import build_task

parser = argparse.ArgumentParser(description="token counts of built SFT sources")
parser.add_argument("sources", nargs="+", help="names of built SFT sources")
parser.add_argument("--max-seq-len", type=int, default=1024, help="SFT sequence length (default: 1024, the pretraining one)")
args = parser.parse_args()

row_capacity = args.max_seq_len + 1
tok = get_tokenizer()
print(f"{'source':<14} {'rows':>9} {'tokens':>13} {'mean':>7} {'truncated':>9}")
for name in args.sources:
    train, _ = build_task(name)
    total = truncated = 0
    for i in range(len(train)):
        ids, _ = tok.render_conversation(train[i], max_tokens=row_capacity)
        total += len(ids)
        truncated += len(ids) >= row_capacity
    print(f"{name:<14} {len(train):>9,} {total:>13,} {total / len(train):>7.0f} {truncated:>9,}", flush=True)
