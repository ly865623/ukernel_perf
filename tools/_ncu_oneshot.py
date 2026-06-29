#!/usr/bin/env python3
"""Single launch of the fwd_for_small_topk prefill kernel for NCU profiling.
One launch only (no sanity/sweep), so `ncu -s 0 -c 1` grabs exactly this kernel.
Usage: python _ncu_oneshot.py [s_q] [s_kv] [topk]
"""
import sys
from pathlib import Path
FM = Path(__file__).resolve().parents[1] / "3rdparty" / "FlashMLA"
sys.path.insert(0, str(FM)); sys.path.insert(0, str(FM / "tests"))
import torch, flash_mla, lib  # noqa: E402

s_q = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
s_kv = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
topk = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
torch.set_default_dtype(torch.bfloat16); torch.set_default_device("cuda:0"); torch.cuda.set_device(0)
p = lib.TestParam(s_q=s_q, s_kv=s_kv, topk=topk, h_q=128, h_kv=1, d_qk=512, d_v=512,
                  seed=0, check_correctness=False, num_runs=0, have_attn_sink=True)
t = lib.generate_testcase(p)
torch.cuda.synchronize()
lib.run_flash_mla_sparse_fwd(p, t, False)   # the one launch NCU profiles
torch.cuda.synchronize()
print(f"launched small_topk s_q={s_q} s_kv={s_kv} topk={topk}")
