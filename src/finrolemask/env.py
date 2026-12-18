from __future__ import annotations
import os


def setup(seed_tokenizers_parallelism=False):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true" if seed_tokenizers_parallelism else "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def describe_hardware():
    try:
        import torch
    except ImportError:
        print("torch not installed"); return {"n_gpu": 0}
    n = torch.cuda.device_count()
    info = {"n_gpu": n, "gpus": [torch.cuda.get_device_name(i) for i in range(n)],
            "mem_gb": [round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1) for i in range(n)],
            "torch": torch.__version__}
    print(info)
    return info
