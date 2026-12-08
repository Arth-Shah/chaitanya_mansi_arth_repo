import os
if os.environ.get("DISABLE_CUDNN") == "1":
    import torch
    torch.backends.cudnn.enabled = False
    print("[INFO] cuDNN disabled (DISABLE_CUDNN=1)")
