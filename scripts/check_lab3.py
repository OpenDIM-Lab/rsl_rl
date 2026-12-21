"Check the custom RSL checkout and Isaac Lab 3 training imports in a fresh process."

import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Skip CUDA and cuDNN checks.")
    args = parser.parse_args()
    root = Path(os.getenv("TACTILE_RSL_RL_ROOT") or Path(__file__).resolve().parents[1]).expanduser().resolve()
    if not (root / "rsl_rl/runners/extrinsics_distillation_runner.py").is_file():
        sys.exit(f"Expected a Tactile Lab RSL checkout at {root}. Check TACTILE_RSL_RL_ROOT.")
    sys.path.insert(0, str(root))

    import torch
    from torch.utils.tensorboard import SummaryWriter

    import rsl_rl
    from rsl_rl.runners import ExtrinsicsDistillationRunner

    if Path(rsl_rl.__file__).resolve().parent != root / "rsl_rl":
        sys.exit(f"Unexpected RSL module: {rsl_rl.__file__}")
    print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, RSL {rsl_rl.__file__}")
    print(f"Loaded {ExtrinsicsDistillationRunner.__name__} and {SummaryWriter.__name__}")
    if not args.cpu:
        if not torch.cuda.is_available():
            sys.exit("CUDA is unavailable. Use --cpu for an import-only check.")
        print(f"GPU {torch.cuda.get_device_name()}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")
        with torch.inference_mode():
            output, _ = torch.nn.LSTM(2, 8).cuda()(torch.ones(3, 4, 2, device="cuda"))
            if not torch.isfinite(output).all():
                sys.exit("GPU LSTM returned non-finite values.")

    from isaaclab_rl.rsl_rl import RslRlActorCriticCNNCfg, RslRlVecEnvWrapper

    print(f"Loaded {RslRlActorCriticCNNCfg.__name__} and {RslRlVecEnvWrapper.__name__}")


if __name__ == "__main__":
    main()
