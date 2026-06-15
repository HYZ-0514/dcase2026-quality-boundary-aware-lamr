import argparse
import os
import sys
import torch

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from config import BaseOptions
from evaluate import setup_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", required=True)
    args = parser.parse_args()

    option_manager = BaseOptions(args.config)
    option_manager.parse()
    opt = option_manager.option

    model, criterion, optimizer, lr_scheduler = setup_model(opt)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    print("trainable_parameters:", n_trainable)
    print("total_parameters:", n_total)


if __name__ == "__main__":
    main()