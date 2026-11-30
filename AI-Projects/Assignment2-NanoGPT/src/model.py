"""The classes and functions of the submitted notebook, loaded straight from its cells (nothing is retyped)."""
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from extract import CELLS

# GPTConfig, attention, MLP, Block, GPT, learning-rate schedule, compute accounting, RoPE
CODE_CELLS = (23, 25, 28, 31, 34, 37, 48, 51, 119)


def load():
    space = {"__name__": "submitted_notebook", "math": math, "os": os, "time": time, "json": json, "torch": torch,
             "nn": nn, "F": F, "dataclass": dataclass, "asdict": asdict, "device": "cpu"}
    for i in CODE_CELLS:
        exec("".join(CELLS[i]["source"]), space)
    return space
