"""Lightweight hand-region classifier with an explicit non-target class."""
import numpy as np
import torch
from torch import nn

POSES=("reject","one","fist","peace","palm")


def features(points):
    p=np.asarray(points,dtype=np.float32)
    p=p-p[0]
    direction=p[9]
    scale=max(float(np.linalg.norm(direction)),1.)
    axis=direction/scale
    side=np.array([axis[1],-axis[0]],dtype=np.float32)
    if np.dot(p[5]-p[17],side)<0:
        side=-side
    normal=np.column_stack((p@side,p@axis))/scale
    lengths=np.linalg.norm(normal[[8,12,16,20]]-normal[[5,9,13,17]],axis=1)
    return np.concatenate((normal.flatten(),lengths)).astype(np.float32)


class PoseClassifier(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(46,64),nn.LayerNorm(64),nn.SiLU(),
                         nn.Linear(64,32),nn.SiLU(),nn.Linear(32,len(POSES)))
