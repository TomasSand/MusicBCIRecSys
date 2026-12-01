from enum import Enum


class PipelineStages(Enum):
    PREPROCESS = "preprocess"
    TRAIN = "train"
    SIMULATE = "simulate"
    SERVE = "serve"
    SERVE_WARPREC = "serve_warprec"
