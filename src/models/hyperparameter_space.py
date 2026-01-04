from hyperopt import hp

## Space of parameter for each model
HYPEROPT_SPACE = {
    "NLinear": {
        "batch_size": hp.quniform("batch_size", 8, 512, 4),
    },
    "DLinear": {
        "batch_size": hp.quniform("batch_size", 8, 512, 4),
        "kernel_size": hp.quniform("kernel_size", 3, 63, 3),
    },
    "PatchTST": {
        "n_heads": hp.quniform("n_heads", 4, 16, 4),  # d_model에 맞추기(안맞을 경우 후처리)
        "num_layers": hp.quniform("num_layers", 1, 4, 1),
        "d_model": hp.choice("d_model", [128, 256, 512, 1024]),
        "d_ff_mul": hp.choice("d_ff_mul", [2, 4]),  # 후처리: d_ff = d_ff_mul * d_model
        "dropout": hp.quniform("dropout", 0.0, 0.3, 0.05),
    },
    "ITransformer": {
        "n_heads": hp.quniform("n_heads", 4, 16, 4),  # d_model에 맞추기(안맞을 경우 후처리)
        "e_layers": hp.quniform("e_layers", 1, 4, 1),
        "d_model": hp.choice("d_model", [128, 256, 512, 1024]),
        "d_ff_mul": hp.choice("d_ff_mul", [2, 4]),  # 후처리: d_ff = d_ff_mul * d_model
        "dropout": hp.quniform("dropout", 0.0, 0.3, 0.05),
    },
    "TSMixer": {
        "depth": hp.quniform("depth", 2, 8, 2),
        "expansion_factor": hp.quniform("expansion_factor", 1, 5, 0.25),
        "activation": hp.choice("activation", ["relu", "gelu"]),
        "dropout": hp.quniform("dropout", 0.0, 0.9, 0.1),
    },
}
