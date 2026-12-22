# Trained models

| File | Model | Trainable parameters | Used for |
|---|---|---|---|
| `zimdt_fiducial.pt` | single stream ("time only"), 22 layers | 5,181,536 | every result in the paper unless stated otherwise |
| `zimdt_two_stream.pt` | time and frequency streams with cross-attention, 8 layers per stream | 5,183,398 | the "full" variant of the ablation study |

The paper quotes 5,181,555 and 5,183,417 parameters; those counts include 19 fixed normalisation constants
that are stored with the weights but not trained.

Both were trained for 50,000 steps with seed 0 (`scripts/train_fiducial.sh` and `scripts/run_ablations.sh`).
Each file holds the network weights, the scaling constants and the calibrated uncertainty scale factors, and both
configurations (`model_cfg`, `data_cfg`) it was trained with, so `zimdt.predict.load_model` needs nothing else.
The `data_dir` stored inside `data_cfg` is the folder on the cluster where the noise spectra lived; it is not read
at prediction time.

SHA-256:

```
68044d024d6048a6556d8510362f8fb32f2cab49892a580b18991d2216bcc9fa  zimdt_fiducial.pt
25a21cba34310d65735698222e31c074d027131868cf7610395f0436a6e2aa99  zimdt_two_stream.pt
```

The second seed of each variant, and the other ablation variants, are not included. They can be rebuilt with
`scripts/run_ablations.sh`.
