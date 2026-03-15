# Residual Subnet Boosting (RSB)

Residual Subnet Boosting trains a dense parent MLP while periodically extracting the most salient neurons to form a smaller **skinny** network. This skinny model learns the current residual signal and is merged back into the parent, accelerating convergence.

## Layout

```
rsb/
  README.md
  pyproject.toml
  requirements.txt
  rsb/
    ...
  experiments/
    cfgs/
      mnist_cls.yaml
      toy_regression.yaml
      cifar10_tabular.yaml
    runs/
  tests/
```

Run the CLI with:

```bash
python -m rsb.cli --cfg experiments/cfgs/mnist_cls.yaml
```
