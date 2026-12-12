# My linear model lab

A small PyTorch project for learning how training changes **exactly two scalar parameters**, `w` and `b`. The model computes `prediction = w * input_id + b`. Both parameters start at zero on every run. CPU is the default.

For a conceptual walkthrough with screenshots, read [V0: Linear Model](concept.md).

## Files and running

```text
my_linear_model_lab/
  README.md            # Project overview and version roadmap
  LEARNING_GUIDE.md    # V0 concepts and experiments
  train.py             # Vocabulary, Dataset, model, training, inference
  data/linear.txt      # Dataset A: y = x + 7
  data/arbitrary.txt   # Dataset B: seven non-linear word mappings
  requirements.txt
  results/             # Created when you run training
```

From this folder, using Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

If the environment is already installed, activate it and run `python train.py`. This project uses only PyTorch and the Python standard library. Optional Apple GPU execution: `python train.py --device mps`. It is unnecessary for seven examples and may be slower.

## Architecture and data flow

```text
"He boy" -> lowercase + split -> ["he", "boy"] -> IDs [0, 7]
         -> Dataset sample (X=0, y=7) -> DataLoader batch
         -> model: prediction = w*X+b -> MSE against y
         -> backward -> AdamW update -> clear gradients -> next batch
```

Tokenization splits text at whitespace. For example, `text_to_token_ids("SHE GIRL", word_to_id)` returns `[1, 8]`. The reverse converter changes `[1, 8]` into `"she girl"`. Unknown words and invalid IDs raise clear errors. Each dataset line must contain two known words; empty datasets are rejected.

IDs are converted to floating-point tensors for the arithmetic. Each sample is a scalar input and a scalar target. A batch of two has input shape `[2]` and target shape `[2]`; the final one-sample batch has shape `[1]`. Scalar `w` and `b` work with either shape.

Inference uses the same vocabulary and final parameters: `"she" -> 1 -> w*1+b -> continuous prediction (say 7.98) -> round to ID 8 -> "girl"`. The printed table distinguishes the numerical prediction from the rounded ID. Python's `round` uses ties-to-even for exact halves. Predictions outside IDs 0–13 are displayed as `<out of vocabulary>` without clamping.

## Dataset, batch, iteration, epoch

| Concept | Meaning | Example in the default run |
| --- | --- | --- |
| Dataset | All training examples | Seven word pairs |
| Batch | Examples processed together | First batch: `he boy`, `she girl` |
| Iteration | One batch and one optimizer update | Compute a loss for those two pairs, then update `w,b` |
| Epoch | One pass through the DataLoader | Batch sizes `2, 2, 2, 1` |

With `shuffle=False` and `drop_last=False`, `iterations_per_epoch = ceil(7 / batch_size)`. At batch size 2, 100 epochs means `100 * 4 = 400` optimizer updates. The smaller last batch still causes one full optimizer step. For this project one iteration equals one update; there is no gradient accumulation.

## What one training iteration does

1. **Forward:** Calculate predictions using the current parameters. Starting from zero, input `2` gives `0*2+0 = 0`.
2. **Loss:** Measure error. For target `9`, this sample's squared error is `(0-9)^2 = 81`. `MSELoss` averages squared errors within a batch.
3. **Backward:** Calculate derivatives of loss with respect to the parameters. For that single example, `dL/dw = 2*(prediction-target)*X = -36`, and `dL/db = 2*(prediction-target) = -18`.
4. **Optimizer update:** AdamW uses those gradients and its running statistics to change `w,b`. With learning rate 0.1, its first update for this single example is approximately `w=0.1, b=0.1`; AdamW does not simply subtract `0.1 * gradient`.
5. **Gradient reset:** Clear accumulated gradients before the next backward pass. For example, the next batch starts without the previous batch's `-36` weight gradient. Optimizer running statistics remain intact.

Weight decay is explicitly zero so it does not pull parameters toward zero in this mathematical experiment.

## Reading the observations

Every epoch is saved in `results/<configuration>/history.csv`: epoch number, average training loss, weight, bias, and optimizer update count. The terminal shows epoch 1, every tenth epoch, and the final epoch. `predictions.csv` records all seven predictions; `summary.json` records configuration, vocabulary, final parameters, final MSE, and update counts.

The average training loss weights each batch loss by its number of samples. For batch sizes `2,2,2,1`, it is `(2*L1 + 2*L2 + 2*L3 + L4)/7`. Each batch sees parameters at a different stage of training. **Final dataset MSE** evaluates all seven examples after the last update with fixed parameters, making it the useful metric for comparing final models. A correct rounded word can still have nonzero numerical error.

Results for the same dataset, batch size, epochs, learning rate, and device overwrite that run's files. Copy the results directory before changing IDs, dataset contents, or other settings if you want to preserve a comparison.

## Experiments

Edit the constants near the top of `train.py`, or use command-line overrides. Every command starts a fresh model at `w=b=0`.

### A. Batch size — first experiment

```bash
python train.py --batch-size 1
python train.py --batch-size 2
python train.py --batch-size 7
```

Keep 100 epochs, learning rate 0.1, and Dataset A. Expected updates:

| Batch size | Iterations per epoch | Total updates |
| --- | ---: | ---: |
| 1 | 7 | 700 |
| 2 | 4 | 400 |
| 7 | 1 | 100 |

Compare final MSE, `w`, `b`, and decoded predictions. Equal epoch counts give different update counts, so these runs do not receive the same number of parameter updates. Batch gradients and their order also differ. Do not assume one batch size always wins. At batch size 2, the last sample also has its own step each epoch.

Observed on CPU with PyTorch 2.15.0 and the original IDs:

| Batch size | Total updates | Final w | Final b | Final dataset MSE | Correct rounded words |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 700 | 1.000015 | 6.999940 | 0.0000000011 | 7/7 |
| 2 | 400 | 1.020704 | 6.907300 | 0.002650 | 7/7 |
| 7 | 100 | 1.697022 | 4.228342 | 2.406564 | 1/7 |

The batch-size-7 run can represent the exact solution but has not converged at 100 epochs. Increasing that run to 1000 epochs produced `w≈1,b≈7` and all seven correct words. Small numerical differences across PyTorch versions are possible.

### B. Epochs

```bash
python train.py --batch-size 2 --epochs 1
python train.py --batch-size 2 --epochs 10
python train.py --batch-size 2 --epochs 50
python train.py --batch-size 2 --epochs 100
```

Watch `w,b` move from zero toward `1,7` and compare final MSE. For example, 10 epochs gives 40 updates; 100 gives 400. Loss need not decrease at every epoch, and 100 epochs does not guarantee exact convergence. Try 1000 epochs if parameters are still far from the known solution.

### C. Model capacity

```bash
python train.py --dataset arbitrary --batch-size 2 --epochs 100
python train.py --dataset arbitrary --batch-size 7 --epochs 3000
```

Dataset A has pairs `(0,7), (1,8), ..., (6,13)`. They all lie on `y=x+7`, so `w=1,b=7` fits every point exactly.

Dataset B has targets `[9,7,13,8,12,10,11]` for inputs `[0,1,2,3,4,5,6]`. Its first two points require `b=9,w=-2`, which would predict `5` for input `2`; the actual target is `13`. A single straight line cannot satisfy these constraints.

For Dataset B, the best possible least-squares line is `w=11/28 ≈ 0.392857`, `b=247/28 ≈ 8.821429`, with minimum dataset MSE `663/196 ≈ 3.382653`. More epochs can help approach the best line; they cannot make its error zero. Fixed-rate mini-batch AdamW can also fluctuate around an optimum. The long full-batch run helps separate optimization progress from the model's capacity limit. Keep the same batch size when making a controlled epoch comparison. In the observed 3000-epoch full-batch run, MSE reached approximately `3.382653` and only 2/7 rounded words were correct.

### D. Token ID assignment

Save your current results, then swap the IDs of `boy` and `family` in `word_to_id`:

```python
"boy": 9,
"family": 7,
```

Leave both text files unchanged and rerun Dataset A. Its targets now start `[9,8,7,10,11,12,13]`, so they no longer lie on one line. The vocabulary must retain 14 unique IDs covering 0–13; the reverse mapping is rebuilt automatically.

The relationship `he -> boy` stayed the same, but its numerical target changed from 7 to 9. Token IDs identify words; the numerical distance between IDs carries no inherent meaning. For example, ID 8 is numerically close to 7, but that does not establish a semantic relationship between `girl` and `boy`. MSE on raw IDs imposes an artificial numerical ordering, which makes this a useful training-mechanics lab with strong representational limitations. Changing IDs can break this accidental linear structure; some reassignments can preserve it.

## Configuration to change next

```python
EPOCHS = 100
BATCH_SIZE = 2
LEARNING_RATE = 0.1
DATASET_TYPE = "linear"  # or "arbitrary"
DEVICE = "cpu"
SHUFFLE = False
DROP_LAST = False
WEIGHT_DECAY = 0.0
```

Start by changing one variable at a time. Keep `DROP_LAST=False` to use all seven examples. With `DROP_LAST=True`, iterations use floor division and some examples are skipped; the final MSE still evaluates all seven. Learning rate controls update size; for example, try `--learning-rate 0.01` while holding the other variables fixed.

These are training-set observations: fitting seven examples demonstrates learning mechanics, not generalization to unseen language.
