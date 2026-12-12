# V0: Linear Model

This guide explains the ideas behind our [two-parameter implementation](train.py). For setup commands, experiment configurations, and recorded observations, see the [learning guide](LEARNING_GUIDE.md).

## 1. Understanding our model

A linear model with two trainable parameters has only two degrees of freedom: weight (`w`) and bias (`b`).

It learns a straight-line relationship:

$$
y = wx + b
$$

- **Weight (`w`):** Controls the slope of the line.
- **Bias (`b`):** Controls where the line intersects the Y-axis.

![Two-parameter model illustration showing weight, bias, and the straight line y = x + 1](v0-attachments/two-parameter-linear-model.png)

*The screenshot illustrates `w = 1, b = 1`. Dataset A instead uses `w = 1, b = 7`. The graph shows input and output axes; the two trainable parameters are the adjustable slope and intercept.*

**Example:** Suppose our training data follows this relationship:

| Input (x) | Expected output (y) |
| ---: | ---: |
| 0 | 7 |
| 1 | 8 |
| 2 | 9 |
| 3 | 10 |

The model can learn:

$$
y = x + 7
$$

If we trained only on those four pairs, the learned rule could also predict an output for the unseen input `x = 4`, giving `y = 11`. Our actual Dataset A includes all seven inputs from `0` through `6`, so `4` is already a training example in the project.

**Key takeaway:** The model represents its predictions using a shared mathematical relationship. It does not store a separate entry for every input-output pair. It can only represent relationships that fit a straight line.

## 2. Why not use a HashMap?

Our current two-parameter model could easily be replaced by a HashMap, or a Python dictionary, for this particular token-mapping task. A dictionary would store all seven mappings exactly.

So why are we experimenting with a trainable model? To understand how parameters learn from examples.

| HashMap | Our linear model |
| --- | --- |
| Stores explicit key-value mappings | Learns a numerical relationship |
| Memorizes known entries | Fits a mathematical rule |
| Requires an existing mapping for lookup | Can produce outputs for unseen numerical inputs |
| Uses lookup | Uses computation |
| Does not learn patterns from examples | Adjusts parameters using training data |

**Example:**

```python
mapping = {
    "he": "boy",
    "she": "girl",
    "they": "family",
}
```

A HashMap retrieves these exact mappings. It cannot automatically infer a new mapping from them. Our linear model can learn a numerical rule and apply it to an unseen input.

**Important limitation:** Useful generalization requires a meaningful numerical relationship. Token IDs are categorical identifiers, without inherent numerical distances or ordering. In this lab, the chosen IDs happen to make Dataset A linear. A prediction for an arbitrary ID is not evidence of understanding a word's meaning. Outputs can also fall outside the vocabulary.

Neither this linear model nor a HashMap naturally understands language context.

## 3. Forward Pass

**Technical definition:** The forward pass is the process of passing input data through the model to generate a prediction.

In our model:

$$
\mathrm{prediction} = (\mathrm{input} \times \mathrm{weight}) + \mathrm{bias}
$$

**Example:**

```python
prediction = model(X)
```

Suppose:

- Input = 2
- Weight = 1
- Bias = 7

The model calculates:

$$
\mathrm{prediction} = (2 \times 1) + 7 = 9
$$

The output is the model's continuous numerical prediction. During training it might be `8.95` instead of exactly `9`. We round only for decoding during inference, keeping the continuous output for loss calculation and gradients.

**Remember:** Calling `model(X)` invokes the model's `forward()` method through PyTorch's `nn.Module` machinery.

## 4. MSELoss: Measuring prediction error

**Technical definition:** Mean Squared Error calculates the average of the squared differences between predicted and actual values.

$$
\mathrm{MSE} = \frac{1}{n}\sum_{i=1}^{n}(\mathrm{prediction}_i-\mathrm{target}_i)^2
$$

Here, `n` is the number of predictions being compared. With one scalar prediction per sample, `nn.MSELoss()` averages over the samples in the batch.

**Example:** Suppose the expected output is `10` and the model prediction is `8`:

$$
\mathrm{Loss} = (8-10)^2 = 4
$$

A larger absolute prediction error produces a larger squared error for that prediction.

**Why do we need it?** The model needs a measurable signal describing how far its predictions are from the expected outputs. MSE provides that signal.

**Important:** MSE measures numerical error. It does not directly measure whether the predicted token is the correct categorical class. A prediction of `7.9` rounds to the correct ID `8`, but still contributes `(7.9 - 8)^2 = 0.01` to the squared error.

Our epoch average weights each batch loss by its number of samples. The separately printed **final dataset MSE** evaluates all seven samples with the final parameters held fixed.

## 5. Backpropagation and Gradients

**Technical definition:** Backpropagation calculates how each trainable parameter contributes to the loss using the chain rule.

In our model, the two trainable parameters are weight (`w`) and bias (`b`). We want to know:

- How much does changing the weight affect the loss?
- How much does changing the bias affect the loss?

These sensitivities are called gradients or partial derivatives.

```python
loss.backward()
```

This tells PyTorch's Autograd engine to calculate the gradients and accumulate them in each parameter's `.grad` attribute: `model.w.grad` and `model.b.grad`.

**Example:** For a single sample with `x = 2`, target `9`, and initial `w = b = 0`, the prediction is `0` and loss is `81`:

$$
\frac{\partial L}{\partial w} = 2(\mathrm{prediction}-\mathrm{target})x = 2(0-9)2 = -36
$$

$$
\frac{\partial L}{\partial b} = 2(\mathrm{prediction}-\mathrm{target}) = 2(0-9) = -18
$$

For this sample, increasing either parameter slightly would reduce the loss. For a batch, MSE averages the samples' gradient contributions.

**Remember the difference:**

- `MSELoss` calculates the prediction error.
- Autograd calculates the gradients of that error.
- `loss.backward()` triggers the gradient calculation.

**Important:** Backpropagation calculates gradients. It does not update the model parameters.

## 6. Optimizer: Updating model weights

**Technical definition:** An optimizer uses calculated gradients to update trainable parameters with the aim of reducing loss.

For a basic gradient descent update:

$$
w_{\mathrm{new}} = w_{\mathrm{old}} - \mathrm{learning\_rate} \times \mathrm{gradient}
$$

The same principle applies to the bias.

**Example:** Suppose the current weight is `2.0`, the gradient is `0.5`, and the learning rate is `0.1`:

$$
w_{\mathrm{new}} = 2.0 - (0.1 \times 0.5) = 1.95
$$

This example shows plain gradient descent. **Our project uses AdamW**, which adapts updates using running estimates of gradients and squared gradients. Its update is not simply learning rate times the current gradient.

```python
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.1, weight_decay=0.0
)
optimizer.step()
```

`optimizer.step()` applies the parameter updates. Weight decay is explicitly zero so it does not pull parameters toward zero in this experiment.

**Remember:** Gradients describe how loss changes with parameters. The optimizer determines the updates. An update does not guarantee that the loss decreases on every sample or every batch.

## 7. The complete training flow

These operations work together to train our model:

```python
optimizer.zero_grad(set_to_none=True)

prediction = model(X)

loss = loss_fn(prediction, y.float())

loss.backward()

optimizer.step()
```

| Step | Operation | Responsibility |
| --- | --- | --- |
| 1 | `zero_grad()` | Clears previously accumulated gradients |
| 2 | `model(X)` | Runs the forward pass and makes predictions |
| 3 | `loss_fn()` | Calculates prediction error |
| 4 | `loss.backward()` | Calculates gradients |
| 5 | `optimizer.step()` | Updates model parameters |

**The big picture:** Forward pass → Calculate loss → Backpropagation → Update parameters. This cycle repeats throughout training.

**How this matches `train.py`:** Our script clears gradients once before training, then clears them immediately after each optimizer update. That makes them clear before the next backward pass, just like the example above. Resetting gradients does not reset the learned parameters or AdamW's running statistics. Targets are already floating-point tensors in our Dataset, so the training function does not need another `y.float()` conversion.

**Example:** Without a gradient reset, a weight gradient of `-36` from one backward pass would be added to the next gradient. Our loop clears it so each update uses gradients from the current batch.

## 8. Batch Size, Iterations and Epochs

These three terms describe different aspects of the training process. The examples below assume `shuffle=False`, `drop_last=False`, and one optimizer update per batch, as in our default configuration.

### Batch Size

**Technical definition:** Batch size determines how many training samples are processed together in one iteration.

Imagine our dataset contains seven training relationships:

| Batch size | Batches per epoch |
| ---: | ---: |
| 1 | 7 |
| 2 | 4 |
| 3 | 3 |
| 7 | 1 |

With batch size `2`, the DataLoader sends samples in batches of `2, 2, 2, 1`. The final incomplete batch is included because `drop_last=False`.

Every batch goes through the forward pass, loss calculation, backpropagation, and optimizer update.

### Iteration / Training Step

**Technical definition:** One iteration is one batch-processing cycle. When we call `optimizer.step()` once per batch, each iteration produces one optimizer update.

![Iterations per epoch formula using the ceiling of dataset size divided by batch size, with seven samples and batch size two](v0-attachments/iterations-per-epoch.png)

*The ceiling rounds up, so the remaining single sample gets its own batch.*

For seven samples with batch size `2`:

$$
\mathrm{Iterations\ per\ epoch} = \left\lceil \frac{7}{2} \right\rceil = 4
$$

So we perform four optimizer updates in one epoch. With `drop_last=True`, incomplete batches would be discarded and this calculation would use floor division instead.

### Epoch

**Technical definition:** One epoch represents one complete pass through the training dataset when all samples are included.

When we set:

```python
EPOCHS = 100
```

Our model sees the same seven training relationships 100 times:

- **First epoch:** The first batch uses the initial parameters. Each later batch uses the parameters updated by earlier batches.
- **Second epoch:** It starts with parameters updated during the first epoch.
- **Third epoch:** It continues adjusting those parameters.

Epoch boundaries do not reset the model or the optimizer.

### How are they connected?

- **Batch size:** How much data is processed together in one batch.
- **Iteration:** One processing cycle for a batch; the iteration count is the number of batches processed.
- **Epoch:** One pass through the dataset; the epoch count is the number of passes.

Assuming one optimizer update per batch:

$$
\mathrm{Total\ Updates} = \mathrm{Iterations\ per\ Epoch} \times \mathrm{Epochs}
$$

For seven samples, batch size `2`, and 100 epochs:

$$
4 \times 100 = 400\ \mathrm{updates}
$$

At batch sizes `1`, `2`, and `7`, the same 100 epochs produce `700`, `400`, and `100` updates respectively. Equal epoch counts do not mean equal update counts; batch gradients differ too.

## 9. Does training for more epochs always improve the model?

Not necessarily. More epochs give the model more opportunities to adjust its parameters, but do not guarantee better performance.

Two useful concepts are:

- **Overfitting:** The model fits training data closely but performs poorly on unseen data. For example, a model might fit noisy training measurements while making worse predictions on separate validation measurements.
- **Early stopping:** Monitor validation performance and stop when it stops improving, usually allowing several epochs of patience. Keep the parameters from the best validation epoch. For example, if validation loss is best at epoch `40` and consistently worsens afterward, an early-stopping procedure can retain the epoch-40 parameters.

**What applies to V0?** Our code records training loss and final training-set MSE. It has no validation split or early stopping, so these runs alone do not demonstrate generalization or overfitting. Those are broader concepts, rather than implemented features of this lab.

For noiseless Dataset A, additional training can bring the parameters closer to `w = 1, b = 7`. For Dataset B, additional training cannot remove the straight-line model's capacity limit. A fixed learning rate and mini-batch updates can also cause loss to fluctuate.

## 10. What did we learn from our two datasets?

We experimented with two datasets using the same vocabulary and the same two-parameter model.

### Dataset A: Linear relationship

The expected relationship is:

$$
y = x + 7
$$

Inputs `[0, 1, 2, 3, 4, 5, 6]` have targets `[7, 8, 9, 10, 11, 12, 13]`. Our model can learn this relationship because all seven points lie on one straight line.

**Observed default run:** With 100 epochs and batch size `2`, training produced approximately `w = 1.020704`, `b = 6.907300`, and final MSE `0.002650`. All seven rounded predictions were correct, even though the continuous predictions were not exact.

### Dataset B: Arbitrary mappings

The targets are `[9, 7, 13, 8, 12, 10, 11]` for the same inputs. They no longer follow one straight line. Our model cannot perfectly learn these mappings, even with more epochs.

**Why?** Consider just the first three points:

- `(0, 9)` requires `b = 9`.
- `(1, 7)` then requires `w = -2`.
- Those parameters predict `5` for input `2`, but the target is `13`.

No amount of training can make one choice of `w,b` satisfy those conflicting constraints.

For all seven points, the best possible least-squares line has `w = 11/28`, `b = 247/28`, and minimum MSE `663/196 ≈ 3.382653`. Our 3000-epoch full-batch run approached this error and decoded only two of the seven words correctly.

This demonstrates **model capacity**: training time cannot make an architecture represent relationships outside its capabilities. It also separates **optimization**—finding good parameters—from **capacity**—which relationships any parameters could represent.

To reproduce the comparison:

```bash
python train.py --dataset linear --batch-size 2 --epochs 100
python train.py --dataset arbitrary --batch-size 2 --epochs 100
```

## 11. Limitations of V0

V0 helps us understand machine-learning fundamentals. It is a numerical regression experiment, rather than a model that learns a distribution over possible next words.

- Token IDs are treated as numerical values, even though they are identifiers.
- The model has no learned token embeddings.
- It has no understanding of word relationships or multi-word context.
- It produces one continuous numerical prediction, which we round into a token ID.
- MSE on raw token IDs imposes an artificial distance between words and is unsuitable for categorical next-token prediction.

**Example:** Swapping the IDs of `boy` and `family` leaves the word relationships unchanged but breaks Dataset A's straight-line pattern. Learning success here depends on how we assigned the IDs, not on word meaning.

### What's next?

In V1, we plan to introduce **embeddings and an output layer**. A token ID will select a learnable vector instead of acting directly as a numerical measurement.

We will introduce **logits**—one score per vocabulary item—and **CrossEntropyLoss**, to learn how categorical next-token prediction works. These are planned V1 concepts; the V0 implementation stays limited to `w` and `b`.
