# Lab 2 – Neural Network - Perceptron**

> #### 1. Consider a neuron with 2 inputs, 1 output, and a threshold activation function. If the two weights are w1 = 1 and w2 = 1, and the bias is b = −1.5, then what is the output for input (0, 0)? What about for inputs (1, 0), (0, 1), and (1, 1)? Draw the discriminant function for this function, and write down its equation. Does it correspond to any particular logic gate?  (No coding)

#### Setting Up the Neuron

For a threshold (step) activation function, the neuron computes:
$$
z = w_1x_1 + w_2x_2 + b
$$
With $w_1 = 1$, $w_2 = 1$, $b = -1.5$:
$$
z = x_1 + x_2 - 1.5
$$

### Computing Outputs

| $x_1$ | $x_2$ | $z = x_1+x_2-1.5$ | Output $y$ |
| ----- | ----- | ----------------- | ---------- |
| 0     | 0     | $0+0-1.5 = -1.5$  | 0          |
| 1     | 0     | $1+0-1.5 = -0.5$  | 0          |
| 0     | 1     | $0+1-1.5 = -0.5$  | 0          |
| 1     | 1     | $1+1-1.5 = 0.5$   | **1**      |

So the neuron outputs **1 only when both inputs are 1**, and 0 otherwise.

### Discriminant Function (Decision Boundary)

The boundary between the two output regions is where$z = 0$:
$$
x_1 + x_2 - 1.5 = 0 \quad\Longrightarrow\quad x_2 = -x_1 + 1.5
$$
This is a straight line with **slope $-1$** and **intercept $1.5$**. It separates the plane into:

- **Below/left of the line** ($x_1+x_2 < 1.5$): output 0 — contains points$(0,0)$,$(1,0)$,$(0,1)$
- **Above/right of the line** ($x_1+x_2 > 1.5$): output 1 — contains point$(1,1)$

Sketch (each axis from 0 to ~1.5–2):

```
    x2
1.5 |\
    | \
    |  \
  1 |   \      • (1,1)  → output 1
    |    \
    |     \
  0 •------•---\------  x1
    (0,0) (1,0) 1.5
```

The four corner points of the unit square$(0,0),(1,0),(0,1),(1,1)$ are plotted; the diagonal line$x_1+x_2=1.5$ passes between$(1,1)$ and the other three points, cleanly separating them since a single straight line can achieve this separation (the function is *linearly separable*).

### Logic Gate Interpretation

This neuron implements the **AND gate**:

| $x_1$ | $x_2$ | AND  | Neuron output |
| ----- | ----- | ---- | ------------- |
| 0     | 0     | 0    | 0             |
| 1     | 0     | 0    | 0             |
| 0     | 1     | 0    | 0             |
| 1     | 1     | 1    | 1             |

The outputs match exactly, confirming that this simple perceptron with these weights and bias realizes the **logical AND** function. This works because AND is linearly separable — a single straight line can separate the "1" case from the "0" cases — which is exactly what a single-layer perceptron with a threshold activation is capable of representing (unlike XOR, which is *not* linearly separable and cannot be implemented by a single perceptron).

________

#### 2. Work out the Perceptrons that construct logical NOT, NAND, and NOR of their inputs. (No coding)

 Perceptron Design Approach

For a threshold perceptron with output:
$$
y = 
\begin{cases}
1 & \text{if } z > 0 \\
0 & \text{if } z \le 0
\end{cases}
\qquad z = \sum w_i x_i + b
$$
we just need to pick weights and a bias so that$z > 0$ exactly on the input(s) that should give a "1", and$z \le 0$ everywhere else.

------

### 1. NOT Gate (1 input, 1 output)

**Truth table:**

| $x_1$ | NOT$x_1$ |
| ----- | -------- |
| 0     | 1        |
| 1     | 0        |

We need$z>0$ when$x_1=0$, and$z\le 0$ when$x_1=1$.

**Choose:**$w_1 = -1$,$b = 0.5$
$$
z = -x_1 + 0.5
$$
**Check:**

- $x_1=0$:$z = 0.5 > 0 \Rightarrow y=1$ ✓
- $x_1=1$:$z = -0.5 \le 0 \Rightarrow y=0$ ✓

**Discriminant:** the boundary is the point$x_1 = 0.5$ on the number line — everything left of it (i.e.,$x_1=0$) outputs 1, everything right ($x_1=1$) outputs 0.

------

### 2. NAND Gate (2 inputs, 1 output)

**Truth table:**

| $x_1$ | $x_2$ | NAND |
| ----- | ----- | ---- |
| 0     | 0     | 1    |
| 1     | 0     | 1    |
| 0     | 1     | 1    |
| 1     | 1     | 0    |

NAND is just the negation of AND — so we can simply flip the sign of the AND weights/bias found earlier ($w_1=1,w_2=1,b=-1.5$).

**Choose:**$w_1 = -1$,$w_2 = -1$,$b = 1.5$
$$
z = -x_1 - x_2 + 1.5
$$
**Check:**

| $x_1$ | $x_2$ | $z$    | $y$  |
| ----- | ----- | ------ | ---- |
| 0     | 0     | $1.5$  | 1 ✓  |
| 1     | 0     | $0.5$  | 1 ✓  |
| 0     | 1     | $0.5$  | 1 ✓  |
| 1     | 1     | $-0.5$ | 0 ✓  |

**Discriminant line:**$x_1 + x_2 = 1.5$ (same line as AND!) — but now the region$x_1+x_2 < 1.5$ (three points) outputs **1**, and the region$x_1+x_2>1.5$ (the point$(1,1)$) outputs **0**. This is the AND boundary with the two sides swapped, which makes sense since NAND = NOT(AND).

------

### 3. NOR Gate (2 inputs, 1 output)

**Truth table:**

| $x_1$ | $x_2$ | NOR  |
| ----- | ----- | ---- |
| 0     | 0     | 1    |
| 1     | 0     | 0    |
| 0     | 1     | 0    |
| 1     | 1     | 0    |

We need$z>0$ **only** when both inputs are 0.

**Choose:**$w_1 = -1$,$w_2 = -1$,$b = 0.5$
$$
z = -x_1 - x_2 + 0.5
$$
**Check:**

| $x_1$ | $x_2$ | $z$    | $y$  |
| ----- | ----- | ------ | ---- |
| 0     | 0     | $0.5$  | 1 ✓  |
| 1     | 0     | $-0.5$ | 0 ✓  |
| 0     | 1     | $-0.5$ | 0 ✓  |
| 1     | 1     | $-1.5$ | 0 ✓  |

**Discriminant line:**$x_1 + x_2 = 0.5$. This line sits *between*$(0,0)$ and the other three points. Only the region containing$(0,0)$ (where$x_1+x_2 < 0.5$) is classified as 1; everything else is 0.

------

### Summary Table

| Gate | $w_1$ | $w_2$ | $b$   | Decision boundary |
| ---- | ----- | ----- | ----- | ----------------- |
| NOT  | $-1$  | —     | $0.5$ | $x_1 = 0.5$       |
| NAND | $-1$  | $-1$  | $1.5$ | $x_1+x_2 = 1.5$   |
| NOR  | $-1$  | $-1$  | $0.5$ | $x_1+x_2 = 0.5$   |

**Key observation:** NOT, NAND, and NOR are each obtained from the "positive" gates (identity, AND, OR) simply by **negating all weights and the bias**. This works because negating$z$ flips which side of the threshold is positive, which is exactly the effect of logical negation. All three gates are linearly separable, so a single perceptron suffices for each — unlike XOR/XNOR, which require multiple layers.

______

#### 3. Study Section 3.4.1. Then prove the same Perceptron Convergence Theorem using ||x|| <= R (instead of using ||x|| <= 1) for some constant R.

 

 Perceptron Convergence Theorem — General Bound $\|\mathbf{x}\| \le R$

### Setup (same as before, generalized)

We keep every assumption from the book **except** we now only assume the inputs are bounded by some constant$R$:
$$
\|\mathbf{x}\| \le R
$$
We assume the data are linearly separable, so there exists a unit vector$\mathbf{w}^*$ ($\|\mathbf{w}^*\|=1$) and a margin$\gamma>0$ such that for every training example$(\mathbf{x}, y)$:
$$
y\,\mathbf{w}^* \cdot \mathbf{x} \ge \gamma
$$
The Perceptron starts at$\mathbf{w}^{(0)} = \mathbf{0}$, and whenever it misclassifies a point (i.e.$y\,\mathbf{w}^{(t-1)}\cdot\mathbf{x} < 0$), it performs the update:
$$
\mathbf{w}^{(t)} = \mathbf{w}^{(t-1)} + y\mathbf{x}
$$
We again need two things: a **lower bound** on how fast$\mathbf{w}^*\cdot\mathbf{w}^{(t)}$ grows, and an **upper bound** on how fast$\|\mathbf{w}^{(t)}\|$ grows.

------

### Step 1: Lower bound on$\mathbf{w}^*\cdot\mathbf{w}^{(t)}$

This part of the argument does not involve$\|\mathbf{x}\|$ at all, so it is unchanged from the book:
$$
\begin{aligned}
\mathbf{w}^* \cdot \mathbf{w}^{(t)} &= \mathbf{w}^* \cdot \left(\mathbf{w}^{(t-1)} + y\mathbf{x}\right)\\
&= \mathbf{w}^* \cdot \mathbf{w}^{(t-1)} + y\,\mathbf{w}^* \cdot \mathbf{x}\\
&\ge \mathbf{w}^* \cdot \mathbf{w}^{(t-1)} + \gamma
\end{aligned}
$$
Since$\mathbf{w}^{(0)} = \mathbf{0}$, applying this inequality repeatedly over$t$ updates gives:
$$
\mathbf{w}^* \cdot \mathbf{w}^{(t)} \ge t\gamma \tag{1}
$$
By Cauchy–Schwarz,$\mathbf{w}^*\cdot\mathbf{w}^{(t)} \le \|\mathbf{w}^*\|\|\mathbf{w}^{(t)}\| = \|\mathbf{w}^{(t)}\|$ (since$\|\mathbf{w}^*\|=1$), so:
$$
\|\mathbf{w}^{(t)}\| \ge t\gamma \tag{2}
$$

------

### Step 2: Upper bound on$\|\mathbf{w}^{(t)}\|$ — **this is where$R$ enters**

$$
\begin{aligned}
\|\mathbf{w}^{(t)}\|^2 &= \|\mathbf{w}^{(t-1)} + y\mathbf{x}\|^2\\
&= \|\mathbf{w}^{(t-1)}\|^2 + y^2\|\mathbf{x}\|^2 + 2y\,\mathbf{w}^{(t-1)}\cdot\mathbf{x}
\end{aligned}
$$

Now apply three facts:

- $y^2 = 1$
- $\|\mathbf{x}\|^2 \le R^2$ (our general bound, instead of$\le 1$)
- The update only happens because the point was **misclassified**, so$y\,\mathbf{w}^{(t-1)}\cdot\mathbf{x} < 0$, meaning that term can only *decrease* the sum (or contribute$\le 0$)

Therefore:
$$
\|\mathbf{w}^{(t)}\|^2 \le \|\mathbf{w}^{(t-1)}\|^2 + R^2 \tag{3}
$$
Since$\|\mathbf{w}^{(0)}\|^2 = 0$, applying (3) repeatedly over$t$ updates gives:
$$
\|\mathbf{w}^{(t)}\|^2 \le tR^2
\qquad\Longrightarrow\qquad
\|\mathbf{w}^{(t)}\| \le R\sqrt{t} \tag{4}
$$
(Compare: in the book,$R=1$ collapses this to$\|\mathbf{w}^{(t)}\| \le \sqrt{t}$.)

------

### Step 3: Combine the two bounds

From (2) and (4):
$$
t\gamma \;\le\; \|\mathbf{w}^{(t)}\| \;\le\; R\sqrt{t}
$$
Taking just the outer inequality:
$$
t\gamma \le R\sqrt{t}
$$
Divide both sides by$\sqrt{t}$ (valid since$t>0$):
$$
\sqrt{t}\,\gamma \le R
\qquad\Longrightarrow\qquad
\sqrt{t} \le \frac{R}{\gamma}
\qquad\Longrightarrow\qquad
\boxed{t \le \frac{R^2}{\gamma^2}}
$$

------

### Conclusion

Since$t$ (the number of weight updates / mistakes) is bounded above by$R^2/\gamma^2$, the Perceptron can only make a **finite number of mistakes**, and therefore must converge after at most$R^2/\gamma^2$ updates.

**Interpretation:** the bound naturally generalizes from$1/\gamma^2$ (when data are bounded by unit length) to$R^2/\gamma^2$ when data are bounded by radius$R$. This makes intuitive sense: if you scale up the size of your input vectors (larger$R$), each mistake causes a proportionally larger "kick" to$\|\mathbf{w}^{(t)}\|$ (via the$R^2$ term in Step 2), which weakens the guarantee from Cauchy–Schwarz and allows more updates before convergence is forced. The margin$\gamma$ and the data radius$R$ enter the bound in exactly the way you'd expect: **more spread-out data ((R\uparrow)) or a tighter margin ((\gamma\downarrow)) both increase the worst-case number of updates needed.**

_____

#### 4. The Perceptron code on the website (http://stephenmonika.net/ ) is a batch update algorithm, where the whole of the dataset is fed in to find the errors, and then the weights are updated afterwards, as is discussed in Section 3.3.5. Convert the code to run as sequential updates and then compare the results of using the two versions. (Modify existing Python program )

[**`pcn_batch.py`**](part4/pcn_batch.py) (original style, as in the book/website): each epoch does one forward pass on the *whole* input matrix, computes errors for *all* points at once, then applies a **single** weight update built from the sum of all those errors:

python

```python
self.activations = self.pcnfwd(inputs)          # whole dataset
errors = self.activations - targets              # whole dataset
self.weights -= eta * np.dot(inputs.T, errors)    # ONE update per epoch
```

[**`pcn_seq.py`**](part4/pcn_seq.py): I replaced the matrix-wide forward/update with a loop over individual data points, so each point gets its own forward pass and its own **immediate** weight update, matching the mistake-driven rule from the convergence theorem ($\mathbf{w}\leftarrow\mathbf{w}+\eta\,y\,\mathbf{x} $):

python

```python
for i in order:                       # one point at a time (shuffled each epoch)
    activation = self.pcnfwd_single(inputs[i])
    error = activation - targets[i]
    self.weights -= eta * np.dot(inputs[i].T, error)   # update after EVERY point
```

#### Comparison results (`compare.py`)

I tested both on three datasets, sharing identical initial weights each time:

| Dataset                                     | Batch: epochs / updates            | Sequential: epochs / updates         | Both converge?                                               |
| ------------------------------------------- | ---------------------------------- | ------------------------------------ | ------------------------------------------------------------ |
| OR gate (4 pts)                             | 2 / 2                              | 2 / 8                                | Yes, same final weights                                      |
| Overlapping (non‑separable) blobs (200 pts) | 100 / 100 (never reaches 0 errors) | 100 / 20000 (never reaches 0 errors) | No — oscillates, as expected since data isn't linearly separable |
| Cleanly separable blobs (200 pts)           | 2 / 2                              | 2 / 400                              | Yes, both reach 100% accuracy                                |

Key observations:

- **Same final answer when separable.** On both the OR gate and the cleanly separable blob data, batch and sequential both converge to zero training errors — consistent with the Perceptron Convergence Theorem, which guarantees convergence for *either* update scheme as long as the data is linearly separable.
- **Very different weight trajectories.** On the cleanly separable data, batch's single giant correction (built from all 200 errors on epoch 1) pushed the weights to $(-3.91,-3.92) $, while sequential's many small, one-point-at-a-time corrections converged to a much smaller weight vector $(-0.02, 0.004) $. Batch moves in big, infrequent jumps; sequential moves in small, frequent steps — the shape of the final decision boundary is similar, but its "sharpness"/scale differs a lot.
- **Update count vs. epoch count.** Counting *epochs* makes sequential look just as fast as batch, but each sequential epoch does $N $ weight updates instead of 1. Counting actual weight updates, sequential does far more computational work per epoch — this matches the classic batch-vs-stochastic trade-off (batch = fewer, more stable updates per pass; sequential = many noisier, cheaper updates, but each uses fresher information within the same epoch).
- **Non-separable data.** On the overlapping blobs (not linearly separable), neither version converges — both oscillate around some non-zero error rate epoch after epoch, exactly matching the textbook's caveat that the convergence proof only applies to linearly separable data (this is the case the book says it will explore next, using XOR).

 ![](part4/batch_vs_sequential.png)

Image shows the misclassification count per epoch side-by-side for all three datasets, making the oscillation on non-separable data and the fast convergence on separable data easy to see visually. 

_______

#### 5. Study Section 3.4.4. This will give you a good idea about Prime Indian Dataset (http://archive.ics.uci.edu/ml/datasets.html - download it), how to plot various parts of it and then using Perceptron to see how well it can classify this data set. You can use the Perceptron code in #4 (or your modified version). This Section has all the key information so that you can run the Perceptron code on the given dataset.

**Run the Perceptron code, analyze the results and write your observation. Show the results – you can submit a plot of the results.**

### Dataset

I used the Pima Indians Diabetes dataset (the same one referenced in Section 3.4.4) — 768 samples, 8 numeric features (number of pregnancies, plasma glucose, blood pressure, skin thickness, serum insulin, BMI, diabetes pedigree function, age), plus a binary class label (1 = diabetes, 0 = no diabetes). 500 negatives / 268 positives (~35% positive class).

### Data exploration

The **boxplot** (left panel of `pima_data_overview.png`) confirms exactly the issue the book warns about: the raw features live on wildly different scales — e.g. serum insulin ranges 0–846 while diabetes pedigree ranges 0.08–2.4. Feeding these straight into a Perceptron would let the large-scale features dominate the weighted sum regardless of how informative they actually are, so **I z-score normalized every column (zero mean, unit variance)** before training, as the book recommends.

![pima_data_overview.png](part5/pima_data_overview.png)

The **scatter plot** (right panel) of plasma glucose vs. BMI, colored by class, shows there's a real trend (diabetics skew toward higher glucose) but the two classes overlap heavily — there's no clean straight line that separates red from blue. This is the key diagnostic the book wants you to notice before even training a model: **this dataset is not linearly separable.**

### Running the Perceptron

I trained both the batch and sequential Perceptrons (from #4) on a 70/30 train/test split, η = 0.1, 200 epochs.

|                         | Train acc | Test acc | Test confusion matrix (TN / FP / FN / TP) |
| ----------------------- | --------- | -------- | ----------------------------------------- |
| Batch                   | 0.706     | 0.706    | 113 / 33 / 35 / 50                        |
| Sequential              | 0.749     | 0.736    | 119 / 27 / 34 / 51                        |
| Majority-class baseline | —         | 0.632    | (always predict "no diabetes")            |

![pima_training_curve.png](part5/pima_training_curve.png)

Training curve is in `pima_training_curve.png` — error rate per epoch for both versions, with the majority-class baseline error rate as a dashed reference line.

### Observations

- **Neither version converges to zero error.** Both plateau around 25–30% training error rather than driving it to 0, which is the practical, empirical confirmation that the Perceptron Convergence Theorem's precondition (linear separability) doesn't hold here — consistent with what the scatter plot already suggested.
- **Both beat the naive baseline, but not by much.** ~70–74% accuracy vs. a 63% baseline of always guessing "no diabetes." The Perceptron is extracting *some* real signal (mainly from glucose, BMI, and age, which are the most medically predictive features), but a single linear decision boundary in 8-D space just isn't expressive enough to capture the full relationship.
- **Sequential slightly outperformed batch here** (73.6% vs 70.6% test accuracy). This isn't a general rule — it's a side effect of the noisier, more frequent updates in sequential mode exploring the weight space a bit more before settling, on data that has no perfect solution to converge to anyway.
- **False negatives are a real concern**: both models miss roughly 40% of actual diabetes cases (35/85 and 34/85 missed). In a real medical-screening context this recall/precision trade-off would matter a lot more than raw accuracy — normalizing for cost of a missed diagnosis vs. a false alarm.
- **Takeaway matching the book's point:** the Pima dataset is the textbook's deliberate demonstration that real-world data is rarely linearly separable, motivating the move beyond single-layer Perceptrons to multi-layer networks (covered in the following chapters), which can learn nonlinear decision boundaries.

 

------------------------





 
