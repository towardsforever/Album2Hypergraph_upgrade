# GoH and GoHC: algorithm flow and input/output

## Input

An album contains photos `I_1...I_m` and person identity correspondences. For each image-level pair `e_i`, the frozen MLLM returns top-3 candidates:

```text
(c_{i,1}, s_{i,1}), (c_{i,2}, s_{i,2}), (c_{i,3}, s_{i,3})
```

where `c` is one of the 16 PIPA relation classes and `s` is verbal confidence.

## GoH

### Candidate nodes

Each candidate becomes a node `n = (pair, photo, label c_n, weight q_n)` with

```text
q_n = confidence_weight(s_n) * rank_weight(rank_n)
rank_weight = [0.6, 0.3, 0.1]
```

### Hyperedges

1. **pair**: same album person pair, different photos;
2. **pair--relation**: same album person pair and same candidate label, different photos;
3. **context**: same photo, shared person, different pairs;
4. **triad**: three pairs forming a closed three-person group in one photo.

Hyperedges with fewer than three nodes are removed. Pair and pair--relation edges require at least two photos.

### Reliability

For every candidate node, features are extracted from hyperedge incidence: edge types, orders, label masses, label share, entropy, margin, pair/photo/record statistics. A HistGradientBoosting classifier is trained on training albums to predict whether the candidate label is correct:

```text
rho_n = P(candidate n is correct)
```

### Pair distribution

For a person pair `e`:

```text
q_e(c) proportional to sum_{n in e, c_n = c} q_n * rho_n
```

Normalise over the 16 labels. The GoH hard label is:

```text
y_GoH(e) = argmax_c q_e(c)
```

### Output

One 16-dimensional distribution `q_e` per person pair, plus its argmax label. GoH does not output a per-photo distribution; a photo-local diagnostic can be formed as:

```text
q_{e,i}(c) proportional to sum_{n in e, photo(n)=i, c_n=c} q_n * rho_n
```

## GoHC

### Variables

One variable per person pair:

```text
y_e in C_e
```

Initialised with `argmax q_e`.

### Composition factors

For every target pair, enumerate target-excluded two- and three-hop paths in the album person-pair graph. A factor `alpha` has target `e_alpha` and support pairs `S_alpha`. Under an assignment `y`:

```text
b_alpha(y) = (y_s)_{s in S_alpha}
```

Target exclusion prevents the target label from entering its own support tuple. It does not remove all cycles from the album graph.

### Composition table

Mine from training annotations:

```text
R(c|b) = (N(b,c) + lambda_R * pi(c)) / (N(b) + lambda_R)
```

where `N(b,c)` counts training targets with label `c` and support tuple `b`, `N(b) = sum_c N(b,c)`, and `pi(c)` is the label prior. A factor is used only when `N(b) >= 5`.

### Energy

```text
E(y) = -(1/tau) * sum_e log q_e(y_e)
       - mu * sum_alpha w_alpha(y) * [log R(y_{e_alpha}|b_alpha(y)) - log pi(y_{e_alpha})]
```

with

```text
w_alpha(y) = N(b_alpha(y)) / (N(b_alpha(y)) + lambda_w)
             * max_c R(c|b_alpha(y))
lambda_w = 10
```

Positive log-lift lowers the energy, negative log-lift raises it, and zero is neutral.

`R(c|b)` is a training-set compatibility statistic. The energy does not guarantee logical truth.

### Candidate-closed ICM

Initialise with GoH labels. For each pair:

1. Fix all other labels.
2. For every candidate `c in C_e`, form the assignment `y^{e<-c}`.
3. Recompute every incident factor in both roles:
   - target role: `e` is the target;
   - support role: `e` is in the support tuple;
   - update support tuple, table lookup, support threshold and factor weight.
4. Evaluate the conditional energy `E(y^{e<-c})`.
5. Choose the candidate with minimum energy, write it back, and continue.

At most four sweeps are run. Because the current label remains a candidate, an exact conditional minimisation does not increase the joint energy. This is local coordinate descent: no global optimum and no logical-correctness guarantee.

### Output

One calibrated label per person pair:

```text
y_GoHC(e) in C_e
```

## Guarantees and non-guarantees

Guaranteed:

- candidate-closed output: every label stays in the MLLM candidate set;
- non-increasing joint energy under exact conditional updates;
- deterministic inference given the candidate file, table, and order.

Not guaranteed:

- global optimum;
- logical correctness;
- correctness on pairs whose ground-truth annotation is itself mixed across photos;
- performance outside the official PIPA/PISC setting.
