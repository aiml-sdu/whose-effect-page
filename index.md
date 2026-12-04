> Markdown version of https://aiml-sdu.github.io/whose-effect-page/

Interpretability · Activation patching · Distributed alignment search

# Whose Effect Is It?

How Objectives Inflate Learned Subspace Interventions

Toygar Tanyel · Serkan Ayvaz

Centre for Industrial Software, University of Southern Denmark

*The first-order picture at the readout of our running example, Qwen2.5-0.5B on a movie review, at the angle measured on its training pairs (79.1°). As a direction turns from the change toward the direction the answer reads, the part of the change along it moves the answer further than the whole change, while the rest moves it back. The angle alone predicts how far a part can climb, 3.14 *T*, before anything is trained. DAS, trained with cross-entropy, lands at 2.98 *T* on the test pairs.*

- A direction learned by distributed alignment search (DAS) can move a model's answer about three times as far as copying the whole state, which at the readout shows exactly what changing the input does.

- The network sets how far a part can climb above the whole. One angle, measured before training, predicts that ceiling.

- The objective decides how much of the room a part takes. Aimed at what the network produces, most of the excess disappears. A larger learned effect is therefore not, by itself, stronger evidence.

## Abstract

Interpretability often locates concepts by copying part of a language model's state from one input into another (activation patching). A larger output change counts as stronger evidence that this part carries the concept. Methods that learn which part to copy often change the output more than the whole state does. By that reading, learned parts isolate the concept more cleanly. Yet the whole contains the part. So whose effect is this excess, the network's or the method's? Copying the whole state learns nothing, so it shows what the network produces. We prove that the first-order effects of orthogonal parts add up to that of the whole. A part therefore exceeds the whole exactly when the rest moves the output back, which does not require isolating the concept more cleanly. Objectives that reward a larger effect select such parts. Distributed alignment search with cross-entropy, for example, exceeds the whole-state copy just before the output on almost all tasks, and inside the network at most sites. In both, changing only its objective to target what the network produces removes most of the excess. It therefore comes largely from the objective, so a larger learned effect alone is not stronger evidence.

## A part that moves the answer more than the whole

Our running example asks how strongly Qwen2.5-0.5B prefers “terrible” to “great” after a short review. Changing the review from “sweet … cherished” to “vile … hated” moves that answer by *T*. Copying the whole last state, the readout, from the other run moves it by exactly *T*, since the answer depends on the input only through that state. One direction of the same state, learned by DAS with cross-entropy, moves it by 2.98 *T*.

![Bars: whole-state patching 1.00 T, readout direction 1.00 T, difference of means 1.04 T, DAS with squared error aimed at T 1.02 T, DAS with cross-entropy 2.98 T, under a ceiling of 3.40 T.](media/puzzle.svg)

*The running example's readout, means over its 100 test pairs. The bar on cross-entropy is its 95% interval. Two untrained directions and DAS aimed at *T* stay near the whole.*

## The whole state is an exact reference

A cut is a set of states through which the input reaches the answer. At a complete cut, the readout or a whole layer of aligned inputs, copying every state moves the answer exactly as far as changing the input does (Proposition 1). An effect above *T* there is one that whole-state patching cannot produce. A single cell inside the network is only a partial cut, where the reference has to be measured.

![The paper's Figure 2: patching one state at layer 2, all of layer 2, the readout, and a learned part inside the readout.](media/fig_guide_a_nodes.png)

*Paper, Figure 2. (a) One state at layer 2. (b) All of layer 2, a complete cut. (c) The readout alone, also a complete cut. (d) Inside the readout, the part along the direction learned by DAS, and the rest.*

## Why a part can exceed the whole

To first order, the effects of a part of the change and of the rest add up to the effect of the whole:

*e*part + *e*rest = *e*whole

A part therefore exceeds the whole exactly when the rest moves the answer back. How far it can go is set by the network: over all pairs, one direction's mean effect lies between the smallest and largest eigenvalues of a matrix built from the gradients and the changes, and the whole sits at their sum (Theorem 2). At the readout of a two-label task the gradients share one direction, and the ceiling reduces to one angle θ, between the mean change and that direction (Proposition 3):

ceiling / *T* = ½ (1 + 1 / cos θ)

Across the two-label cases of the thirteen models whose logits are not capped, the median angle is 79.7°, and the angle on the training pairs predicts the maximum effect on the test pairs to within a median error of 2.0–5.3% per model.

## The objective decides where the direction lands

*Gradient steps on the first-order curve of the running example, from one start. An objective that keeps rewarding effect climbs to the ceiling, and one aimed at *T* stops at *T*. Cross-entropy is neither pure type: near the base run it rewards effect, and it slows as the answer saturates.*

We trained DAS at the readout of fourteen models, from 124M to 32.8B parameters, on 1168 cases, changing only the objective: the same model, site, pairs, budget and starts.

ObjectiveCases above *T* (of 1124 with room)Median effect per model Cross-entropy10961.64–3.00 *T* Squared error aimed at *T*780.94–0.99 *T* Divergence of CDAS2620.91–1.06 *T* Mean-effect objective11241.90–4.15 *T* One training pass. Whole-state patching gives *T* exactly. Paper, Table 1.

![The paper's Figure 4: all readout cases, cross-entropy near the maximum effect and squared error at T; the ceiling predicted from the angle; per-model medians.](media/fig_readout.png)

*Paper, Figure 4. (a) Every case at the readout, ordered by its maximum effect. (b) The ceiling predicted from the angle. (c) Per-model medians.*

Nor is the excess an artefact of rank one: in the two-label cases, from rank 2 to 64, cross-entropy DAS keeps 0.97–1.01 of its rank-one effect, since under one shared readout direction every rank below the state's dimension has the same ceiling.

## Inside the network, through attention

Away from the readout we measure the reference at each cell: *G**, whole-state patching of the cell in its best context. Over 18,221 cells of the six smallest models, cross-entropy DAS lies above *G* at 16,489. At 4300 of the 4630 cells where *G** shows no significant positive effect, DAS still moves the answer, and further than *G**: these cells are off-route. Much of this excess passes through attention.

*The running example's verb at layer 10, on the 50 test pairs with a negative source (paper, Figure 7). Whole-state patching leaves attention where it was. DAS's direction opens one head toward the verb, and with attention frozen its effect falls below what whole-state patching keeps.*

Over all cells, freezing attention removes 0.58 of the summed excess of DAS over *G*, and 0.75 of its summed effect at off-route cells, while whole-state patching keeps 0.90 of its own.

## What published benchmarks show

![The paper's Figure 8: CausalGym scores over vanilla, the rebuilt maps, and a sentiment direction.](media/fig_benchmarks.png)

*Paper, Figure 8.*

- **CausalGym.** DAS scores a median 2.1–3.1 times whole-state patching (“vanilla”) and lies above it in 251 of 261 entries. On rebuilt maps, its excess over *G** is 1.01 to 1.05 times its lead over vanilla in each model: the lead is all, or nearly all, excess.

- **Accuracy.** At the readout, cross-entropy DAS lies above *T* in 1103 of 1168 cases; interchange-intervention accuracy shows it significantly above whole-state patching in only 555, since accuracy, in its two-label form, keeps only the sign of the patched answer and cannot exceed 1.

- **A sentiment direction.** A score above 100% at a complete cut is more than the network does when the input changes, so it cannot show that a direction holds sentiment more cleanly than the whole state.

## Reporting a learned effect

- **Measure *G**** with its interval: whole-state patching at the same cell, in its best context. At a complete cut it is *T*.

- **Read the cell from the intervals:** below, near or above *G**; off-route; or no evidence of use.

- **Rerun the patch with attention frozen** to see how much of the effect goes through attention.

The check is cheap: three or four patched forward passes per test pair, and no gradients. Our library, OwnEffect, runs it for a direction found by any method.

```
  from owneffect import OwnEffect

oe = OwnEffect(model, tokenizer)    # a Hugging Face model, eager attention
oe.prepare(train_pairs)             # each pair: base and source spans, two labels
_, ctx = oe.own(layer=6, region=1)  # G*'s context, chosen on the training pairs
oe.prepare(test_pairs)
oe.report(layer=6, region=1, direction=d, context=ctx)
# G*, e, e - G*, e / G* and the share freezing removes, with intervals
```

## What the paper does and does not show

The theory holds for any linear, orthogonal part of the change, whatever method chose it, and its formal statements are checked in Lean, with the exceptions the paper lists. The experiments test DAS. The paper shows that the excess comes largely from the objective; it does not test, by a criterion independent of effect size, whether a direction at the ceiling localises the variable worse than one near *G*.

## Citation

```
  @article{tanyel2026whose,
  title   = {Whose Effect Is It? How Objectives Inflate Learned Subspace Interventions},
  author  = {Tanyel, Toygar and Ayvaz, Serkan},
  journal = {arXiv preprint arXiv:2611.05033},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.05033}
}
```
