> Markdown version of https://aiml-sdu.github.io/whose-effect-page/

# Whose Effect Is It?

How Objectives Inflate Learned Subspace Interventions

Toygar Tanyel · Serkan Ayvaz

Centre for Industrial Software, University of Southern Denmark

*The readout of our running example, Qwen2.5-0.5B on a movie review, in the plane of the change and the direction the answer reads, with height for how far a state moves the answer (first order, at the angle on the training pairs). Copying the part of the change along a direction lands on a circle whose diameter is the whole change. Its top is the ceiling, set by one angle before any training.*

- A direction learned by DAS can move a model's answer about three times as far as copying the whole state, which at the readout is exactly what changing the input does.

- The network sets how far a part can climb. One angle, measured before training, predicts the ceiling.

- The objective decides how much of that room appears. Aimed at what the network produces, most of the excess disappears.

## Abstract

Interpretability often locates concepts by copying part of a language model's state from one input into another (activation patching). A larger output change counts as stronger evidence that this part carries the concept. Methods that learn which part to copy often change the output more than the whole state does. By that reading, learned parts isolate the concept more cleanly. Yet the whole contains the part. So whose effect is this excess, the network's or the method's? Copying the whole state learns nothing, so it shows what the network produces. We prove that the first-order effects of orthogonal parts add up to that of the whole. A part therefore exceeds the whole exactly when the rest moves the output back, which does not require isolating the concept more cleanly. Objectives that reward a larger effect select such parts. Distributed alignment search with cross-entropy, for example, exceeds the whole-state copy just before the output on almost all tasks, and inside the network at most sites. In both, changing only its objective to target what the network produces removes most of the excess. It therefore comes largely from the objective, so a larger learned effect alone is not stronger evidence.

## A part that beats the whole

Copying the whole readout from the negative review moves the answer exactly as far as changing the review, *T*. One direction of it, learned by DAS with cross-entropy, moves the answer 2.98 *T*.

![Bars: whole-state patching 1.00 T, readout direction 1.00 T, difference of means 1.04 T, DAS with squared error aimed at T 1.02 T, DAS with cross-entropy 2.98 T, under a ceiling of 3.40 T.](media/puzzle.svg)

*The running example's readout, means over 100 test pairs, with the 95% interval of cross-entropy.*

## The whole state is an exact reference

At a complete cut, the readout or a whole layer of aligned inputs, copying every state moves the answer exactly as far as changing the input does (Proposition 1). A single cell is only a partial cut, where the reference must be measured.

![The paper's Figure 2: one state at layer 2, all of layer 2, the readout, and a learned part inside the readout.](media/fig_guide_a_nodes.svg)

*Paper, Figure 2. (a) One state at layer 2. (b) All of layer 2, a complete cut. (c) The readout. (d) Inside it, the part along DAS's direction and the rest.*

## The network sets the ceiling

*e*part + *e*rest = *e*wholeto first order, for any split of the change

ceiling / *T* = ½ (1 + 1 / cos θ)one shared readout direction; θ between the mean change and it

In the two-label cases of the thirteen models with uncapped logits, the angle on the training pairs predicts the largest effect on the test pairs to within a median 2.0–5.3% per model, before any direction is trained.

![The paper's Figure 3: the running example's readout plane, every part ending on one circle, its top the ceiling predicted from the angle.](media/fig_guide_c.svg)

*Paper, Figure 3. The running example's readout. Every part ends on one circle (c–e), whose highest point is the ceiling predicted from θ. Untrained directions land near *T* (f), the trained ones where (g) shows. (h) The circles at the quartiles of the measured angles.*

![The paper's Figure 4: every readout case, the ceiling predicted from the angle, and per-model medians.](media/fig_readout.png)

*Paper, Figure 4. (a) Every case at the readout. (b) The ceiling predicted from the angle. (c) Per-model medians.*

## The objective decides where it lands

## DAS at the readout, only the objective changedabove *T* (of 1124)median per model Cross-entropy10961.64–3.00 *T* Squared error aimed at *T*780.94–0.99 *T* Divergence of CDAS2620.91–1.06 *T* Mean-effect objective11241.90–4.15 *T* Inside the network, the excess goes through attention

*The running example's verb at layer 10, 50 test pairs with a negative source (paper, Figure 7).*

Over 18,221 cells, cross-entropy DAS exceeds whole-state patching at 16,489. Freezing attention removes 0.58 of its summed excess, while whole-state patching keeps 0.90 of its own effect.

## What benchmarks reward

![The paper's Figure 8: CausalGym scores over vanilla, the rebuilt maps, and a sentiment direction.](media/fig_benchmarks.svg)

*Paper, Figure 8.*

- **CausalGym:** DAS scores a median 2.1–3.1× whole-state patching, and its lead is all, or nearly all, excess.

- **Accuracy** hides it: cross-entropy DAS exceeds *T* in 1103 cases, accuracy shows 555.

- **A score above 100%** at a complete cut is more than the network does when the input changes.

## Report a learned effect beside the network's own

- Measure ***G****, whole-state patching at the same cell in its best context (*T* at a complete cut).

- Read the cell from the intervals: below, near or above *G**, or off-route.

- Rerun with attention frozen.

```
  
  from owneffect import OwnEffect

oe = OwnEffect(model, tokenizer)
oe.prepare(train_pairs);  _, ctx = oe.own(layer=6, region=1)
oe.prepare(test_pairs);   oe.report(layer=6, region=1, direction=d, context=ctx)
```

## Outlook our view

The paper settles where a learned effect can land and what decides it. The question the field cares about, whether a direction localises the variable, is still open, and effect size cannot answer it. Where we think the work should go:

- **Score localisation by what a patch leaves alone,** not by how far it moves the answer: other attributes, other contexts, the network's own route.

- **Aim objectives at the network's own effect** when the goal is to find where a variable lives. Inside the network, a squared error aimed at *G* already lands near *G*.

- **Expect the same inflation beyond DAS.** The range holds for any linear, orthogonal part, so any search that keeps rewarding a larger effect should climb toward the ceiling. We expect effect-size leaderboards to reorder once scores are read against whole-state patching.

- **Follow attention.** Much of the excess inside the network goes through attention, which a learned direction can raise where whole-state patching leaves it low. Interventions that account for it are the next place to look.

- **Audit claims the same way.** A claim that a direction controls a behaviour, in safety work as elsewhere, should come with the network's own effect beside it.

## BibTeX

```
  @article{tanyel2026whose,
  title   = {Whose Effect Is It? How Objectives Inflate Learned Subspace Interventions},
  author  = {Tanyel, Toygar and Ayvaz, Serkan},
  journal = {arXiv preprint arXiv:2611.05033},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.05033}
}
```
