> Markdown version of https://aiml-sdu.github.io/whose-effect-page/

# Whose Effect Is It?

How Objectives Inflate Learned Subspace Interventions

Toygar Tanyel · Serkan Ayvaz

Centre for Industrial Software, University of Southern Denmark

- 1 / 5 **Changing the input moves the answer by *T*.** The arrow is the mean change in the model's last state, from the base review to the source review. Height is how far a state moves the answer, to first order.

- 2 / 5 **Copy only the part along one direction *d*.** This part moves the answer 2.00 *T*. The rest of the change, at a right angle to it, pulls the answer back by *T*.

- 3 / 5 **Every part ends on one circle.** Part and rest always meet at a right angle, so whichever direction is copied, the part ends on the circle whose diameter is the change.

- 4 / 5 **The top of the circle is the ceiling.** The more the change runs across the readout direction, the higher the top. Here θ = 79.1° on the training pairs gives ½(1 + 1/cos θ) = 3.14 *T*.

- 5 / 5 **DAS climbs close to the top.** A direction learned by DAS with cross-entropy moves the answer 2.98 *T*, measured on the test pairs.

*Our running example: Qwen2.5-0.5B reads a movie review (the base run) and one of the opposite sentiment (the source run). The picture is the readout, the model's last state before it answers, drawn to first order at the angle measured on the training pairs. The readout direction is the one direction the answer reads.*

- A direction learned by distributed alignment search (DAS) can move a model's answer about three times as far as copying the whole state, which at the readout is exactly what changing the input does.

- To first order, the network sets how far a part can climb. At the readout of two-label tasks in models whose logits are not capped, one angle, measured before any direction is trained, predicts the ceiling.

- The objective decides how much of that room a learned direction takes. Aimed at what the network produces, most of the excess disappears.

## Abstract

Interpretability often locates concepts by copying part of a language model's state from one input into another (activation patching). A larger output change counts as stronger evidence that this part carries the concept. Methods that learn which part to copy often change the output more than the whole state does. By that reading, learned parts isolate the concept more cleanly. Yet the whole contains the part. So whose effect is this excess, the network's or the method's? Copying the whole state learns nothing, so it shows what the network produces. We prove that the first-order effects of orthogonal parts add up to that of the whole. A part therefore exceeds the whole exactly when the rest moves the output back, which does not require isolating the concept more cleanly. Objectives that reward a larger effect select such parts. Distributed alignment search with cross-entropy, for example, exceeds the whole-state copy just before the output on almost all tasks, and inside the network at most sites. In both, changing only its objective to target what the network produces removes most of the excess. It therefore comes largely from the objective, so a larger learned effect alone is not stronger evidence.

## A part that beats the whole

The answer is the log odds of the source label over the base label. At the readout, copying the whole state from the source run into the base run (whole-state patching) moves the answer exactly as far as changing the review does. We call that distance *T*. One direction of that state, learned by DAS with cross-entropy, moves the answer 2.98 *T*.

![Bars: whole-state patching 1.00 T, readout direction 1.00 T, difference of means 1.04 T, DAS with squared error aimed at T 1.02 T, DAS with cross-entropy 2.98 T, under the ceiling on these pairs, 3.40 T.](media/puzzle.svg)

*The running example's readout: means over 100 test pairs, DAS as the mean of three runs, with the 95% interval of cross-entropy. On these pairs the angle (79.8°) and the first-order effect of the whole (1.02 *T*) give a ceiling of 3.40 *T*. The teaser's 3.14 *T* is the ceiling predicted from the training pairs.*

## The whole state is an exact reference

A cut is a site that the answer depends on entirely. Two kinds are complete: the readout, and every position of one layer when the two inputs align token by token. At a complete cut, whole-state patching moves the answer exactly as far as changing the input does (Proposition 1). A single cell inside the network, one position at one layer, is only a partial cut. There the network's own effect, *G*, has to be measured.

![The paper's Figure 2: one state at layer 2, all of layer 2, the readout, and a learned part inside the readout.](media/fig_guide_a_nodes.svg)

*Paper, Figure 2. The running example, means over the 100 test pairs. (a) One state at layer 2. (b) All of layer 2, a complete cut. (c) The readout alone, also a complete cut. (d) Inside the readout, the part along the direction learned by DAS, and the rest.*

## The network sets the ceiling

*e*part + *e*rest = *e*whole — to first order, for any split of the change into orthogonal parts; *e* is how far a patch moves the answer

ceiling = ½ (1 + 1 / cos θ) *e*whole — to first order, under one shared readout direction; θ is the angle between the mean change and it, and *e*whole the first-order effect of the whole

To first order, a part and the rest always add up to the whole, so a part can climb above the whole only while the rest pulls the answer back. How far it can climb is set by the network: the more of the change runs across the direction the answer reads, the higher the ceiling relative to the whole. In the two-label cases of the thirteen models whose logits are not capped (all but Gemma-2), the angle on the training pairs predicts the maximum effect on the test pairs to within a median 2.0–5.3% per model, before any direction is trained.

![The paper's Figure 3: the running example's readout plane, every part ending on one circle, its top the ceiling predicted from the angle.](media/fig_guide_c.svg)

*Paper, Figure 3. The running example's readout. The circles, with their highest and lowest points, are computed from the angle on the training pairs, and the effects of directions are measured on the test pairs. (a, b) The whole change and the part along DAS's direction. (c–e) Every part ends on one circle, whose highest point is the ceiling. (f, g) Untrained and trained directions. (h) The circles at the quartiles of the angles across the two-label cases of the thirteen uncapped models.*

![The paper's Figure 4: every readout case, the ceiling predicted from the angle, and per-model medians.](media/fig_readout.png)

*Paper, Figure 4. Effects on a log scale in (a) and (b). (a) All 1168 cases of the fourteen models, ordered by their maximum effect. (b) The two-label cases of the thirteen uncapped models, ordered by θ, with the ceiling predicted from it dashed, without the one case where the effect of DAS does not lie above zero. (c) Medians per model.*

## The objective decides where it lands

Which point of the circle a method reports is up to its objective. We retrain DAS at the readout of 1168 model–task cases in fourteen models, from the same starts, changing nothing but the objective.

- 1 / 3 **The network fixes the circle.** Each direction's first-order effect is the height of a point on the circle. Two objectives start from the same direction, whose effect is near zero.

- 2 / 3 **Two kinds of objective, from the same start.** Gradient steps, to first order: one that keeps rewarding a larger effect climbs to the top; one aimed at *T* stops at *T*.

- 3 / 3 **The objective decides where it lands.** Measured on the test pairs, where the first-order ceiling is 3.40 *T*: the mean-effect objective reaches 3.22 *T* (one run), cross-entropy 2.98 *T* and the squared error aimed at *T* 1.02 *T* (means of three runs).

*The two pure kinds of objective (Corollary 4), drawn at the angle on the training pairs; the values at the end are measured on the test pairs. Cross-entropy and the per-pair squared error are neither pure kind. Near the base run, cross-entropy's two-label part rewards a larger weighted mean effect (Proposition 5); under one shared readout direction, every minimiser of the squared error has mean effect *T* to first order.*

| Objective | above *T*, of 1124 with room above *T* | median per model |
|---|---|---|
| Cross-entropy | 1096 | 1.64–3.00 *T* |
| Squared error aimed at *T* | 78 | 0.94–0.99 *T* |
| Divergence of Concept DAS (CDAS) | 262 | 0.91–1.06 *T* |
| Mean-effect objective | 1124 | 1.90–4.15 *T* |

Rank-one DAS from the same three starts. The squared error is the mean of (*e* − *T*)² over pairs; the divergence of CDAS is the Jensen–Shannon divergence to the source run's next-token distribution; the mean-effect objective is the negative mean effect. Whole-state patching gives *T* exactly.

## Inside the network, much of the excess goes through attention

At a single cell, whole-state patching no longer gives *T*, so a learned direction is read against *G*, whole-state patching of the same cell. At the verb of the running example, over its 100 test pairs, *G* is 0.09 *T*, and the direction DAS learns there with cross-entropy moves the answer 0.86 *T*, nearly ten times as far. The video follows the 50 pairs whose source is negative, where the direction acts; on the other 50 it barely moves the answer, so the means over all 100 are smaller.

- 1 / 4 **The base run.** At the last position, one head in block 12 barely attends to the verb: 0.035.

- 2 / 4 **Whole-state patching at the verb.** Copying the verb's whole state from the source run, at layer 10, moves the answer a little, 0.13 *T*, and leaves that attention where it was.

- 3 / 4 **DAS's direction at the verb.** Copying one learned direction instead raises that attention from 0.035 to 0.77, and the answer moves 1.90 *T*.

- 4 / 4 **DAS, with attention frozen.** Held at the base run's attention, the direction moves the answer only 0.09 *T*, below the 0.14 *T* that whole-state patching keeps.

*Measured at the verb at layer 10, with DAS's first run: means over the 50 test pairs whose source is negative (paper, Figure 7). Attention is that of one head in block 12. The sentence is the base review of one pair.*

Over 18,221 cells of the six smallest models, cross-entropy DAS lies above *G* at 16,489. Freezing every attention pattern removes 0.58 of its excess over *G*, summed over cells, while whole-state patching keeps 0.90 of its own effect.

## What benchmarks reward

CausalGym ranks methods by how far their patch moves the answer; RAVEL and MIB score most of their tasks by interchange intervention accuracy. Read against whole-state patching:

![The paper's Figure 8: CausalGym scores over vanilla, the rebuilt maps, and a sentiment direction.](media/fig_benchmarks.svg)

*Paper, Figure 8. (a) CausalGym's published scores over those of vanilla, its whole-state patching, every task at every size. (b) Our rebuilt maps in six models, with *G**, whole-state patching of each cell in its best context (defined below). (c) The sentiment direction re-implemented in seven models, with the published value.*

- **CausalGym.** In its published tables, DAS scores a median 2.1–3.1 times vanilla at each model size. In our rebuilt maps of six models, the lead of DAS over vanilla is all, or nearly all, excess over what whole-state patching yields at the regions DAS chose.

- **Accuracy** shows only part of it. At the readout, cross-entropy DAS lies above *T* in 1103 of 1168 cases, and two-label accuracy shows it significantly above whole-state patching in 555.

- **A score above 100%** at a complete cut is more than the network does when the input changes. The published 109.8% of a sentiment direction is one such score, and our re-implementation cannot tell it from 100%.

## Report a learned effect beside the network's own

- Measure ***G****, whole-state patching of the cell in its best context: the other region of its layer, chosen on the training pairs, that lets the cell add the most, or none if no region adds more than the cell alone. At a complete cut, *G** is *T*.

- Read the cell from the intervals of *G**, *e* and *e* − *G**: below, within or above *G**; off-route, where *G**'s interval does not lie above zero yet the direction moves the answer, and further than *G**; no evidence of use; or, where neither *G** nor *e* lies above zero, no reading.

- Rerun the patch with attention frozen, to see whether the effect travels through attention.

```
  
  from owneffect import OwnEffect

oe = OwnEffect(model, tokenizer)
oe.prepare(train_pairs)
_, ctx = oe.own(layer=6, region=1)
oe.prepare(test_pairs)
oe.report(layer=6, region=1,
          direction=d, context=ctx)
```

## Outlook our view

The paper settles how a learned part can exceed the whole and, to first order, where it can land and what decides it. Whether a direction localises a variable is still open, and effect size alone cannot answer it. Where we think the work should go:

- **Score localisation by what a patch leaves alone,** not by how far it moves the answer: other attributes, other contexts, the network's own route.

- **Read learned effects against the network's own,** and aim the objective at it when the question is what the network does. Inside the network, a squared error aimed at *G* already lands near *G*.

- **Expect the same inflation beyond DAS.** The range holds for any linear, orthogonal part, so any search that keeps rewarding a larger effect should climb toward the ceiling. We expect effect-size leaderboards to reorder once a score above whole-state patching is read as excess rather than as cleaner localisation.

- **Follow attention.** Much of the excess inside the network goes through attention, which a learned direction can raise where whole-state patching leaves it low. Interventions that account for it are the next place to look.

- **Audit claims the same way.** A claim that a direction is where a model represents a behaviour, in safety work as elsewhere, should come with the network's own effect beside it.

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

*Every number and plot is read from the paper's results files or printed by the paper. The teaser and the objective video are drawn from the paper's first-order equations at the angle on the running example's training pairs, with measured values marked as measured; the attention video shows measured values. The outlook is the authors' view, not a result of the paper. Applied and Interpretable Machine Learning group, University of Southern Denmark.*
