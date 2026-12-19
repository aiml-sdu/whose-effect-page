> Markdown version of https://aiml-sdu.github.io/whose-effect-page/

# Whose Effect Is It? How Objectives Inflate Learned Subspace Interventions

Toygar Tanyel, Serkan Ayvaz

Centre for Industrial Software, University of Southern Denmark

A direction learned by DAS can move a language model's answer about three times as far as copying the whole state does, though the whole state contains it. To first order, the network sets how far a part can go, and the objective decides how much of that room it takes.

## Abstract

Interpretability often locates concepts by copying part of a language model's state from one input into another (activation patching). A larger output change counts as stronger evidence that this part carries the concept. Methods that learn which part to copy often change the output more than the whole state does. By that reading, learned parts isolate the concept more cleanly. Yet the whole contains the part. So whose effect is this excess, the network's or the method's? Copying the whole state learns nothing, so it shows what the network produces. We prove that the first-order effects of orthogonal parts add up to that of the whole. A part therefore exceeds the whole exactly when the rest moves the output back, which does not require isolating the concept more cleanly. Objectives that reward a larger effect select such parts. Distributed alignment search with cross-entropy, for example, exceeds the whole-state copy just before the output on almost all tasks, and inside the network at most sites. In both, changing only its objective to target what the network produces removes most of the excess. It therefore comes largely from the objective, so a larger learned effect alone is not stronger evidence.

## How a patch is read

Interpretability often asks where a language model keeps a concept. It runs the model on two inputs that differ in that concept, copies part of the state from one run into the other, and watches how far the output moves.

- *The whole*: **Whole-state patching** Copy a site's whole state. It learns nothing, so what it moves is the network's own doing.

- *A part*: **Learned parts** Methods such as distributed alignment search (DAS) learn which part to copy, a direction or a subspace, by training it on the patched output.

- *The reading*: **Bigger is cleaner** A larger change counts as stronger evidence, so a learned part that moves the output more than the whole seems to isolate the concept better.

Yet the whole contains the part. To first order, a part moves the answer further than the whole only when the rest of the state moves it back. The paper asks whose effect that excess is, the network's or the method's.

## A part that beats the whole

Our running example: Qwen2.5-0.5B reads a movie review (the base run) and one of the opposite sentiment (the source run). The answer is the log odds of the source label over the base label. At the readout, the model's last state before it answers, copying the whole state from the source run into the base run (whole-state patching) moves the answer exactly as far as changing the review does. We call that distance *T*. One direction of that state, learned by DAS with cross-entropy, moves the answer 2.98 *T*.

![Bars: whole-state patching 1.00 T, readout direction 1.00 T, difference of means 1.04 T, DAS with squared error aimed at T 1.02 T, DAS with cross-entropy 2.98 T, under the ceiling on these pairs, 3.40 T.](media/puzzle.svg)

*The running example's readout: means over 100 test pairs, DAS as the mean of three runs, with the 95% interval of cross-entropy. On these pairs the angle (79.8°) and the first-order effect of the whole (1.02 *T*) give a ceiling of 3.40 *T*. The circle video's 3.14 *T* is the ceiling predicted from the training pairs.*

A cut is a site that the answer depends on entirely. Two kinds are complete: the readout, and every position of one layer when the two inputs align token by token. At a complete cut, whole-state patching moves the answer exactly as far as changing the input does (Proposition 1), so there it is an exact reference. A single cell inside the network, one position at one layer, is only a partial cut. There the network's own effect, *G*, has to be measured.

![The paper's Figure 2: one state at layer 2, all of layer 2, the readout, and a learned part inside the readout.](media/fig_guide_a_nodes.svg)

***Paper, Figure 2.** The running example, means over the 100 test pairs. (a) One state at layer 2. (b) All of layer 2, a complete cut. (c) The readout alone, also a complete cut. (d) Inside the readout, the part along the direction learned by DAS, and the rest.*

## The network sets the ceiling

- *Parts add up*: ***e*part + *e*rest = *e*whole** To first order, for any split of the change into orthogonal parts, where *e* is how far a patch moves the answer. A part climbs above the whole only while the rest pulls the answer back.

- *One angle sets the top*: **ceiling = ½ (1 + 1 / cos θ) *e*whole** To first order, under one shared readout direction, where θ is the angle between the mean change and that direction.

How far a part can climb is set by the network: the more of the change runs across the direction the answer reads, the higher the ceiling relative to the whole. In the two-label cases of the thirteen models whose logits are not capped (all but Gemma-2), the angle on the training pairs predicts the maximum effect on the test pairs to within a median 2.0–5.3% per model, before any direction is trained.

![The paper's Figure 4: every readout case, the ceiling predicted from the angle, and per-model medians.](media/fig_readout.png)

***Paper, Figure 4.** Effects on a log scale in (a) and (b). (a) All 1168 cases of the fourteen models, ordered by their maximum effect. (b) The two-label cases of the thirteen uncapped models, ordered by θ, with the ceiling predicted from it dashed, without the one case where the effect of DAS does not lie above zero. (c) Medians per model.*

## The objective decides where it lands

Which point of the circle a method reports is up to its objective. We retrain DAS at the readout of 1168 model–task cases in fourteen models, from the same starts, changing nothing but the objective.

- **1103 *of* 1168** readout cases in which DAS with cross-entropy lies above *T*

- **78 *of* 1124** cases with room above *T* in which DAS, aimed at *T* by a squared error, still lies above it

- **16,489 *of* 18,221** cells inside six models in which DAS with cross-entropy lies above the network's own effect there

| Objective | above *T*, of 1124 with room above *T* | median per model |
|---|---|---|
| Cross-entropy | 1096 | 1.64–3.00 *T* |
| Squared error aimed at *T* | 78 | 0.94–0.99 *T* |
| Divergence of Concept DAS (CDAS) | 262 | 0.91–1.06 *T* |
| Mean-effect objective | 1124 | 1.90–4.15 *T* |

Rank-one DAS from the same three starts. The squared error is the mean of (*e* − *T*)² over pairs; the divergence of CDAS is the Jensen–Shannon divergence to the source run's next-token distribution; the mean-effect objective is the negative mean effect. Whole-state patching gives *T* exactly. Near the base run, cross-entropy's two-label part rewards a larger weighted mean effect (Proposition 5); under one shared readout direction, every minimiser of the squared error has mean effect *T* to first order.

### Inside the network, much of the excess goes through attention

At a single cell, whole-state patching no longer gives *T*, so a learned direction is read against *G*, whole-state patching of the same cell. At the verb of the running example, over its 100 test pairs, *G* is 0.09 *T*, and the direction DAS learns there with cross-entropy moves the answer 0.86 *T*, nearly ten times as far. The video follows the 50 pairs whose source is negative, where the direction acts, with DAS's first run; on the other 50 it barely moves the answer, so the means over all 100 are smaller.

Over 18,221 cells of the six smallest models, cross-entropy DAS lies above *G* at 16,489. Freezing every attention pattern removes 0.58 of its excess over *G*, summed over cells, while whole-state patching keeps 0.90 of its own effect.

## What benchmarks reward

CausalGym ranks methods by how far their patch moves the answer; RAVEL and MIB score most of their tasks by interchange intervention accuracy. Read against whole-state patching:

- **CausalGym.** In its published tables, DAS scores a median 2.1–3.1 times vanilla, its whole-state patching, at each model size. In our rebuilt maps of six models, the lead of DAS over vanilla is all, or nearly all, excess over what whole-state patching yields at the regions DAS chose.

- **Accuracy** shows only part of it. At the readout, cross-entropy DAS lies above *T* in 1103 of 1168 cases, and two-label accuracy shows it significantly above whole-state patching in 555.

- **A score above 100%** at a complete cut is more than the network does when the input changes. The published 109.8% of a sentiment direction is one such score, and our re-implementation cannot tell it from 100%.

![The paper's Figure 8: CausalGym scores over vanilla, the rebuilt maps, and a sentiment direction.](media/fig_benchmarks.svg)

***Paper, Figure 8.** (a) CausalGym's published scores over those of vanilla, every task at every size. (b) Our rebuilt maps in six models, with *G**, whole-state patching of each cell in its best context (defined below). (c) The sentiment direction re-implemented in seven models, with the published value.*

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

To first order, the network draws the circle, and the objective picks the point on it. A larger learned effect, on its own, is not stronger evidence.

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

Every number on this page is printed by the paper or read from its results files. The teaser shows the first test pair of the running example, measured: the review verbatim, and the circles for states schematic. The videos of the circle and of the objective draw the paper's first-order equations at the angle on the running example's training pairs, with measured values marked as measured; the attention video shows measured means. Each video also comes narrated, from a script written for listening that says what the on-screen words say, with captions; it is spoken by Kokoro-82M (Apache 2.0), run locally. The outlook is the authors' view, not a result of the paper.

This website is licensed under a Creative Commons Attribution-ShareAlike 4.0 International License. It is adapted from the source code of the Nerfies website.
