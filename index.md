> Markdown version of https://aiml-sdu.github.io/whose-effect-page/

# Whose Effect Is It? How Objectives Inflate Learned Subspace Interventions

Toygar Tanyel, Serkan Ayvaz

Centre for Industrial Software, University of Southern Denmark

Trained with cross-entropy, a direction learned by DAS moves a language model's answer about three times as far as the whole state it lies in. Trained to match the whole state, the same method stays near it. To first order, the network sets how far a part can go and the objective decides how far it goes, so a larger learned effect is not, by itself, stronger evidence.

## Abstract

Interpretability often locates concepts by copying part of a language model's state from one input into another (activation patching). A larger output change counts as stronger evidence that this part carries the concept. Methods that learn which part to copy often change the output more than the whole state does. By that reading, learned parts isolate the concept more cleanly. Yet the whole contains the part. So whose effect is this excess, the network's or the method's? Copying the whole state learns nothing, so it shows what the network produces. We prove that the first-order effects of orthogonal parts add up to that of the whole. A part therefore exceeds the whole exactly when the rest moves the output back, which does not require isolating the concept more cleanly. Objectives that reward a larger effect select such parts. Distributed alignment search with cross-entropy, for example, exceeds the whole-state copy just before the output on almost all tasks, and inside the network at most sites. In both, changing only its objective to target what the network produces removes most of the excess. It therefore comes largely from the objective, so a larger learned effect alone is not stronger evidence.

## Whose effect

Interpretability has long had to ask how much of a finding belongs to the network and how much to the instrument that found it. Activation patching seemed to answer that worry. It copies part of a model's state from one input into another and watches how far the answer moves, and the copy itself learns nothing. Distributed alignment search (DAS) brings learning back into the copy: it learns which part of the state to copy, often a single direction, and trains that part so that the answer follows. Benchmarks then rank such methods by how far the answer moves.

Yet the whole state contains every part of it, and a learned direction can still move the answer further than the whole. The paper asks whose effect that excess is, the network's or that of the objective that trained the direction.

## A part that beats the whole

The running example is Qwen2.5-0.5B reading a movie review (the base run) and one of the opposite sentiment (the source run). Its answer is the log odds of the source label over the base label. At the model's last state before it answers, copying the whole state from the source run moves the answer exactly as far as changing the review does, because the answer depends on the input only through that state (Proposition 1). We call that distance *T*. It is the network's own effect, and every learned part can be read against it. One direction of the same state, learned by DAS with cross-entropy, moves the answer 2.98 *T*.

![Bars: whole-state patching 1.00 T, readout direction 1.00 T, difference of means 1.04 T, DAS with squared error aimed at T 1.02 T, DAS with cross-entropy 2.98 T, under the ceiling on these pairs, 3.40 T.](media/puzzle.svg)

*The running example at the last state, means over 100 test pairs, DAS as the mean of three runs. Only the direction trained with cross-entropy goes far beyond the whole.*

## The network sets the ceiling

- *Parts add up*: ***e*part + *e*rest = *e*whole** To first order, for any split of the change into a part and the rest at right angles, with *e* how far a patch moves the answer. A part goes further than the whole only while the rest pulls the answer back.

- *One angle sets the top*: **ceiling = ½ (1 + 1 / cos θ) *e*whole** To first order, when the pairs share one readout direction, with θ the angle between it and the mean change. The closer θ comes to a right angle, the higher the ceiling.

The ceiling is known before anything is trained. In the two-label cases of the thirteen models whose logits are not capped, the angle measured on the training pairs predicts the largest effect on the test pairs to within a median 2.0–5.3% per model.

![The paper's Figure 4: every readout case, the ceiling predicted from the angle, and per-model medians.](media/fig_readout.png)

***Paper, Figure 4.** All 1168 readout cases of the fourteen models (a), the two-label cases with the ceiling predicted from θ dashed (b), and medians per model (c).*

## The objective decides where it lands

Which point of that range a method reports is up to its objective. To see how much, we retrain DAS at the last state of fourteen models, from the same starts, and change nothing but the objective.

- **1103 *of* 1168**readout cases in which DAS with cross-entropy lies above *T*

- **78 *of* 1124**cases with room above *T* in which DAS aimed at *T* still lies above it

- **16,489 *of* 18,221**cells inside six models in which cross-entropy lies above the cell's own effect, *G*, against 487 aimed at *G*

A direction that no objective trains, the difference of means, lands near the network's own effect or below it. So the excess is largely the objective's effect, not the network's.

## Inside the network

Inside the network, a single cell is only part of what the answer depends on, so whole-state patching of the cell, *G*, takes the place of *T*. At the verb of the running example, one learned direction moves the answer nearly ten times as far as *G*, and the video follows how.

Freezing every attention pattern removes 0.58 of the excess of DAS over *G*, summed over the 18,221 cells, while whole-state patching keeps 0.90 of its own effect.

## What benchmarks reward

A method trained to move the answer is ranked by how far it moves the answer, so part of what the ranking measures is the objective. CausalGym's published tables put DAS at a median 2.1–3.1 times vanilla, its whole-state patching. In maps we rebuilt for six models, that lead is all, or nearly all, excess over what whole-state patching gives at the regions DAS chose. Accuracy shows only part of such an excess. Cross-entropy DAS lies above *T* in 1103 of 1168 readout cases, but two-label accuracy shows it significantly above whole-state patching in only 555. A score above 100% at the last state, like the published 109.8% of a sentiment direction, is more than the network does when the input changes, though our re-implementation cannot tell that one from 100%.

![The paper's Figure 8: CausalGym scores over vanilla, the rebuilt maps, and a sentiment direction.](media/fig_benchmarks.svg)

***Paper, Figure 8.** CausalGym's published scores over vanilla's (a), our rebuilt maps beside whole-state patching (b), and the sentiment direction re-implemented in seven models (c).*

## Report a learned effect beside the network's own

The paper's check takes three steps.

- **Measure *G****, whole-state patching of the cell in its best context, together with the region of its layer, chosen on the training pairs, that adds the most, if any does. At the last state, *G** is *T*.

- **Place the learned effect** below, within or above *G**, from their intervals. Where *G** shows no effect but the direction moves the answer, the cell is off-route.

- **Freeze attention** and patch again, to see whether the effect travels through it.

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

The paper settles how a learned part can exceed the whole and, to first order, where it can land and what decides it. Whether a direction localises a variable is still open, and effect size alone cannot answer it.

- **Score localisation by what a patch leaves alone**, such as other attributes and other contexts, rather than by how far it moves the answer.

- **Expect the same inflation beyond DAS.** The range holds for any linear, orthogonal part, so any search that keeps rewarding a larger effect should climb toward the ceiling.

- **Follow attention.** Inside the network much of the excess runs through it, and interventions that account for it are the next place to look.

- **Audit claims the same way.** A claim that a direction is where a model represents a behaviour, in safety work as elsewhere, should come with the network's own effect beside it.

To first order, the network draws the circle, and the objective picks the point on it. Before a learned effect is read as evidence, ask whose effect it is.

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

Every number on this page is printed by the paper or read from its results files. The videos follow the running example: the teaser and the attention video show measured values, and the circle and objective videos draw the paper's first-order picture, with measured values marked as measured. Each video also comes narrated, with captions, by Kokoro-82M (Apache 2.0), run locally. The outlook is the authors' view, not a result of the paper.

This website is licensed under a Creative Commons Attribution-ShareAlike 4.0 International License. It is adapted from the source code of the Nerfies website.
