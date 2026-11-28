> Markdown version of the project page at https://aiml-sdu.github.io/whose-effect-page/. The toys and interactive figures are on the web page. Every number here also appears there and comes from the paper or its results files.

# Whose Effect Is It?

How objectives inflate learned subspace interventions

A direction learned inside a language model can move its answer three times as far as changing the input does. How much room the network leaves above the whole can be predicted from one angle, before any training. The objective that trains the direction decides how much of that room it takes.

*Figure.* Drag the orange direction. Its part of the change reaches the orange mark on the blue ruler, and the whole change reaches *T*. Drawn at 79.1°, the angle in the running example below.

## One direction, three times the whole

Our running example is Qwen2.5-0.5B reading a short movie review, and the answer we follow is how strongly it prefers “terrible” to “great”. Changing the review moves that answer by *T*. Copying the whole last state from the other run moves it by exactly *T*, since the answer depends on the input only through that state. One direction of the same state, learned by distributed alignment search (DAS), moves it by 2.98 *T*.

*An interactive figure on the web page.*

- base: I thought this movie was sweet, I cherished it.  Conclusion: This movie is (label “great”)
- source: I thought this movie was vile, I hated it.  Conclusion: This movie is (label “terrible”)

| At the readout of the running example | Effect |
|---|---|
| Changing the input, T | 1.00 T |
| Whole-state patching | 1.00 T |
| Difference of means, untrained | 1.04 T |
| Readout direction, untrained | 1.00 T |
| DAS, squared error aimed at T | 1.02 T |
| DAS, cross-entropy | 2.98 T |
| Maximum effect, a search over directions | 3.24 T |
| Ceiling on the test pairs | 3.40 T |

*Figure.* Means over the 100 test pairs. Effects on this page are in units of *T*, the total effect. Blue is what the network itself does, orange what a learned direction does, and teal a direction that is not trained. The maximum effect is the effect on the test pairs of the best direction that a search on the training pairs finds, and the ceiling is the top eigenvalue on the test pairs. The first is a cautious and the second a generous estimate of how far one direction can climb ([Proposition 6](#thm-bracket)). From the angle on the training pairs alone, the toy above predicts a ceiling of 3.14 *T* before any training, near the maximum effect.

The whole state holds everything the direction holds. Whose effect, then, is the excess?

## The part and the rest add up to the whole

The theory on this page is first order. It keeps the part of an effect that is linear in the change of the state, while every effect measured on a network is exact. The part of the change Δ along a direction *d* then moves the answer by (*w*·*d*)(*d*·Δ), where *w* is the direction the answer reads, and the rest of the change moves it by the difference. Drag *d* toward *w*, and the part climbs above *T* while the rest turns negative.

*An interactive figure on the web page.*

*Figure.* A direction at angle φ from the change moves the answer by cos φ · cos(θ − φ) / cos θ times *T*, where θ is the angle between the change and *w*. The grey dashes are the rest of the change, and the dotted lines carry the part and the whole to the ruler. The buttons set θ to the running example's angle or to the quartiles of the angles we measured.

## The objective decides where it lands

Training picks a point on this curve. An objective that keeps rewarding effect, as the mean effect does, climbs to the ceiling. Cross-entropy climbs most of the way and slows as the answer saturates. One aimed at *T* stops at *T*.

*An interactive figure on the web page.*

*Figure.* One pair, trained with Adam from three starts, as DAS trains from three, with the same number of steps for every objective. A random start in a large state has almost no effect; here the starts are spread along the curve, to show that the objective, not the start, sets where training lands. Drag a ring to move its start. Cross-entropy is shown by its two-label part, whose answer starts at −*T*/2 in log odds, with *T* = 5.06, the running example's means.

## Fourteen models, only the objective changed

We trained DAS at the readout of fourteen models on 1168 cases, changing only the objective. Cross-entropy lies above *T* in 1096 of the 1124 cases with room, and the squared error aimed at *T* lands within a median of 3.0% of *T*. Nor does the excess depend on rank one. In the two-label cases, from rank 2 to 64, cross-entropy DAS keeps 0.97–1.01 of its rank-one effect, since under one shared readout direction every rank below the state's dimension has the same ceiling.

*An interactive figure on the web page.*

*Figure.* The maximum effect is the effect on the test pairs of the best direction that a search on the training pairs finds.

## One angle predicts the ceiling

In the two-label cases of the thirteen uncapped models, the angle on the training pairs predicts the maximum effect on the test pairs to within a median error of 2.0–5.3% per model, before any direction is trained.

*An interactive figure on the web page.*

*Figure.* Each dot is one case. The dashed curve is ½(1 + 1/cos θ). Gemma-2 caps its logits and is left out, as in the paper.

## Inside the network

Away from the readout, copying one cell no longer gives *T*, so the reference is measured there. It is *G**, what the cell adds together with the region of its layer where it adds most. Click a cell, or show where each objective lands.

*An interactive figure on the web page.*

*Figure.* The running example's map. Hatched cells are off-route, where *G** shows no significant positive effect and DAS still moves the answer, further than *G**. The mean-effect objective rewards the mean effect itself.

## Through attention

A head at the last position, in the first block that reads the cell, weighs the cell by a score. Whole-state patching moves that score by *a*·Δ, which is zero when the score does not depend on the change, while one direction can move it by up to ½(*a*·Δ + ‖*a*‖‖Δ‖).

*An interactive figure on the web page.*

*Figure.* The weight before any patch starts at 0.035, that of a head in the running example whose attention to the verb DAS raises to 0.77, on the 50 test pairs with a negative source. That head sits in block 12, one block after the toy's, where the last position's query already depends on the cell. The angle and the strength are set for illustration. Over all the test pairs, freezing attention removes 89% of the effect of DAS at that verb, and 0.75 of its summed effect at the off-route cells of the six smallest models.

## Reporting a learned effect

Report a learned effect beside *G**, read it from the intervals, and freeze attention. The calculator applies the paper's rules, and our library, OwnEffect, runs them on a model.

*An interactive figure on the web page.*

```
from owneffect import OwnEffect

oe = OwnEffect(model, tokenizer) # a Hugging Face model, eager attention
oe.prepare(train_pairs) # each pair: base and source spans, two labels
_, ctx = oe.own(layer=6, region=1) # G*'s context, chosen on the training pairs
oe.prepare(test_pairs)
oe.report(layer=6, region=1, direction=d, context=ctx)
# G*, e, e - G*, e / G* and the share freezing removes, with intervals
```

## Whose effect it is

The network fixes the range of a learned part, and the objective decides where in that range the part lands. Changing only the objective, with whole-state patching as the reference, shows the excess to be largely the objective's effect. A larger learned effect is therefore not, by itself, stronger evidence that the part carries the variable. Read this way, the lead of DAS in CausalGym, the only method there trained to move the answer, is all, or nearly all, excess over whole-state patching at the regions it chose.

The theory holds for any linear, orthogonal part of the change, whatever method chose it. The experiments test DAS. The paper does not test, by a criterion independent of effect size, whether a direction at the ceiling localises the variable worse than one near *G*.

## The results, stated

Numbered as in the paper.

**Proposition 1. The complete-cut identity.** (checked in Lean.) Where every path from the input to the answer passes through the copied states, whole-state patching moves the answer exactly as far as changing the input does.

A pair is a base input and a source input with labels $y_b$ and $y_s$. The answer is the log odds of the source label over the base label, $z := o_{y_s} - o_{y_b}$, and the total effect is $T := z(x_s) - z(x_b)$. Whole-state patching at a site $S$ runs the base input with the states at $S$ taken from the source run, and $G(S)$ is the change in $z$. If $C$ is a complete cut, either every position of one layer, in a model whose blocks read only the previous block, for two inputs of the same length with aligned positions and the same padding, or the readout, the last block's output at the last position, then for each pair

$$G(C) = T \quad \text{exactly.}$$

[Where the page shows it ↑](#question)

**Theorem 2. The range of one direction.** (checked in Lean.) Every direction's mean effect lies between the smallest and the largest eigenvalue of one matrix, and whole-state patching gives the sum of all of them.

For states of dimension $D$, and for each pair, let $w$ be the gradient of the answer at the midpoint of the base and the source state, and let

$$M := \operatorname{sym}\,\mathbb{E}\big[w\,\Delta^\top\big],$$

with eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_D$. An interchange along a unit $d$, which copies the part $dd^\top\Delta$ of the change, has mean effect $\mathbb{E}[e(d)] = d^\top M d$, and as $d$ ranges over unit vectors this takes every value in $[\lambda_D, \lambda_1]$ (for $D \ge 2$). Whole-state patching has mean effect $\operatorname{tr} M = \sum_j \lambda_j$, and its exact mean effect equals $\operatorname{tr} M$ up to an error of third order in $\Delta$. An interchange along a subspace of rank $k$ has a mean effect between the sums of the $k$ smallest and the $k$ largest eigenvalues. For a single pair and $D \ge 2$,

$$\lambda_1 = \tfrac12\big(w^\top\Delta + \|w\|\,\|\Delta\|\big) \;\ge\; w^\top\Delta,$$

with equality only when $w$ and $\Delta$ point the same way.

[Where the page shows it ↑](#excess)

**Proposition 3. One shared direction.** (checked in Lean.) When the pairs' gradients share one direction, one angle θ sets the ceiling, ½(1 + 1/cos θ) times the whole, on the bisector of the mean change and the readout direction.

Suppose $\mathbb{E}[w\Delta^\top] = \bar w\, m^\top$, as under a shared readout direction or a single code, in which every pair changes the state along one direction, and let $\theta \in [0^\circ, 90^\circ)$ be the angle between $\bar w$ and $m$. Then the mean effect is $e(d) = (d^\top \bar w)(d^\top m)$, the readout direction and the mean change both give the trace $\operatorname{tr} M = \bar w^\top m$, and if $\theta > 0$, for the unit $d$ at angle $\varphi$ from $m$ toward $\bar w$,

$$\frac{e(d)}{\operatorname{tr} M} = 1 + \frac{\sin\varphi\,\sin(\theta - \varphi)}{\cos\theta},$$

with the maximum at the bisector $\varphi = \theta/2$, where

$$\frac{\lambda_1}{\operatorname{tr} M} = \frac12\Big(1 + \frac{1}{\cos\theta}\Big).$$

[Where the page shows it ↑](#excess)

**Corollary 4, with Definition 4. Where an objective lands.** (checked in Lean.) An objective in pure form that keeps rewarding effect selects the ceiling, and one aimed at a target stops at the target when the range contains it.

An objective $L(d) = \ell(\mathbb{E}[e(d)])$ depends on $d$ only through the mean effect. It is effect-seeking in pure form if $\ell$ is strictly decreasing, and target-aimed in pure form, with target $\tau$, if $\ell$ is uniquely minimised at $\tau$. An effect-seeking objective selects the top eigenspace of $M$ and reports $\lambda_1$, an excess of $-\sum_{j \ge 2}\lambda_j$ over whole-state patching. An objective aimed at $\tau$ selects the directions with $d^\top M d = \tau$, which exist if and only if $\lambda_D \le \tau \le \lambda_1$. At the readout $\operatorname{tr} M = T$ up to an error of third order, so an objective aimed at $T$ in pure form reaches $T$ whenever $T$ lies in the range.

Beside the corollary: the squared error that DAS is trained with here is taken pair by pair, which is not of this form, and the corollary does not fix where it lands. Under one shared readout direction, every minimiser of the squared error aimed at the pairs' first-order totals $w_i^\top\Delta_i$ has mean effect $\operatorname{tr} M$, which at the readout is $T$ up to an error of third order.

[Where the page shows it ↑](#objective)

**Proposition 5. Cross-entropy at the readout.** (checked in Lean for equal pair weights.) Cross-entropy splits into a part that rewards a larger effect near the base run and a part that rewards the two labels for holding more of the probability.

For probabilities $p = \operatorname{softmax}(o)$, with $\nu := p_{y_s} + p_{y_b}$ the two labels' share of the probability, the loss splits exactly as

$$-\log p_{y_s} = \log\big(1 + e^{-z}\big) - \log\nu .$$

Near the base run, where the effects are small, the mean of the first term over the pairs is, up to terms of second order in the effect, a constant minus $\mathbb{E}[q\,e(d)]$, with $q_i := 1/(1 + e^{z_i})$, the base label's share of the two labels' probability in the base run.

[Where the page shows it ↑](#objective)

**Proposition 6. Bracketing the population's ceiling.** (checked in Lean for a finite draw with d fixed.) The maximum effect, measured on pairs that did not choose its direction, is a cautious estimate of how far one direction can climb in the population, and the ceiling on the test pairs a generous one.

Let a direction $d$ be chosen without the test pairs, and let the test pairs be drawn independently of $d$, from a population whose mean matrix is $M_{\mathrm{pop}}$. To first order, the mean effect of $d$ on the test pairs estimates $d^\top M_{\mathrm{pop}}\,d$ without bias, and $d^\top M_{\mathrm{pop}}\,d \le \lambda_1(M_{\mathrm{pop}})$. The top eigenvalue of $M$ on the test pairs is, in expectation, at least $\lambda_1(M_{\mathrm{pop}})$.

[Where the page shows it ↑](#question)

**Definitions 5 and 6. The reference at a cell, and off-route cells.** G* is what a cell adds together with the region of its layer where it adds most, and a cell is off-route where G* shows no significant positive effect and a direction still moves the answer, further than G*.

For a cell $X$ and another region $Y$ of the same layer, the context of $X$ is the region $Y$ with the largest mean of $G(X \cup Y) - G(Y)$ on the training pairs, if that mean exceeds the mean of $G(X)$. Measured on the test pairs, $G^*(X) := G(X \cup Y) - G(Y)$ with that context, or $G(X)$ if there is none.

A cell is off-route for a direction with effect $e$ if, by raw 95% intervals over $T$, the interval of $G^*$ does not lie above zero, while the intervals of $e$ and of $e - G^*$ both lie above zero.

[Where the page shows it ↑](#inside)

**Proposition 7, with Definition 7. Raising attention that whole-state patching leaves low.** (checked in Lean.) One direction can raise a later head's score on a cell by up to ½(a·Δ + ‖a‖‖Δ‖), even where whole-state patching leaves it unchanged.

Take a site at position $p$ before the last position $n$, with states of dimension $D \ge 2$, and one head at $n$ in the first block that reads the site's layer. Let $a$ be the gradient of its score on $p$ in the state $h_p$, at the base state. To first order in the score, whole-state patching changes the score by $a^\top\Delta$, and an interchange along a unit $d$ by $(a^\top d)(d^\top\Delta)$, whose maximum over $d$ is

$$\tfrac12\big(a^\top\Delta + \|a\|\,\|\Delta\|\big),$$

attained at the bisector of $a$ and $\Delta$ when $a \ne 0$, $\Delta \ne 0$ and they do not point opposite ways. Freezing attention keeps every head's attention probabilities at their values in the unpatched base run, and the share of an effect $e$ that runs through attention is $1 - e_{\mathrm{frz}}/e$.

[Where the page shows it ↑](#attention)

## Details

**Checks of the main counts**

Each check changes one part of the measurement and keeps the rest. At the readout the main count is 1096 of the 1124 cases with room above *T*, and inside the network it is 16,489 of the 18,221 cells.

| Check (what varies) | Result | Main result |
|---|---|---|
| *At the readout, cross-entropy DAS above T* | | |
| Pairs in which only the subject's number changes | 84 of 84 cases, per-model medians 1.20–2.14 | CausalGym's pairs, 84 of 84, 1.17–2.09 |
| IOI on five held-out templates, two names | 13 of 13 with room, median 1.74. Twenty names, no room | 13 of 13, median 1.80 |
| RAVEL on its held-out prompts | 223 of the 224 with room (238 cases), median 2.25 | 255 of 255, medians 2.21 and 2.39 in two groups |
| Kumon and Yanaka, no strings shared with training (14 of the 15 constructions) | 172 of 196, median 1.74 | the same 14 constructions, 170 of 196, median 1.74 |
| Kumon and Yanaka's out-of-distribution set | room in 97 of 210, above T in 90 of these, median 0.45 | room in 210 of 210, above T in 183, median 1.61 |
| Sentiment trained on the movie template, tested on another | room in 60 of 121, above T in 54 of these, median 0.83 | the same target templates, room in 104 of 104, above T in 103, median 3.32 |
| Test pairs also in training left out (5–8 of 50, 2–4 of 100) | 33 of 42 negative-polarity and 42 of 42 number-only cases | with them, 32 of 42 and 42 of 42 |
| Clusters by sentence | 1029 of 1168 cases kept, 969 of the 996 with room under both units | the same 969 of these 996 |
| Ten passes instead of one | 1102 of 1124, six gained and none lost, per-model medians 1.70–3.09 | 1096 of 1124, 1.64–3.00 |
| False-discovery control within each model | 1093 of 1124, ten passes 1098, mean-effect objective 1121 | raw, 1096, 1102 and 1124 |
| *Inside the network, cross-entropy DAS* | | |
| Raw intervals, no false-discovery control | above G at 16,560 cells, above G* at 16,099 | 16,489 and 15,998 |
| Off-route with false-discovery control | 4270 cells | 4300, raw intervals |
| G*'s context chosen on test pairs | above G* at 15,954 cells | 15,998 |
| DAS patched jointly with G*'s context region | above G* at 16,110 cells, share beyond G* 0.52–0.62 per model | 15,998 cells, 0.54–0.64 |
| Share beyond G*, signed, Σ(e − G*)/Σe over cells | 0.51–0.62 per model | 0.54–0.64 |
| Share beyond G*, only cells whose interval of e − G* lies above zero | 0.54–0.63 per model | 0.54–0.64 |

**The test of model size**

Three sizes per family, and in Qwen2.5 also the step from 7B to 32B. Each cell is the median over the family's common tasks of the per-task change, in percent, with a 95% interval from resampling tasks. The maximum effect and cross-entropy DAS grow at every step, except DAS at Llama's first step, whose interval includes zero, and the share of the maximum that DAS reaches falls at every step.

| Step | Maximum effect | Cross-entropy DAS | Share of the maximum |
|---|---|---|---|
| Pythia 410m to 1b (84 tasks) | +8.3 [5.2, 11.3] | +5.5 [2.7, 9.2] | -1.6 [-2.4, -0.5] |
| Pythia 410m to 6.9b (84 tasks) | +23.9 [20.3, 29.6] | +15.8 [14.1, 18.0] | -6.0 [-7.8, -4.0] |
| Qwen2.5 0.5B to 1.5B (84 tasks) | +4.8 [2.5, 6.9] | +3.3 [0.6, 6.0] | -1.5 [-3.4, -0.7] |
| Qwen2.5 0.5B to 7B (84 tasks) | +30.1 [25.1, 33.0] | +18.1 [13.0, 21.6] | -8.5 [-10.5, -7.6] |
| Qwen2.5 7B to 32B (86 tasks) | +18.0 [10.6, 22.7] | +8.5 [5.2, 11.0] | -5.4 [-7.9, -3.5] |
| Llama 3.2-1B to 3.2-3B (84 tasks) | +2.4 [0.6, 4.3] | +1.7 [-0.7, 3.7] | -0.9 [-1.6, -0.3] |
| Llama 3.2-1B to 3.1-8B (84 tasks) | +41.4 [34.9, 54.7] | +28.9 [24.5, 35.4] | -9.2 [-11.5, -7.1] |

**Where cross-entropy falls short**

Of the 28 cases with room where cross-entropy does not lie above *T*, 27 are negative-polarity constructions whose pairs run one way, with “ever” as the base label. In their base runs the two labels hold a median of 0.4 to 0.9 percent of the probability per model, so cross-entropy keeps little of its reward for lowering the base label. The maximum effect draws a median of 0.79–0.95 of its gain from lowering “ever”, and cross-entropy DAS a median of 0.06 over the models. On the same pairs run both ways the two shares are about one half, as the symmetry of mirrored pairs leads one to expect, in every model but Gemma-2.

**CausalGym and a published sentiment direction**

In CausalGym's published tables DAS scores a median of 2.1–3.1 times vanilla, its whole-state patching, at each model size, and lies above vanilla in 251 of the 261 entries. In our rebuilt maps of the six smallest models, with *G**'s context picked on the test pairs as CausalGym picks each method's region, *G** gives about what vanilla's best region gives at the region that DAS prefers in each layer, and DAS about twice as much. Summed over layers and tasks, the excess of DAS over *G** is between 1.01 and 1.05 times its lead over vanilla in each model.

The code released with CausalGym's scores passes the token positions of base and source to the interventions in swapped order. The swap does no harm when the two sentences of a pair line up token by token, so that a patched region ends at the same position in both. Often they do not. The changed word can be one token in one sentence and two in the other, or one sentence can hold a token that the other lacks, such as a comma. From there on a region ends at different positions in the two sentences, and every interchange, of every method and in training as in evaluation, reads the source run's state at the base sentence's position, where the source sentence holds another token. The base run's states, on which the methods that learn from states alone are fitted, are likewise collected at the source sentence's position. Positions differ in this way on 19 of the 29 tasks, for 12 to 100% of their training pairs. On the ten tasks that the swap leaves untouched, DAS still lies above vanilla in all 90 entries. We have informed the authors. The two-line correction is [in our repository](https://github.com/tanyelai/whose-effect/blob/main/experiments/causalgym/rerun/position_fix.patch), and our rebuilt maps do not use the released code.

The code of Tigges et al. patches their sentiment direction at every position of one layer, a site where whole-state patching scores exactly 100%. A score above 100% there measures how the network responds to a state that neither input produces, so it cannot show that a direction holds sentiment more cleanly than the whole state.

**Data**

| Source | Taken from | What we use | Licence |
|---|---|---|---|
| CausalGym (Arora et al., 2024) | aryaman/causalgym on Hugging Face, revision 95349c3 | 29 syntactic tasks as released, 400 training and 100 test pairs each, mirrored | MIT (dataset card) |
| CausalGym, number only | our re-pairing of its six number-agreement tasks | the source keeps the base's lemma and changes the subject's number; few test pairs have their mirror | as CausalGym |
| Kumon and Yanaka (2026) | kumoryo9/shared-mech on Hugging Face, revision d57aeab | 7 filler–gap and 8 negative-polarity constructions, built with the authors' loader; negative-polarity pairs one way, with “ever” as the base label | MIT (dataset card) |
| RAVEL (Huang et al., 2024) | github.com/explanare/ravel, commit e421fc9 | two-label tasks from its attributes, built per model from the entities the model knows | MIT |
| Sentiment templates (Tigges et al.) | github.com/curt-tigges/eliciting-latent-sentiment, commit 037cbc9 | nine templates, built per model with the authors' one-token word filter | MIT |
| SST (Socher et al., 2013) | the copy in the same repository | SST's own split, in two prompts | as distributed there |
| IOI (Wang et al., 2023, and ours) | redwoodresearch/Easy-Transformer, commit ea15315; our own frame | twenty names or one pair of names | MIT |

**Training and measurement**

- Fourteen base checkpoints from six families, GPT-2 small to Qwen2.5-32B, at revisions pinned in the repository, all in float32.
- DAS trains with Adam for one pass over the training pairs, with CausalGym's batch size of 4 and a constant learning rate of 5×10⁻³. At the readout the directions are also kept after ten passes. Every objective starts from the same three initialisations at the readout. Inside the network cross-entropy and the squared error aimed at G start from three, the other objectives from one.
- A direction is a free vector normalised to unit length. A rank-k subspace is spanned by the orthonormal basis of a free D×k matrix, and the subspace of rank D−1 is the complement of a free unit vector.
- The search for the maximum effect runs Adam on all the training pairs for 100 steps, at a learning rate that falls from 10⁻³ to 10⁻⁵ on a cosine. It starts from the top eigenvector of M on the training pairs and from the run of the mean-effect objective with the largest mean training effect after ten passes. The direction with the largest mean training effect is kept and measured on the test pairs.
- A test cluster is a pair and its mirror, or a pair alone where it has none. Intervals are percentile intervals from 2000 resamples of test clusters, except that the test of model size resamples whole tasks and a per-model ratio of CausalGym's rebuilt maps resamples constructions, and a ratio that involves λ₁, which is recomputed on each resample, takes the basic interval. RAVEL's tasks, whose test pairs share entities, take a two-way cluster interval by entity for the total effect, the room above T, the excess and the comparison of objectives at the readout.
- At the readout a case is counted by its interval alone. Inside the network a count of cells above a reference uses the false-discovery control of Benjamini and Hochberg at q = 0.025 within each model.
- Inside the network the six smallest models are mapped on residual-stream states at a region's last token, at every second layer and at the readout, with at most one context region. 460 of the 468 maps meet the conditions for a case. They hold 20,286 cells that the input's change reaches, and 18,221 once cells whose region is empty in some pair are left out.

**What Lean checks**

The statements above marked as checked, and the rest of the paper's formal statements, are checked in Lean 4 with Mathlib. lake build in the repository's lean folder builds every theorem with no sorry, on Lean's standard axioms only, and the folder's README maps each statement to its files. Statements about effects are proved as exact statements about their linear term, in the forms and with the exceptions that the paper's Appendix A.15 lists. Lean does not check the measurements on trained models.

## Cite

```
@article{tanyel2026whose,
 title = {Whose Effect Is It? How Objectives Inflate Learned Subspace Interventions},
 author = {Tanyel, Toygar and Ayvaz, Serkan},
 journal = {arXiv preprint arXiv:2611.05033},
 year = {2026},
 url = {https://arxiv.org/abs/2611.05033}
}
```
