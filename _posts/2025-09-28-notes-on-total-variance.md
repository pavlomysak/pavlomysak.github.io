---
layout: post
title: "Notes on Total Variance, Uncertainty Quantification, and the Bias-Variance Tradeoff"
date: 2025-09-28
author: Pavlo Mysak
tags: [journal]
---

Within the first month of working toward my master’s degree at Boston University, I noticed a pattern of the same ideas reappearing across different classes, but under different names and from different angles.

Two of those ideas were the law of total variance and the bias-variance tradeoff. And while the math itself is straightforward enough, what caught my attention is how different fields frame and interpret them. I haven’t seen a post tying these perspectives together, so I figured I’d take a shot at formalizing this connection.

## Law of Total Variance (Eve's Law)

Let’s start with the probability theory side of things. The law of total variance tells us:

$$ \text{Var}(Y) = \mathbb{E}[\text{Var}(Y \mid X)] + \text{Var}(\mathbb{E}[Y \mid X]) $$

If you’ve never seen this before it may look a little cryptic or suspicious, but it’s called a law for a reason. And you don’t just have to take my (or Eve’s) word for it: with the law of iterated expectations (Adam’s Law) and some algebra, you can prove it yourself.{% include sidenote.html id="eve" text="Or skip the algebra: there's a clean [proof here](https://statproofbook.github.io/P/var-tot)." %} Turns out Adam & Eve’s contributions to probability theory are vastly underappreciated.

The key idea is that the total variance of $$Y$$ can be split into two pieces:

- the *within-group variance*, $$\mathbb{E}[\text{Var}(Y \mid X)]$$
- the *between-group variance*, $$\text{Var}(\mathbb{E}[Y \mid X])$$

If you’ve ever seen ANOVA, this probably rings a bell. In that world, the whole point is to compare between-group variance to within-group variance: if the former is substantially larger, it’s evidence that group means are likely different.

That’s one way to read this formula. But notice that $$X$$ can be *anything* we condition on, and the interpretation changes with it. When $$X$$ is a covariate, the between-group term is real variation in the population. Adults and children really do differ in height; there's nothing uncertain about that. To read this decomposition in the [language of uncertainty](https://andrewcharlesjones.github.io/journal/epi-ali-uncertainty.html), we have to condition on something else.

### Conditioning on what we don't know

In a Bayesian model, the thing we don't know is the parameter $$\theta$$. So take a new observation $$\tilde{y}$$ at some input $$x$$, and apply Eve's law with $$\theta$$ in place of $$X$$, averaging over the posterior $$p(\theta \mid D)$$:

$$ \text{Var}(\tilde{y} \mid x, D) = \underbrace{\mathbb{E}_{\theta \mid D}\big[\text{Var}(\tilde{y} \mid x, \theta)\big]}_{\text{aleatoric}} + \underbrace{\text{Var}_{\theta \mid D}\big(\mathbb{E}[\tilde{y} \mid x, \theta]\big)}_{\text{epistemic}} $$

Now the two pieces mean exactly what we want them to:

- The first term is **aleatoric uncertainty**: the noise left over even if we knew $$\theta$$ exactly. That is, it’s the “noise we’re stuck with.”
- The second term is **epistemic uncertainty**: how much the predicted mean moves across the parameter values that are still plausible given the data. As we collect more data the posterior concentrates, and this term fades away, which lines up perfectly with the intuition.

## Bias-Variance Tradeoff

Now let’s switch gears to machine learning. A classic idea here is the [bias–variance tradeoff](https://mlu-explain.github.io/bias-variance/). You’ve probably heard the high-level version before: models with too much flexibility tend to have high variance, while models that are too simple/rigid tend to have high bias. But let’s actually derive where this decomposition comes from.

Suppose the thing we want to predict is

$$ y = h(x) + \varepsilon $$

where $$h(x)$$ is the true signal and $$\varepsilon$$ is noise with mean zero and variance $$\sigma^2$$, independent of everything else. Our prediction, $$\hat{y}(x;D)$$, depends on the dataset $$D$$ we happened to train on. A natural measure of error is the squared gap between the prediction and the observation, $$(y - \hat{y}(x;D))^2$$.

The trick is to pivot around the expected prediction, $$\bar{y}(x) = \mathbb{E}_D[\hat{y}(x;D)]$$. In other words, add and subtract the same things:

$$ y - \hat{y}(x;D) = \varepsilon + \big(h(x) - \bar{y}(x)\big) + \big(\bar{y}(x) - \hat{y}(x;D)\big) $$

Now square it and take the expectation over both the noise and the dataset (think of it as averaging over many possible training samples and test points). Here’s the nice part: every cross term vanishes. The noise has mean zero and is independent of $$D$$; $$\bar{y}(x) - \hat{y}(x;D)$$ has mean zero over $$D$$ by construction; and $$h(x) - \bar{y}(x)$$ is just a constant. So we’re left with:

$$ \mathbb{E}\big[(y - \hat{y})^2\big] = \underbrace{\sigma^2}_{\text{noise}} + \underbrace{\big(h(x) - \bar{y}(x)\big)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}_D\big[(\hat{y}(x;D) - \bar{y}(x))^2\big]}_{\text{variance}} $$

That’s the bias–variance decomposition, including the term that usually gets left off the slide: irreducible noise. It tells us that prediction error isn’t just one homogeneous thing; it’s the sum of three different sources.

... doesn’t this look kind of familiar?

## The Comparison

Let's line everything up:

- $$\mathbb{E}_{\theta \mid D}[\text{Var}(\tilde{y} \mid x, \theta)] \rightarrow$$ **aleatoric uncertainty**
- $$\text{Var}_{\theta \mid D}(\mathbb{E}[\tilde{y} \mid x, \theta]) \rightarrow$$ **epistemic uncertainty**
- $$\sigma^2 \rightarrow$$ **noise**
- $$\mathbb{E}_D[(\hat{y} - \bar{y})^2] \rightarrow$$ **model variance**
- $$(h - \bar{y})^2 \rightarrow$$ **bias squared**

How can we match these up? Well, let’s start with the easy one. Aleatoric uncertainty and the noise term are the same idea wearing different clothes. Both are what’s left once you know everything the model could possibly know, and neither shrinks with more data.

Epistemic uncertainty and model variance are long-lost cousins. Both measure how much our answer depends on the particular data we happened to see, and both shrink as $$n$$ grows. They're cousins rather than twins because they come from different philosophies: model variance imagines re-running the experiment on many hypothetical datasets and watching the prediction wobble, while epistemic uncertainty takes the one dataset we actually have and asks how much the posterior still lets the prediction move.{% include sidenote.html id="bvm" text="In well-behaved models with plenty of data, the two even agree numerically. That's the Bernstein–von Mises theorem: the posterior ends up looking like the sampling distribution of the MLE." %} Different question, same spirit.

Which leaves bias as the odd one out. Nothing in the Bayesian decomposition corresponds to it, and that's not an accident. That decomposition is computed *inside* the model: it assumes the model family is correct and only asks which member of the family is right. Bias is the error of the family itself. A misspecified model can have a tight posterior and a tiny epistemic term while being systematically wrong.{% include sidenote.html id="ppc" text="This is exactly why posterior predictive checks exist: they're one of the few tools that let a model notice it might be the wrong model." %}

So is bias epistemic or not? It turns out, it's all in how you define epistemic uncertainty.

### Statistical Learning Perspective

If we take the **statistical learning** definition, epistemic uncertainty only refers to uncertainty that comes from *dataset* randomness. In that framework, bias is not part of epistemic uncertainty, because it’s not random at all. It’s a deterministic shift caused by a misspecified model class. You could collect infinite data and the model would still be wrong in the same way.

Under this view:

- Epistemic uncertainty = model variance
- Aleatoric uncertainty = noise

and bias is a separate, non-uncertainty term: a kind of structural error.

### Uncertainty Quantification Perspective

If we broaden the lens to the **uncertainty quantification (UQ)** perspective, epistemic uncertainty is anything stemming from lack of knowledge. That includes both:

- our uncertainty about the parameters (**variance**), and
- our uncertainty about whether the model form is even correct (**bias**).

In this view bias is still reducible, just not by collecting more data. You reduce it by building a better model.

## Conclusion

And that’s the punchline. The bias–variance decomposition and the aleatoric–epistemic split aren’t rival frameworks but the same story told in two different dialects. The former slices error by statistical origin (noise, bias, variance), while the latter slices it by philosophical origin (randomness vs. ignorance). Condition on the right thing and they line up term for term, with one exception: bias, the one kind of error a model can't see from the inside.
