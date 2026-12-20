---
title: Work
label: Work
permalink: /work/
redirect_from:
  - /my-work/
  - /my-work.html
lede: >-
  Bayesian and causal models for brand measurement. Before that, forecasting
  and pricing in consumer goods.
---

<section class="row section-start" markdown="1">
<div class="margin"><span class="label">Now</span></div>
<div class="body" markdown="1">

### [BERA.ai](https://bera.ai)
<p class="meta">Data Scientist · Brand Equity &amp; Marketing Science</p>

I work on the models behind BERA's brand measurement: what a brand is worth to consumers, and which levers actually move it.

- **Model development.** New products and existing ones alike, from the statistics on paper to making them fast and scalable in production.
- **Internal modeling library.** Led its design and development. It now underpins the whole data science function and our products heading into 2027.
- **Rigor.** Helping set the validation standard that ships with every client deliverable, from sensitivity analysis and backtesting to parameter recovery.
- **Clients.** Regular work directly with Fortune 500 brand and insights teams.
- **Model risk review.** A model I developed has been through an SR 26-2 review with a Big Four firm.

</div>
</section>

<section class="row" markdown="1">
<div class="margin"><span class="label">Before</span></div>
<div class="body" markdown="1">

### La Tourangelle
<p class="meta">eCommerce Analyst, Data Science · Forecasting &amp; pricing</p>

- Built a multitask deep learning pipeline for intermittent demand forecasting (see TRACE below), cutting purchase-order errors and saving about $300k a year.
- Engineered a discrete-event simulation that combines demand forecasts with inventory optimization to plan shipments, reducing stockouts by 15%.
- Modeled cross-retailer price sensitivity with log-log panel regression to tune promotion depth and duration.

### SUNY New Paltz
<p class="meta">Teaching &amp; Research Assistant</p>

Led lab sessions for 60+ students in statistics, SQL, visualization and machine learning, and worked on research into the causal effect of AI popularity on equity markets.

</div>
</section>

<section class="row" markdown="1">
<div class="margin"><span class="label">Education</span></div>
<div class="body" markdown="1">

<dl class="entries">
  <dt>Boston University</dt>
  <dd>M.S. Data Science<span class="sub">Bayesian statistics, mathematical statistics, causal inference, machine learning, deep learning</span></dd>
  <dt>SUNY New Paltz</dt>
  <dd>B.S. Business Analytics, minor in Economics<span class="sub">Summa cum laude</span></dd>
</dl>

</div>
</section>

<section class="row" id="projects" markdown="1">
<div class="margin"><span class="label">Selected projects</span></div>
<div class="body" markdown="1">

<div class="project" markdown="1">
### Latent volatility regimes via Bayesian Markov switching
Markets move between calm and turbulent periods that are never directly observed. This project infers those hidden regimes, and how persistent they are, from returns alone, using a hierarchical Bayesian state-space model estimated by MCMC.
<p class="links"><a href="/BayesianRegimeSwitching.pdf">Paper</a> <a href="https://github.com/pavlomysak/Bayesian-Regime-Switching/blob/main/notebooks/model_dev.ipynb">Notebook</a> <span class="tools">PyMC</span></p>
</div>

<div class="project" markdown="1">
### A Bayesian discrete choice model for affordable housing
With CHAPA, as an M.S. consulting project. How do applicants from different demographic groups decide whether to apply for affordable housing lotteries? A hierarchical discrete choice model with group-specific effects and partial pooling, so smaller groups borrow strength without being washed out, and every effect comes with honest uncertainty.
<p class="links"><a href="/CHAPA_Bayesian_Model.html">Notebook</a> <span class="tools">PyMC</span></p>
</div>

<div class="project" markdown="1">
### TRACE: intermittent demand forecasting
Most products sell nothing most days, then suddenly sell a lot. TRACE is a hybrid architecture (convolutional, recurrent and attention layers) with two heads: one for *whether* demand occurs and one for *how much*. Built from scratch at La Tourangelle across thousands of SKUs.
<p class="links"><a href="https://github.com/pavlomysak/TRACE-forecasting">Code</a> <span class="tools">PyTorch</span></p>
</div>

<div class="project" markdown="1">
### COVID-19 and the finances of skilled nursing facilities
A regression discontinuity design with fixed effects, estimating the pandemic's effect on nursing home financial performance from 2015 to 2022. Placed in the top 3 of 21 teams at the Manhattan College Business Analytics Competition.
<p class="links"><a href="/CMS_Paper_0630.pdf">Paper</a> <a href="/BAC_Presentation.pdf">Slides</a> <span class="tools">R</span></p>
</div>

Older coursework and smaller projects live on [GitHub](https://github.com/pavlomysak).

</div>
</section>
