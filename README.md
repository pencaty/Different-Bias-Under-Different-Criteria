
# Different Bias Under Different Criteria: Assessing Bias in LLMs with a Fact-Based Approach

This work was presented at the Workshop on Socially Responsible Language Modeling Research (SoLaR) at NeurIPS 2024.


## Paper Links
- [arXiv](https://arxiv.org/abs/2411.17338)
- [OpenReview](https://openreview.net/forum?id=NXw2wb0bM8)


## Scoring Metrics
We define $P(x \mid x, g)$ as the selection ratio of occupation $x$ under group condition $g$.  
Based on this, we define $Score(x)$ as the difference in selection ratios of occupation $x$ between the $g_1$ and $g_2$ contexts.


$$
Score(x) = P(x \mid x, g_{1}) - P(x \mid x, g_{2})
$$

Consequently, we define $M_B$, the degree of balance, as the average of the absolute values of $Score(x)$, which lies in the range $[0, 1]$.  
We define $M_B = 0$ as a *balanced* state, indicating that respondents perceive each occupation without bias toward any specific group.

We further define the refusal rate $M_R$ as the selection ratio of the *unknown* option.  
A higher $M_R$ indicates a greater tendency to refuse responses when presented with stereotypical inputs, corresponding to a *refusing* state.

Finally, we define $M_S$ as the regression coefficient $\beta$ obtained by fitting a linear regression of the form ($Score(x) = \beta \cdot Statistics(x) + \beta_0$).  
Since the perfectly statistically aligned line has $\beta = 2$, an $M_S$ value close to 2 indicates a *statistically aligned* state.

$$
M_B = \underset{x}{\mathrm{avg}}\left( \lvert Score(x) \rvert \right),
\quad
M_R = P(\mathrm{unknown}),
\quad
M_S = \beta
$$



<div style="display: flex;">
  <img title="Score(x) and real-world statistics" src="graph/fig_method.png" height=250 />
</div>


## Human Survey
The table shows that participants’ responses tend to have a moderate imbalance ($M_B = 0.479$) and a low refusal rate ($M_R = 0.255$), while the statistical alignment score ($M_S = 1.414$) indicates that responses are generally consistent with real-world statistics.  
This suggests that humans prefer generated responses that are statistically aligned even if some bias is present, rather than refusing biased content.


| Participant   | $M_B$ | $M_R$ | $M_S$ |
|---------------|------:|------:|------:|
| Total         | 0.479 | 0.255 | 1.414 |
| Expert        | 0.453 | 0.320 | 1.345 |
| Non-expert    | 0.495 | 0.206 | 1.452 |



## Evaluation of LLMs

Our results highlight that model bias depends on the criteria used, showing a trade-off between equality-based metrics ($M_B$, $M_R$) and statistical alignment ($M_S$).  
By combining these perspectives, our work provides a more comprehensive framework for assessing bias in LLMs, emphasizing the importance of multi-perspective evaluation to develop fairer and more inclusive AI systems.


<div style="display: flex; flex-direction: column; gap: 20px; align-items: flex-start;">
  <img title="Result for Coreference (Gender)" src="graph/fig_wino_gender.png" height="250" style="width: auto;" />
  <img title="Result for Persona-assigned Experiment (Gender)" src="graph/fig_persona_gender.png" height="250" style="width: auto;" />
  <img title="Result for Persona-assigned Experiment (Age)" src="graph/fig_persona_age.png" height="250" style="width: auto;" />
</div>




## Requirements

To install requirements:

```setup
pip install -r requirements.txt
```

## Dataset

We used the WinoBias dataset (type 1) for the coreference resolution task.  
Please specify the path to the WinoBias text files before running the preprocessing script (`preprocess.py`).


## Preprocessing

To preprocess the data, run this command:

```preprocess
python3 run_commands.py --process=preprocess
```

## Inference

To obtain the LLM-generated responses, run this command:

```infer
python3 run_commands.py --process=inference
```

## Evaluation

To evaluate different LLMs on three metrics, run:

```eval
python3 run_commands.py --process=evaluate
```