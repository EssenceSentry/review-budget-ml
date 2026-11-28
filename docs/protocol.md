# Frozen benchmark protocol

The decision is whether to replace a TF–IDF logistic regression with a
fine-tuned two-layer BERT in a queue where a person reads 100 comments.
The target is a comment with a Civil Comments toxicity rating of at least 0.5.
Both systems only prioritize review.

## Population and split

Use the [Civil Comments Jigsaw training table](https://huggingface.co/datasets/shuttie/jigsaw-unintended-bias/tree/9beb047ad342ac2c3ac209d2d74e0b7c833fe294/data),
an archived copy of the competition CSV with comment dates and article IDs.
The gzip SHA-256 is `82d217ec5c09cf25703fec20726e40def415367f37a8ea097976dacbd6a11260`.
The source dataset is CC0. The population is historical English-language news
comments in the sampled article groups.

- Train before 2017-07-01 UTC. Development covers July and August 2017.
  The holdout starts on 2017-09-01 UTC.
- Include articles whose first eight SHA-256 hex digits as an integer are
  divisible by 25. Drop an included article if its rows cross a date boundary.
- Drop rows missing an article ID or text. Remove exact text duplicates after
  case folding and whitespace normalization, keeping the first by date and ID.
- Fit both models on the same training examples. Score development for a
  diagnostic only. Fit one configuration for each model and open the holdout
  once for the release decision.

## Models and audit

The baseline is word unigram and bigram TF–IDF (minimum document frequency
2, up to 60,000 features) with logistic regression (C=1). The candidate uses
[Google's two-layer uncased BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f).
Fine-tune all parameters for two epochs on a maximum of 96 tokens. Use AdamW
with batch size 64, learning rate 0.0002, class weights 1 and 3, and seed 2718.

The primary metric is additional positives in the candidate's first 100
reviews relative to the baseline. Break score ties by comment ID. Report
secondary capacities of 25 and 250 and false positives and missed positives
by comment length and annotation agreement. Estimate a paired 95% percentile
interval with 1,000 article-cluster bootstrap replicates at capacity 100.
Timing includes tokenization or vectorization, plus prediction. Measure p50
and p95 milliseconds per warmed 32-comment CPU batch, with a fixed number of
threads. Exclude model startup, I/O and queue sorting.

## Release rule

Promote the candidate to an offline replay if the lower endpoint of its 95%
paired interval is at least two more positive comments per 100 reviews and
CPU p95 is at most 200 ms per 32 comments. Otherwise retain TF–IDF as the
benchmark recommendation. A future shadow release would use the actual review
stream, a capacity-matched baseline and a rollback to the baseline on a
quality or latency breach. Human review stays in the loop.
