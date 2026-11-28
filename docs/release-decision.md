# Release decision

Retain the TF-IDF baseline for a queue capped at 100 human reviews. Reopen the
comparison on a fresh, article-disjoint review population if the budget changes
or if a new model improves the lower bound by at least two labeled positives per
100 reviews at the same latency limit.

## Observed results

The experiment trained both models on 38,836 comments from 2,531 articles.
The later holdout covers September 1 through November 11, 2017 and contains
14,541 comments from 887 articles, of which 1,204 reach the toxicity rating
threshold. The development split contains 9,217 comments across 691 separate
articles. Sampling, boundary exclusions and deduplication follow the
[frozen protocol](protocol.md).

At capacity 100, the baseline caught 96 labeled positives and Tiny BERT caught
97. The paired interval for the one-positive difference was [−4, +8].
The interval is conditional on the fitted models and this population. In each
replicate a sampled article contributes all its rows. The same article sample
is used for both rankings. The paired interval includes shifts in the rank
cutoff as that sample changes.

The baseline selected 62 comments of at most 20 words and 28 of 21–80 words.
Tiny BERT selected 54 and 40, respectively. Of the 1,939 comments with ratings
from 0.25 to below 0.75, the baseline selected 35 and Tiny BERT selected 28.
Each selected two below the binary label threshold in that rating band.
The JSON report includes false positives, missed positives, and denominators
for all declared slices.

## Operating tradeoff

On a four-thread Apple Silicon CPU, the p50 and p95 for warmed TF-IDF batches of
32 were 1.00 and 1.31 milliseconds. Tiny BERT measured 5.98 and 6.36 milliseconds.
These measurements include text preprocessing and prediction. That is about 4.8
times the p95 batch compute time for Tiny BERT in this replay. Machine pricing,
deployment overhead, cold starts, and reviewer time need separate measurements.

## Deployment and rollback

A later shadow test would version both scorers, send the same incoming comments
to both, cap both queues at 100, and keep human decisions as the reference.
Use documented audit sampling to label queue disagreements and items ranked
below both cutoffs. Monitor queue coverage, scoring latency and label-based
quality while the candidate runs alongside the baseline. Route all scoring back
to the saved baseline if candidate p95 exceeds 200 ms per 32 or if the reviewed
sample fails the predeclared quality guardrail.

This benchmark is an offline historical replay. Today’s review streams and real
moderation decisions need representative labels, context and separate evaluation.
