# Controls after observing the first protected-prefix results

These checks are exploratory. Match the cost of the "first whole, then one best unit in ranks 2 to 5" method per query (not only in aggregate). Use three alternatives:

1. Leave as many leading documents whole as possible, jointly optimizing a rank-preserving suffix. This is a rank-preserving comparison at a weakly smaller per-query cost. The selection is based on costs and order, no evidence labels.
2. Return the longest affordable whole-document prefix and nothing else, maintaining the order of just this prefix. It does not carry a ten-document output and represents an alternative when that goal is unnecessary.
3. In addition to the whole first document, substitute first or longest non-title unit for the best unit in ranks 2 to 5. Compare lengths as observed. For pages use the centered window as an alternative.

The tie controls and gold-constrained results use labels and are never policy candidates. Report aggregate rates, query-clustered paired differences (descriptive only), per-query sample sizes and the common measured pairs for text. Do not treat translated queries, different model runs, or the ten documents within a query as independent trials.
