# Sharp Probe Bounds for Rank-Preserving Excerpts in Multi-Vector Search

**[Anton Standrik](https://orcid.org/0009-0004-3091-4951)** · [Preprint](https://doi.org/10.83249/xhmg-v712) · [Software and data](https://doi.org/10.5281/zenodo.25442718) · [Version 1.0.0](https://github.com/astandrik/rank-preserving-excerpts/releases/tag/v1.0.0)

This repository contains the [standalone solver](qa/certify.py), individual numerical observations, independent verification programs and [manuscript sources](paper/src/article.tex). Given an already ranked list and a menu of excerpts, the solver certifies the shortest total presentation retaining the original order or answers a budget query.

The [paper](paper/src/article.pdf) distinguishes frozen-vector crops from re-encoded excerpts. The timing results concern local rescoring and selection after retrieval. Preserving a rank alone cannot guarantee that an excerpt contains the answer.

[MIT](LICENSE) covers the original code and its instructions. [Attribution, data terms and AI contributions](NOTICE.md) are provided separately. The accompanying numerical tables, figures and paper retain their own terms.

## Start with the no-download audit

Use an extracted copy and Python 3.12. Do not use Python's optimization flag. No pip installation is required for the default command.

    python3.12 -IB reproduce.py

This verifies SHA-256 checksums and replays all 96 numerical score tables through the optimizer and an independent lower-bound checker. It verifies the 192 returned certificates for exact optima and cap decisions, checks the aggregate reader, evidence and timing tables, and repeats synthetic and numerical-domain tests in temporary storage. Expect about a minute on a laptop. The final line is OFFLINE VERIFICATION PASSED. The audit verifies the stored measurements and computations conditional on their input tables. It does not rerun neural inference or verify elapsed wall time.

## Use the solver

The portable implementation in qa/certify.py has no library dependencies. It accepts the original ordered list, all candidate prices, the outside score and ID, and a callback returning integer scores for requested options. Option 0 is the original document. The callback receives a sequence of (zero-based document position, option index) pairs. It is allowed to batch, provided its scoring contract stays fixed. Scores must be comparable across documents. Smaller IDs win score ties. Revealing a score incurs one probe. The cheapest full solution is certified by the equality of the optimistic and available costs.

    python3.12 -IB qa/certify.py
    python3.12 -IB qa/verify_api.py

An example using the three-document instance from the paper follows. Run from this directory in a normal Python interpreter.

    from qa.certify import Menu, certify, verify
    menus = [Menu(1, 6, (6, 2, 3)), Menu(0, 4, (6, 1, 3)), Menu(2, 2, (6, 1))]
    example = [[6, 6, 2], [4, 3, 4], [2, 6]]
    def request(batch):
        return [example[i][j] for i, j in batch]
    result = certify(menus, next_score=0, next_id=9, query=request)
    assert verify(menus, 0, 9, result)
    assert result.lower == result.upper == 9
    assert result.witness == (1, 1, 0)
    decision = certify(menus, 0, 9, request, budget=8)
    assert decision.status == "over"
    assert verify(menus, 0, 9, decision, budget=8)

The verifier certifies the decision assuming the stated measurements are truthful. It cannot authenticate measurements. Do not compress observed scores to consecutive ranks. For real-valued completions consult the numerical section of the paper. When the algorithm needs only a yes/no budget decision, the returned feasible witness can be longer than the optimum. The algorithm has no parameters for answering a user query, building an ANN index or embedding documents. A caller provides these application-specific pieces.

## Rebuild from public inputs

Use a new extraction for each run because new numeric outputs replace the saved tables. Run the checksum audit before those changes. The full workflows need internet access for public downloads, local disk space (allow several GB), curl and numerical dependencies. The frozen experiments use a C++20 compiler, default c++ or the executable in CXX. The recorded system was an Apple M5 Max with 36 GiB, macOS, Python 3.12, Apple Clang 17 and CPU ONNX Runtime. The reader and retriever use four intra-op threads and no GPU. No secrets, credentials, server or weights are distributed. The manifests are pinned. Only public model graphs and numeric tables are loaded, without model repository Python code.

    python3.12 -m venv .venv
    .venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
    .venv/bin/python -IB reproduce.py frozen
    .venv/bin/python -IB reproduce.py qa

The two modes are independent. The frozen mode replays the human evidence experiments, including control collections and supplementary computations. The qa mode evaluates the 576 reader questions, complete rescoring tables, synthetic tests, timings, and independent audits. It takes much longer, on the order of an hour on the reference machine. An uninterrupted run is the cleanest reproducibility check. No downloads are needed for the reader summaries if the required inputs have been cached by that run. Cross-machine floating-point scores, tie behavior, model outputs and runtime may differ. A numerical assertion failure should be investigated, never silently accepted or treated as a favorable result. Timings are hardware-specific. The algorithm checks score availability rather than relying on approximate digits.

To rebuild the PDF, install Tectonic 0.17 or a compatible release. The compiler may fetch TeX packages. The script uses a local cache in tmp/tex-cache.

    .venv/bin/python -IB reproduce.py paper

A direct TeX build can reuse the included figures.

    cd paper/src
    tectonic --untrusted article.tex

## Map from results to evidence

| Question | Script | Recorded tables |
|---|---|---|
| Minimum sufficient disclosure | qa/certificates.py and qa/audit_independent.py | results/qa/oracle-input.json, holdout-oracle.json, certificates.json, holdout-cert.json |
| Ties, finite domains and known equalities | qa/cert_test.py, ratios.py, numeric.py, equalities.py | results/qa/certificate-tests.json, ratio-tests.json, numeric.json, equalities.json |
| Weighted fees and budget prefixes | qa/priced.py, evaluation.py | results/qa/priced-*.json, audit-*.json, trace-*.json |
| Frozen intervals and rectangles | checks/crops.cpp, intervals.cpp, review_spans.py | results/*-crops.csv, *-curves.csv, *-proof-coverage.csv |
| Evidence and presentation controls | checks/policies.cpp, analyze.py, visual_metrics.py | results/comparison.json, visual-metrics.json, ablate-*.json |
| Reader comparison | qa/optimize.py, controls.py, reader.py, statistics_qa.py | results/qa/reader.csv, additional.csv, effect.json |
| Re-encoding sensitivity and source-only answers | qa/reencode.py, reviewer_checks.py | results/qa/context.csv, decompose.csv, review-outcomes.json, set-size.csv |
| Direct timings | qa/holdout.py, last_selector.py, bench_reader.py | results/qa/holdout-time.json, oracle-speed.json, last-speed.json, reader-time.json, reader-speed.json |

The two score tables use arrays of records. Each record has a question index, the outside key (integer score, negative ID), and ordered rows. A row is [ID, options]. Its first option is free to observe. Each option is [integer score, reader cost, left unit, right unit], endpoints inclusive. The serial score scale is 2^48. The table order within a question is the original top ten. The reader and cost outcomes are at question level. For the second rescoring table the full batch comparator uses padding. Reference proper scores use singleton encoding. Original retrieval and reader inference can use batches. The second timed sample uses distinct questions from the same set of 48 articles. Neither sample is an independent collection of sources.

## Interpretation and provenance

The eligibility tables count only evidence that was visible before shortening and retrieved in the original top ten. The text and page criteria differ. A complete visible rationale is a diagnostic about presentation. It need not coincide with what the reader can infer from context. The exact ordinal guarantee applies to the chosen scoring contract and a fixed snapshot. The experiment under a 60% cap measures cost in actual reader content pieces. Repeated query overhead is counted separately. The default unknown-score model is deliberately conservative about side information.

The original SciFact labels come from AllenAI. The precomputed text embeddings come from the public robro612 releases on Hugging Face. The ViDoRe V3 Computer Science annotations (CC BY 4.0) refer to OpenStax textbooks. Their coordinates are transformed to the encoder grid. The page embeddings are from WenxingZhu. A supplementary InfoVQA check uses the corresponding public embedding release. SQuAD 1.1 development data are by Rajpurkar et al. Source links and attribution are in the paper, pinned model revisions and file digests in qa/models.json, qa/fetch.py, checks/fetch_*.py, checks/replicas.json, checks/vidore.json and checks/scialign.py. Original images, questions, reference answers, predictions, checkpoints and private reviews are excluded from this package. Their availability and terms are determined by the original providers.
