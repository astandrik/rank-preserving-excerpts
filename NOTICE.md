# Attribution, rights and AI assistance

[Anton Standrik](https://orcid.org/0009-0004-3091-4951) · 2026

## Scope of the software license

The [MIT license](LICENSE) applies to the original source code and instructions for operating and verifying this software. The article, its LaTeX text, figures and numerical results are outside that software license. The author retains rights in the original manuscript and original measurement materials. The [preprint](https://doi.org/10.83249/xhmg-v712) is hosted by alphaXiv under its non-exclusive terms. No additional Creative Commons license is granted for the paper or the authors' original measurements.

Third-party works and any portions subject to their terms retain their original rights, attribution and applicable share-alike requirements. The package distributes numerical outputs, including positional IDs, totals, selected coordinates, score tables and timings. Raw documents, images, individual question texts, answer strings, predicted texts, token vectors and neural checkpoints are excluded. The full workflows retrieve the public datasets and model assets from their original sources. Please review their terms before reuse.

## Sources

- [SciFact](https://github.com/allenai/scifact) by Wadden et al. supplies the evidence labels. The releases of token matrices by robro612 for [AnswerAI](https://huggingface.co/datasets/robro612/scifact_answerai_colbert_small), [ColBERTv2](https://huggingface.co/datasets/robro612/scifact_colbertv2) and [BGE](https://huggingface.co/datasets/robro612/scifact_bge_small_colbert_contrastive) specify [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We computed selections and coverage from those inputs.
- [ViDoRe V3 Computer Science](https://huggingface.co/datasets/vidore/vidore_v3_computer_science) by the ViDoRe team uses [OpenStax](https://openstax.org/) textbooks. The annotations and the two source textbooks identify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We mapped annotation coordinates to the encoder grid and plotted numerical scores. Page vectors come from WenxingZhu's [ColQwen2 release](https://huggingface.co/datasets/WenxingZhu/vidore_v3_computer_science_embedding). An auxiliary experiment uses the [InfoVQA vectors](https://huggingface.co/datasets/WenxingZhu/infovqa_colqwen2_embeddings).
- [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar et al. supplies development questions and reference answers. We evaluated extracted answer spans, costs and ranks. The sources of the [LightOn retriever](https://huggingface.co/lightonai/answerai-colbert-small-v1-onnx) and [Xenova reader](https://huggingface.co/Xenova/distilbert-base-cased-distilled-squad) are pinned in the manifests. The paper lists the related scholarly references.

## Research process

Anton Standrik initiated and directed this work. GPT-6 in Codex helped formulate the problem, searched the literature, developed algorithms and proofs, wrote and ran the experiments and contributed analysis, figures and writing. GPT-6.3 Astra (max) in OpenResearch supplied AI reviews, literature leads, counterexamples and ideas for the sharp k minus 1 result, the AND-OR construction and the numerical completion checks. The review rounds shared context. There is no claim of external human peer review, independent model reruns by the reviewer or Lean certification.

The supplied experimental protocols record their original scope and timing. They are local records of design decisions, with explicit later controls. They do not constitute external preregistration.
