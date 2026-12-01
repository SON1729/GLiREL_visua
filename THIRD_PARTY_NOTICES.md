# Attribution

GLiREL: Jack Boylan, Chris Hokamp, Demian Gholipour Ghalandari. *GLiREL — Generalist Model for Zero-Shot Relation Extraction*, 2025, arXiv:2501.03172. https://arxiv.org/abs/2501.03172

Source: https://github.com/jackboyla/GLiREL, commit `1f485a268c2144cdc0221bcf0b24152f93c0a155`. `vendor/glirel` is an unmodified copy of the Python source. Upstream README states **CC BY-NC-SA 4.0**, while upstream pyproject metadata states **Apache-2.0**. Both upstream files are retained in `vendor/`. Treat this demonstration as noncommercial research under the README notice pending clarification from the authors.

Model: https://huggingface.co/jackboyla/glirel-large-v0, revision `40a523e12a8432d6da364cf2a195a28755ff04d3`. Model card retained in `models/glirel/README.md`.

Encoder architecture/tokenizer: Microsoft DeBERTa-v3-large, https://huggingface.co/microsoft/deberta-v3-large, revision `64a8c8eab3e352a784c658aef62be1662607476f`. No separate base encoder weights are redistributed; fine-tuned encoder is contained in the GLiREL checkpoint.

Inter by Rasmus Andersson and contributors; SIL Open Font License, retained at `assets/fonts/Inter-LICENSE.txt`.

JetBrains Mono by JetBrains and contributors; SIL Open Font License, retained at `assets/fonts/JetBrainsMono-OFL.txt`.
