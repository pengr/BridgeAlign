# BridgeAlign

Official codebase for **BridgeAlign: Bridging Preference Alignment for Humanities and Social Sciences** (AAAI 2027).

> **Paper:** [arXiv:2607.27366](https://arxiv.org/abs/2607.27366)

BridgeAlign is a three-stage synthetic preference-alignment pipeline tailored for open-ended humanities and social sciences (HSS) disciplines. Shared seed-curation and instruction/text inversion utilities (Phases 1–2) build upon our prior repository [HSS-Synth](https://github.com/pengr/HSS-Synth) (ACL 2026 Findings), extended here with rubric-guided **controlled quality degradation** (`code/simplify_round/`), preference-pair construction (`code/postprocess_data/`), and DPO-based preference optimization (`code/alignment/DPO/`).

> **Scope note:** This repository releases **code and prompt templates** only (it does not include the 210k synthetic preference dataset, trained model weights, or private human-evaluation annotations). Update placeholder paths (`/path/to/...`) in the launch scripts before running.

## Pipeline Overview

1. **Seed Curation (`code/datatrove/`, `preprocess_data/`, `domain_filtering/`, `quality_filtering/`, `refine_text/`)**: Filter and deduplicate web documents, classify 14 HSS domains, score against the 12 expert-crafted HSS quality rubrics, and refine selected seed texts with refinement judging.
2. **Preference Alignment Data Synthesis (`code/reverse_instruct/`, `reverse_text/`, `simplify_round/`)**: Generate persona-based inverted instructions and responses, filter via Q&A consistency checks, and apply controlled quality degradation along the four human-touch dimensions (`prompts/en_simplify_round1_v13.txt`) to construct near-boundary transitional documents.
3. **Preference Optimization (`code/postprocess_data/`, `code/alignment/DPO/`)**: Pack preference tuples (`scripts/postprocess_data/v3/prepare_training_data_alignment_all.sh`) and run DPO training via Hugging Face TRL (`code/alignment/DPO/Trainer.py`, `Trainer_no_think.py`).

## Repository Structure

```text
BridgeAlign/
├── code/
│   ├── datatrove/          # Heuristic filtering & MinHash deduplication
│   ├── preprocess_data/    # Sampling and tokenization
│   ├── domain_filtering/   # 14-domain HSS classification & filtering
│   ├── quality_filtering/  # Rubric-based quality scoring & threshold filtering
│   ├── refine_text/        # Seed text refinement & verification
│   ├── reverse_instruct/   # Persona-based instruction inversion & Q&A consistency
│   ├── reverse_text/       # Inverted response generation
│   ├── simplify_round/     # Controlled quality degradation (transitional docs)
│   ├── postprocess_data/   # Extraction, deduplication & preference-pair packing
│   ├── alignment/DPO/      # TRL DPO training scripts & DeepSpeed configs
│   ├── evaluation/         # Log-likelihood evaluation helpers
│   └── baseline/syn_data/  # MagpieLM & SynthQuestion data preparation helpers
├── prompts/                # English prompt templates for each pipeline stage
├── scripts/                # Example shell launch scripts (replace /path/to/...)
├── LICENSE                 # Apache License 2.0
└── README.md
```

## Quick Start

Edit `/path/to/...` placeholders inside each script under `scripts/` for your cluster environment, then run the stages sequentially:

```bash
# Phase 1: Seed curation
bash scripts/domain_filtering/v3/domain_annotated.sh
bash scripts/domain_filtering/v3/domain_filtering.sh
bash scripts/quality_filtering/v3/quality_annotate.sh
bash scripts/quality_filtering/v3/quality_filtering_seed.sh
bash scripts/refine_text/v3/refine_text.sh
bash scripts/judge_filter/v3/judge_text_refinement.sh

# Phase 2: Inversion, Q&A consistency & controlled quality degradation
bash scripts/reverse_instruct/v3/reverse_instruct_best.sh
bash scripts/reverse_text/v3/reverse_text_best_v2.sh
bash scripts/judge_filter/v3/judge_QA_consistency.sh
bash scripts/simplify_round/v3/simplify_round1.sh
bash scripts/simplify_round/v3/quality_annotate_round1.sh

# Phase 3: Preference-data packing & DPO alignment
bash scripts/postprocess_data/v3/prepare_training_data_alignment_all.sh
bash scripts/alignment/DPO/align_dpo_train.sh
```

## License

This codebase is released under the [Apache License 2.0](LICENSE).

## Citation

If you find this repository helpful, please cite:

```bibtex
@inproceedings{peng2027bridgealign,
  title={BridgeAlign: Bridging Preference Alignment for Humanities and Social Sciences},
  author={Ru Peng and Haokai Xu and Xijun Gu and Tianyu Zhao and Zhiting Fan and Yawen Zeng and Yihong Zhuang and Jinyang Zhang and Kexin Yang and Jian Wu and Hao Chen and Junyang Lin and Dayiheng Liu and Junbo Zhao},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027},
  url={https://arxiv.org/abs/2607.27366}
}
```
