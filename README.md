# Syntactic Attention Probing across Divergent Typologies

## 1. Overview

This repository contains the code and sample datasets associated with the following study:

**Probing Syntactic Attention across Divergent Typologies: A Comparative Study of English and Korean Causal LLMs**

This study investigates how causal large language models (LLMs) allocate attention to syntactic dependencies across English and Korean using Universal Dependencies (UD) treebanks.

The analytical framework includes:

- Extraction of dependency-specific attention weights.
- Subword-to-word attention aggregation.
- Computation of attention-to-target scores and attention entropy.
- Layer–head-level analysis across languages and model architectures.


## 2. Repository Structure

```text
syntactic-attention-probing/
├── Code/       # Attention extraction and analysis scripts
├── Data/       # Sample datasets
├── Results/    # Generated results (created locally)
└── README.md
```

The analysis scripts are organised by model and language:

| Model | Language | Extraction | Analysis |
|---|---|---|---|
| GPT-2 | English | `GPT2EngRun.py` | `GPT2EngResult.py` |
| KoGPT-2 | Korean | `GPT2KorRun.py` | `GPT2KorResult.py` |
| LLaMA | English | `LLaMA1EngRun.py` | `LLaMA1EngResult.py` |
| LLaMA | Korean | `LLaMA1KorRun.py` | `LLaMA1KorResult.py` |
| GPT-OSS | English | `GPTOSSEngRun.py` | `GPTOSSEngResult.py` |
| GPT-OSS | Korean | `GPTOSSKorRun.py` | `GPTOSSKorResult.py` |

- `*Run.py`: Extracts attention weights and computes attention entropy.
- `*Result.py`: Generates dependency-specific layer–head summary statistics.


## 3. Data

The datasets are derived from the following [Universal Dependencies](https://universaldependencies.org/) treebanks:

| Language | Treebank | Source |
|---|---|---|
| English | EWT | [UD_English-EWT](https://github.com/UniversalDependencies/UD_English-EWT) |
| English | GUM | [UD_English-GUM](https://github.com/UniversalDependencies/UD_English-GUM) |
| Korean | GSD | [UD_Korean-GSD](https://github.com/UniversalDependencies/UD_Korean-GSD) |
| Korean | Kaist | [UD_Korean-Kaist](https://github.com/UniversalDependencies/UD_Korean-Kaist) |

### Full Datasets

Due to file size constraints, the following full experimental datasets are not included in this repository:

- `en_ewt_gum-ud.tsv`
- `en_ewt-ud.tsv`
- `ko_gsd_kaist-ud.tsv`
- `ko_gsd-ud.tsv`

The original treebanks can be downloaded from the [official UD download page](https://universaldependencies.org/download.html). Users should convert the CoNLL-U files into the TSV format illustrated by the provided sample datasets and place them in the `Data/` directory.

For reproducibility, the same UD release and preprocessing procedures as those used in the original experiments should be applied.

### Sample Datasets

The following sample datasets are provided for testing and demonstration:

- `Data/en_ewt-ud_s.tsv`
- `Data/ko_gsd-ud_s.tsv`

These samples illustrate the expected input format but are not intended to reproduce the full experimental results.

All original datasets remain subject to their respective UD licences.


## 4. Installation and Usage

### Installation

Clone the repository:

```bash
git clone https://github.com/seongmin-mun/syntactic-attention-probing.git
cd syntactic-attention-probing
```

Install the main Python dependencies:

```bash
pip install torch transformers accelerate pandas numpy sentencepiece bertviz
```

Additional model-specific dependencies and a compatible GPU environment may be required for larger models.

### Usage

Create the output directory and navigate to the code directory:

```bash
mkdir -p Results
cd Code
```

Run the attention extraction script followed by its corresponding analysis script.

For example, to analyse English GPT-2:

```bash
python GPT2EngRun.py
python GPT2EngResult.py
```

To analyse Korean KoGPT-2:

```bash
python GPT2KorRun.py
python GPT2KorResult.py
```

The same procedure applies to the LLaMA and GPT-OSS scripts.

To use the sample datasets, modify the input path in the corresponding extraction script and update the input path in the analysis script accordingly.

All generated attention measurements and summary statistics are saved in the `Results/` directory.


## 5. Citation and Acknowledgements

If you use or adapt the code or analytical framework provided in this repository, please cite the associated article once it is published.

### Citation

```bibtex
@article{mun_syntactic_attention,
    author  = {Mun, Seongmin and Oh, Dong-Suk and Shin, Gyu-Ho},
    title   = {Probing Syntactic Attention across Divergent Typologies:
               A Comparative Study of English and Korean Causal LLMs},
    journal = {[Journal Name]},
    year    = {[Year]},
    doi     = {[DOI]}
}
```

### Suggested Acknowledgement

> The computational analysis in this study uses the syntactic
> attention probing framework and associated source code
> developed by Mun et al. ([Year]).

The publication details and repository DOI will be updated upon publication and archival.

We acknowledge the Universal Dependencies contributors and the developers of the pretrained language models used in this research.
