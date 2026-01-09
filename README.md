# A Comparison of Different Tokenization Methods for the Georgian Language 
ICNLSP 2024; available in the [ACL Anthology](https://aclanthology.org/2024.icnlsp-1.22/).

## Abstract
While the impact of tokenization on language modeling is well-researched in richly resourced languages, fewer studies on this topic exist for challenging low-resource languages.
In this work, we present the first systematic evaluation of tokenization methods for Georgian, a low-resource language with high morphological complexity.
We compare standard subword tokenizers, such as WordPiece, Byte Pair Encoding, SentencePiece with Unigram, and a recently proposed token-free approach. 
We also investigate the multilingual BERT tokenizer (mBERT), which includes Georgian.
In addition to these different classes of tokenization algorithms we also evaluate the impact of different vocabulary sizes, a key parameter for subword tokenizers.
We evaluate the performance of all tokenizers on masked language modeling and on four downstream tasks: part-of-speech tagging, named entity recognition, toxicity detection, and sentiment analysis.
We observe that larger vocabulary sizes for subword tokenizers generally lead to better performance across most tasks, with a notable exception in the toxicity detection task, where finer subword granularity is more effective. For the remaining tasks, pre-training tokenizers on Georgian text consistently yield better results compared to mBERT. 
Additionally, the token-free method is consistently outperformed by all other tokenizers.
Taken together, our comprehensive evaluation of tokenizers will be highly valuable in making informed tokenization choices in future language model developments for Georgian.

## Installation

### Step 1: Clone the Repository
First, clone this repository to your local machine:

```bash
git clone https://github.com/bmikaberidze/tokenizers-for-georgian.git
cd tokenizers-for-georgian
```

### Step 2: Set Up the Environment

#### Using Pip
To install the required packages with pip, use the following requirements file:

```bash
pip install -r requirements/nlpka.pip.require.txt
```

#### Using Conda
To set up the environment with Conda, use the provided environment file:

```bash
conda env create -f requirements/nlpka.conda.env.yml
```

#### Using Docker

- For a Docker image with GPU support (CUDA 11.7 and cuDNN 8)
Build the GPU-enabled Docker image with this Dockerfile:

```bash
docker build -f dockerfiles/nlpka-pytorch-cuda11.7-cudnn8.dockerfile -t nlpka-gpu-image .
```

- For a Docker image without GPU support
Build the Docker image from the following Dockerfile:

```bash
docker build -f dockerfiles/nlpka.dockerfile -t nlpka-image .
```


## Usage

This project provides various scripts for training tokenizers, preprocessing data, and training or fine-tuning language models on specific tasks. Below are examples of how to use each of these functionalities.

### General Information about Configurations

Configuration files are located in the `configs/storage` directory under appropriate folders (e.g., `dataset`, `language_model`, `tokenizer`). Each following script is configured to automatically search for its relevant configuration file in these directories, so you only need to specify the config name.

You can customize any configuration file to fit your specific needs.

### 1. Training a Tokenizer Model

To train a tokenizer, run the script with the specified configuration name:

```bash
python -m nlpka.tokenizers.scripts.train <config_name>
```

**Possible config names:**
- `byte_level_bpe`
- `workpiece`
- `native_sentpiece`

**Example:**
```bash
python -m nlpka.tokenizers.scripts.train byte_level_bpe
```

### 2. Preprocess and Tokenize Corpus

To preprocess and tokenize a corpus, use the following command:

```bash
python -m nlpka.datasets.scripts.run_preproc preprocess
```

This will apply the preprocessing steps defined in the configuration `preprocess`.

### 3. Pre-Train, Fine-Tune, and Evaluate BERT

To pre-train, fine-tune, or evaluate a BERT on downstream tasks, specify the configuration name in the following script:

```bash
python -m nlpka.models.scripts.run <config_name>
```

**Available Config Names for Different Tasks:**

- **Pre-Training:**
  - `bert/train/mlm` – Masked Language Modeling

- **Fine-Tuning:**
  - `bert/finetune/mlm` – Masked Language Modeling
  - `bert/finetune/ner` – Named Entity Recognition
  - `bert/finetune/ud_upos` – Part-of-Speech Tagging (Universal Dependencies UPOS)
  - `bert/finetune/ud_xpos` – Part-of-Speech Tagging (Universal Dependencies XPOS)
  - `bert/finetune/toxd` – Toxicity Detection
  - `bert/finetune/sa_gss` – Sentiment Analysis

- **Evaluation:**
  - `bert/eval/all` – Evaluate model on all available downstream tasks

**Example for Fine-Tuning on NER:**
```bash
python -m nlpka.models.scripts.run bert/finetune/ner
```

This setup allows flexibility for various tasks with minimal adjustments to the configurations. Modify and customize config files as necessary for your experiments.

## Authors

**Beso Mikaberidze**, MICM Georgia, <beso.mikaberidze@gmail.com>  
**Teimuraz Saghinadze**, MICM Georgia  
**Guram Mikaberidze**, UWYO USA  
**Raphael Kalandadze**, MICM Georgia  
**Konstantine Pkhakadze**, GTU Georgia  
**Josef van Genabith**, DFKI Germany  
**Simon Ostermann**, DFKI Germany  
**Lonneke van der Plas**, IDIAP Switzerland  
**Philipp Müller**, DFKI Germany, <philipp.mueller@dfki.de>  

## Acknowledgements
This research was partially supported by the European Union under Horizon Europe project [**GAIN**](https://www.gain-twinning.eu/) (GA \#101078950) and **DisAI** - Improving scientific excellence and creativity in combating disinformation with artificial intelligence and language technologies (GA \#101079164), as well as the BMBF-funded project **TRAILS** (01IW24005).

## License
This project is licensed under the **Non-Commercial Open Source License**.

You may use, modify, and distribute this code for non-commercial purposes only. Any commercial use, redistribution, or sublicensing requires explicit permission from the author.

**Disclaimer**: This software is provided "as-is" without any warranties. Use at your own risk.

## Warning

Please note that this repository does not include all the datasets and tokenizers we used in our work. As a result, some scripts may not run directly and may require adjustments.

If you encounter any configuration issues or incompatibilities, please do not hesitate to contact us at [beso.mikaberidze@gmail.com](mailto:beso.mikaberidze@gmail.com).
