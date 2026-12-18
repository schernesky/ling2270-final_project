# Representing adhyāsa through contrastive LLM hidden state analysis

An investigation of linguistic representations of sublation, Śaṅkara's method of the process of removing adhyāsa (superimposition), through geometric analysis of Large Language Model hidden states.

## Description

Sublative revision is represented by linguistic modification along four axes:

| Axis | States |
| --- | --- |
| DN | dual, nondual |
| SV | existence, perception, observer |
| OAM | objective, apparent, manifest |
| ONP | symbolic, meta, qualified, qualified-meta |

32,640 sentence pairs representing 18 distinct operations along these four axes are inputted to a decoder, and hidden states at the end of each sentence are extracted. Operation vectors are computed by the normalized difference between the two hidden state vectors; geometric analysis is conducted by spectral graph theory.

## Getting Started

### Dependencies

* See `requirements.txt`

### Installing

* All raw data needed for running the code is in /data/ in GitHub.
* Model: Qwen2.5-1.5B (available for free on HF)

### Executing program

* Scripts in order of execution: `data.py` -> `decoder.py` -> `analysis.ipynb` -> `spectral_analysis.py`.

## Authors

Sascha Chernesky, sascha.chernesky@yale.edu.
https://github.com/schernesky.

## Acknowledgments

Thank you to Tom McCoy and Miranda Zhu for their help and advice for this project.