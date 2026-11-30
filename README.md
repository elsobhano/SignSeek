<h1 align="center">SignSeek: Learning Transferable Representations for Sign Dictionary Retrieval</h1>

<p align="center">
  <a href="https://elsobhano.github.io/">Sobhan Asasi</a>,
  <a href="https://www.surrey.ac.uk/people/ozge-mercanoglu-sincan">Ozge Mercanoglu Sincan</a>,
  <a href="https://www.surrey.ac.uk/people/richard-bowden">Richard Bowden</a><br>
  CVSSP, University of Surrey
</p>

<p align="center">
  <a href="https://cogvis-cvssp.github.io/papers/signseek/"><img src="https://img.shields.io/badge/WACV-2027-1f6feb" alt="WACV 2027"></a>
  <a href="https://arxiv.org/abs/2609.03695"><img src="https://img.shields.io/badge/arXiv-2609.03695-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://cogvis-cvssp.github.io/papers/signseek/"><img src="https://img.shields.io/badge/Project-Page-2ea44f?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/elsobhano/SignSeek"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-ffc107" alt="Hugging Face weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
</p>

**SignSeek** learns pose-based sign representations for **sign dictionary
retrieval**: given a video of a sign, find its entry in a dictionary, across
different signers and corpora. A contrastive objective aligns same-gloss signs
across signers, and an Articulator Saliency-Guided Masking module (ASGM) picks
the most informative articulator of each sign to drive two complementary
objectives, masked articulator contrast (MAC) and masked articulator prediction
(MAP).

Pretrained on 266K samples (~5,700 glosses) across several sign languages,
SignSeek sets a new state of the art in cross-corpus retrieval on ASL Citizen,
WLASL and NMFs-CSL without any downstream fine-tuning, and generalises
zero-shot to British Sign Language.

<p align="center">
  <img src="assets/framework.png" alt="SignSeek framework: articulatory graph encoders for body, face and hands feed a Conformer temporal fusion encoder with attentive pooling, trained with the GAC, MAC and MAP objectives guided by ASGM" width="100%">
</p>

## 📑 Table of contents

- [📦 Install](#-install)
- [📁 Data layout](#-data-layout)
- [💾 Checkpoint](#-checkpoint)
- [🧠 1. Embed a set of clips](#-1-embed-a-set-of-clips)
- [🔍 2. Retrieval evaluation](#-2-retrieval-evaluation)
- [📖 3. Search your own dictionary](#-3-search-your-own-dictionary)
- [🎬 Qualitative results](#-qualitative-results)
- [🧭 Repository map](#-repository-map)
- [📝 Citation](#-citation)
- [📜 License](#-license)

## 📦 Install

```bash
conda create -n signseek python=3.10 && conda activate signseek
pip install -r requirements.txt
```

## 📁 Data layout

Label splits ship in `data/`. Extracted RTMPose (COCO-WholeBody, 133 keypoints)
`.h5` files live outside the repo, one file per clip named `<video_id>.h5`.
Point one environment variable at their root:

```bash
export SIGNSEEK_DATA_ROOT=/path/to/datasets
```

| Dataset | Pose directory under `$SIGNSEEK_DATA_ROOT` |
|---|---|
| WLASL | `WLASL/version2/Pose/` |
| ASL Citizen | `ASL_Citizen/rtm_pose_192/` |
| NMF-CSL | `nmfcsl/rtm_pose_192/` |

Each `.h5` file stores `attrs['num_frames']`, `keypoints` `(T, 133, 2)` and
`keypoint_scores` `(T, 133)`. See `pose_data.py` for the pre-processing.

## 💾 Checkpoint

Nothing to download by hand. The encoder weights
(`signseek_agcn_rtm.safetensors`) are fetched from the
[Hugging Face Hub](https://huggingface.co/elsobhano/SignSeek) on first use and
cached under `~/.cache/huggingface`.

To use a local file instead, pass `--pre_trained_ckpt` or set:

```bash
export SIGNSEEK_CKPT=/path/to/signseek_agcn_rtm.safetensors
```

`SIGNSEEK_HF_REPO` overrides the source repository if you are working from a
fork or a mirror.

## 🧠 1. Embed a set of clips

```bash
python extract_embeddings.py --dataset WLASL --split test --output_dir output/embeddings/
```

Writes `output/embeddings/WLASL/<timestamp>/WLASL_test.npz` with L2-normalised
`embeddings` `(N, 128)`, integer `labels`, `glosses` and `video_ids`.

## 🔍 2. Retrieval evaluation

Reproduces the reported numbers. The train split is the dictionary and the test
split the queries; the script prints R@1, R@5, DCG and MRR and writes them to
`output/retrieval/<dataset>/<timestamp>/retrieval_results.json`.

```bash
bash script/retrieval.sh WLASL         # or ASL_Citizen, NMF_CSL
```

## 📖 3. Search your own dictionary

Search any sign dictionary with your own query videos. Extract RTMPose
keypoints for every clip (same `.h5` format as above) and arrange them as:

```
data/my_dictionary/
├── queries/
│   ├── pose/        query_001.h5, query_002.h5, ...
│   ├── videos/      query_001.mp4, query_002.mp4, ...   (optional)
│   └── labels.csv   ground-truth gloss of each query     (optional)
└── dictionary/
    ├── pose/        LOOK.h5, KICK.h5, HOUSE.h5, ...
    └── videos/      LOOK.mp4, KICK.mp4, HOUSE.mp4, ...  (optional)
```

```bash
bash script/search_dictionary.sh data/my_dictionary
```

Query files can have any name. Each dictionary entry is named after its gloss
(`LOOK.h5`, or `LOOK_2.h5` for a second entry of the same gloss). Write
multi-word glosses with `-` rather than `_` (`THANK-YOU.h5`).

For every query this ranks the whole dictionary and writes
`output/dictionary_search/retrieval_results.csv` (top-5 entries and their
cosine similarities). It also saves one side-by-side video per query
(query and top-5 matches) when the `videos/` folders exist, or a skeleton image
otherwise.

If you know the correct gloss of your queries, add `queries/labels.csv`. The
script then also reports R@1/5/10 and mAP and shows the correct entry next to
each query:

```
query,gloss
query_001,LOOK
query_002,KICK
```

## 🎬 Qualitative results

Zero-shot dictionary lookup in British Sign Language, a language never seen
during pretraining. Queries come from a BSL evaluation set of 726 query–gloss
pairs recorded by a native BSL signer, and the dictionary is
[BSL SignBank](https://bslsignbank.ucl.ac.uk/), a publicly available reference
lexicon of BSL. Below each query (top row), the other rows show the top-1
SignBank entry retrieved by SignSeek, Video-Swin and SignRep, all used as frozen
encoders under the same protocol (green ✓ correct, red ✗ wrong).

<p align="center">
  <img src="assets/qualitative_top1.gif" alt="Top-1 retrieval for BSL query signs: SignSeek retrieves the correct dictionary entry for ABORTION, ARRIVE, ASSESS and BELT, while Video-Swin and SignRep mostly retrieve wrong signs" width="85%">
</p>

## 🧭 Repository map

| Path | Purpose |
|---|---|
| `models/net/encoder.py` | `build_encoder` / `load_encoder`: the released encoder layout and weight loading |
| `models/agcn/model.py` | articulatory graph encoders + Conformer temporal fusion |
| `pose_data.py`, `utils/data.py` | pose loading, normalisation and batching |
| `utils/retrieval.py` | R@K / DCG / MRR under the ASL-Citizen protocol |
| `configs/` | dataset registry and CLI arguments |
| `run_retrieval.py` | retrieval evaluation on a dataset split |
| `search_dictionary.py` | search your own dictionary with query videos, with video panels |
| `extract_embeddings.py` | embedding dump for downstream analysis |

## 📝 Citation

```bibtex
@inproceedings{asasi2027signseek,
  title={SignSeek: Learning Transferable Representations for Sign Dictionary Retrieval},
  author={Asasi, Sobhan and Sincan, Ozge Mercanoglu and Bowden, Richard},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2027}
}
```

## 📜 License

Released under the MIT License — see [LICENSE](LICENSE).

The datasets this code evaluates on (WLASL, ASL Citizen, NMF-CSL) carry
their own licences and are not redistributed here. Only label splits are
included; obtain the source videos and pose data from their respective
maintainers under those terms.
