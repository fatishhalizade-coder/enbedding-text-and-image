# References & prior art

This library reimplements well-known ideas for educational and research use.
It does **not** copy proprietary weights or non-open source code.

## Papers

1. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017  
   https://arxiv.org/abs/1706.03762
2. Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (BPE), ACL 2016  
   https://arxiv.org/abs/1508.07909
3. Reimers & Gurevych, *Sentence-BERT*, EMNLP 2019  
   https://arxiv.org/abs/1908.10084
4. Dosovitskiy et al., *An Image is Worth 16×16 Words* (ViT), ICLR 2021  
   https://arxiv.org/abs/2010.11929
5. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021  
   https://arxiv.org/abs/2103.00020

## Open-source projects studied

| Project | Role in our design |
|---------|--------------------|
| [huggingface/sentence-transformers](https://github.com/huggingface/sentence-transformers) | Mean pooling + L2-normalized sentence vectors |
| [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | BPE / byte-level tokenization concepts |
| [huggingface/transformers ViT](https://github.com/huggingface/transformers/blob/main/src/transformers/models/vit/modeling_vit.py) | Patch embed via Conv2d, CLS + pos, Pre-LN blocks |
| [HarryChen1995/Vision-Encoder](https://github.com/HarryChen1995/Vision-Encoder) | Clean from-scratch ViT / CLIP structure |
| [QwenLM/Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding) | Modern embedding-model packaging patterns |
| [SeanLee97/AnglE](https://github.com/SeanLee97/AnglE) | Contrastive / angle-optimized text embedding training ideas |

## Design choices in this repo

* **Two separate networks** — text and image never share parameters.
* **From-scratch PyTorch** — no hard dependency on `transformers` / `timm` at runtime.
* **Trainable BPE tokenizer** — works for Persian and other Unicode scripts via byte-level encoding.
* **ViT image encoder** — patchify → Transformer → CLS projection → L2 norm.
* **MIT license** — safe for public GitHub release.
