# LLM Fine-tuning for Clinical NLP

**Does base model selection matter more than fine-tuning method?**

A controlled three-condition experiment on PubMedQA clinical question answering.  
Full notebook: [`biomistral-7b-qlora-fine-tuning-on-pubmedqa.ipynb`](./biomistral-7b-qlora-fine-tuning-on-pubmedqa.ipynb)  
Author: [Ankur Sharma](https://ankur-portfolio-v2-sandy.vercel.app) · [LinkedIn](https://linkedin.com/in/ankurit) · [GitHub](https://github.com/ankurgenomics)

---

## Results

| Condition | Base Model | Method | Accuracy | Trainable Params |
|---|---|---|---|---|
| 1 | SmolLM2-1.7B (general) | LoRA r-16 | 52% | 0.37% |
| 2 | SmolLM2-1.7B (general) | QLoRA 4-bit NF4 | 58% | 0.37% |
| 3 | BioMistral-7B (biomedical) | QLoRA 4-bit NF4 | **64.67%** | 0.19% |
<img width="1536" height="1024" alt="Fig_Domain_pretraining_vs_fine_tuning" src="https://github.com/user-attachments/assets/15b23a75-2f64-4fb0-9811-7dd7f7ba53b5" />

![Domain Pretraining vs Fine-tuning Method](./images/bar_chart.png)
<img width="1536" height="1024" alt="Figure_summary" src="https://github.com/user-attachments/assets/4d58a03c-23f8-4c68-847f-7cf4c70b2a9a" />

![Architecture and Comparison](./images/architecture.png)

**Key number:** 6.67 percentage points separate the best fine-tuning method on a general model (condition 2) from the same method on a domain-pretrained model (condition 3). The only variable that changed was the base model.

> **Caveat:** Single seed (42), 150 test examples. Directional evidence, not a definitive claim. Seeds 0 and 123 are in progress.

---

## The question this experiment answers

When you have a small clinical dataset and limited compute, where should you spend your optimisation budget — on the fine-tuning method, or on the base model?

This experiment runs the same QLoRA configuration on two different base models: SmolLM2-1.7B trained on general internet text, and BioMistral-7B pretrained on one million PubMed abstracts. The 6.67-point accuracy gap between them, using identical fine-tuning, quantifies what domain pretraining is worth on an 850-example clinical task.

The answer: on a small clinical dataset, the pretraining distribution is the first-order effect. The fine-tuning method is second-order.

---

## Methodology

**Task:** PubMedQA (`pqa_labeled`) — clinical yes/no/maybe question answering from research abstracts.

**Dataset split:**
- 850 training examples (after 85/15 split)
- 150 test examples
- Seed: 42

**Prompt format (Mistral [INST] template):**
```
[INST] Context: {abstract}

Question: {question}
Answer yes, no, or maybe. [/INST] {answer}. {reasoning}
```

**Condition 1 — LoRA on SmolLM2-1.7B:**
- Model: `HuggingFaceTB/SmolLM2-1.7B-Instruct`
- Rank: 16, Alpha: 32, Dropout: 0.05
- Target modules: q_proj, v_proj, k_proj, o_proj
- LR: 2e-4, Epochs: 3, Effective batch: 16

**Condition 2 — QLoRA on SmolLM2-1.7B:**
- Same model, same LoRA config
- 4-bit NF4 quantisation, bfloat16 compute
- Double quantisation enabled
- LR: 2e-4, Epochs: 3, Effective batch: 16

**Condition 3 — QLoRA on BioMistral-7B:**
- Model: `BioMistral/BioMistral-7B` (pretrained on 1M PubMed abstracts)
- Same QLoRA config as condition 2
- LR: 1e-4 (lower — 7B models need conservative LR on small datasets)
- Epochs: 3, Effective batch: 16
- Gradient checkpointing: enabled
- Optimiser: paged_adamw_8bit

**Hardware:** T4 GPU, 15.6GB VRAM  
**Training time:** Condition 1: ~11 min, Condition 2: ~124 min, Condition 3: ~90 min

---

## How to reproduce

```bash
git clone https://github.com/ankurgenomics/llm-finetuning-clinical-nlp
cd llm-finetuning-clinical-nlp
pip install transformers==4.51.0 peft==0.14.0 bitsandbytes==0.46.1 \
            accelerate==1.6.0 datasets trl==0.16.0
```

Open `biomistral-7b-qlora-fine-tuning-on-pubmedqa.ipynb` and run all cells.

To change condition, modify `MODE` and `MODEL` in Cell 2:

```python
# Condition 1
MODE = "lora"
MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

# Condition 2
MODE = "qlora"
MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

# Condition 3
MODE = "qlora"
MODEL = "BioMistral/BioMistral-7B"
```

Results are saved to `/kaggle/working/result_*.json` after each run.

---

## Key findings

**Finding 1: Domain pretraining outweighs fine-tuning method on small clinical datasets.**

The gap between best method on a general model (58%) and same method on a domain-pretrained model (64.67%) is larger than the gap between LoRA and QLoRA on the same model (52% vs 58%). If you are building a clinical NLP system with under 1,000 labeled examples, selecting a domain-pretrained base model will give you more return than engineering the fine-tuning method.

**Finding 2: QLoRA outperformed LoRA on the general model despite worse training loss.**

Training loss for QLoRA was higher (1.905 final) than LoRA (1.754 final), yet test accuracy was 6 points higher (58% vs 52%). One interpretation: 4-bit quantisation noise acts as implicit regularisation on small datasets, preventing the adapter from overfitting to the training distribution. This finding needs multi-seed validation to hold.

**Finding 3: BioMistral-7B is more parameter-efficient than SmolLM2-1.7B with LoRA.**

BioMistral-7B with QLoRA has 0.19% trainable parameters and achieves 64.67%. SmolLM2-1.7B with LoRA has 0.37% trainable parameters and achieves 52%. Twice the adapter capacity, 12 points lower accuracy. Adapter capacity does not substitute for pretraining knowledge.

---

## Connection to genome-ft

This experiment is the LLM extension of [genome-ft](https://github.com/ankurgenomics/genome-ft), which covers full fine-tuning of Nucleotide Transformer v2 (50M parameters) on DNA classification benchmarks.

The pattern observed in genome-ft holds here: the choice of foundation model matters more than fine-tuning configuration on domain-specific biological tasks. In genome-ft, a DNA-specific transformer outperforms general sequence models on genomic benchmarks. In this experiment, a biomedical LLM pretrained on PubMed outperforms a general instruction model on clinical QA.

Together they suggest a consistent principle: **domain pretraining provides a floor of knowledge that fine-tuning cannot fully substitute for, particularly at low data regimes.**

| Project | Task | Base model type | Finding |
|---|---|---|---|
| genome-ft | DNA classification | Nucleotide Transformer v2 | Domain pretraining > general seq models |
| This repo | Clinical QA | BioMistral-7B | Domain pretraining > general instruction LLMs |

---

## Next experiments

**1. Multi-seed validation (in progress)**  
Run seeds 0 and 123 for conditions 2 and 3. Report mean ± std. Current results are single-seed and should be treated as directional.

**2. Rank ablation**  
Run LoRA with r=8, r=16, r=64 on BioMistral-7B. Plot accuracy vs trainable parameters. Find the efficiency frontier for this task and dataset size.

**3. Data efficiency curve**  
Train on 100, 200, 400, 850 examples. At what dataset size does the domain pretraining advantage shrink? This answers the practical question of how much labeled data you need before base model selection stops mattering.

**4. Extend to a second clinical task**  
Apply the same three-condition comparison to MedQA (US medical licensing exam questions). If the domain pretraining advantage holds across tasks, the finding generalises.

---

## References

- Labrak et al. (2024). BioMistral: A Collection of Open-Source Pretrained Large Language Models for Medical Domains. arXiv:2402.10373
- Jin et al. (2019). PubMedQA: A Biomedical Research Question Answering Dataset. EMNLP 2019
- Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023
- Dalla-Torre et al. (2023). The Nucleotide Transformer: Building and Evaluating Robust Foundation Models for Human Genomics. bioRxiv

---

## Related work

- [genome-ft](https://github.com/ankurgenomics/genome-ft) — full fine-tuning of DNA foundation models
- [Reviewer2](https://github.com/ankurgenomics/Reviewer2) — autonomous ACMG variant interpretation, 86% expert concordance
- [agentic-genomics](https://github.com/ankurgenomics/agentic-genomics) — 7-node LangGraph clinical variant interpretation pipeline
- [sentinel-amr](https://github.com/ankurgenomics/sentinel-amr) — explainable AMR classifier, XGBoost + SHAP + LangGraph

Portfolio: [ankur-portfolio-v2-sandy.vercel.app](https://ankur-portfolio-v2-sandy.vercel.app)
