# ICPO: Iterative Correction Policy Optimization 🔄

**Official PyTorch implementation of the paper: "ICPO: Training LLMs to Self-Correct with Reinforcement Learning"**

---

ICPO is a novel reinforcement learning (RL) algorithm designed to overcome the limitations of sparse rewards and sample inefficiency in training large language models via RL for multi-step reasoning tasks. By incorporating an iterative self-correction mechanism and targeted token-level reward shaping, ICPO teaches models to identify and recover from their own mistakes, leading to significant performance gains. This repository contains the full source code to train models with ICPO.

## 💡 Core Idea

Standard RL methods like GRPO can struggle with sparse rewards and sample inefficiency. For instance, if all generated rollouts in a batch are incorrect, it can lead to an advantage of zero and wasted computation. ICPO addresses this by turning incorrect rollouts into learning opportunities.

<p align="center">
  <img src="assets/icpo_diagram.svg" width="1000" alt="ICPO Algorithm">
</p>

1.  **Generation:** The policy model generates `G` initial completions.
2.  **Iterative Self-Correction:** Each incorrect (but well-formatted) completion enters a feedback loop. Using an incentive like "Wait", the model is prompted to re-evaluate and generate a corrective continuation. This is repeated up to `k` times.
3.  **Per-Token Reward Shaping:** A sequence-level reward is calculated and broadcast to all tokens. Crucially, a bonus reward `γ` is added only to the tokens that were part of a successful correction, providing a dense and precise learning signal.
4.  **Policy Update:** Advantages are calculated by standardizing each token (using the batch-wide mean and standard deviation) and used to update the policy with the GRPO objective.

## 📊 Results

Our preliminary experiments show that ICPO significantly outperforms strong baselines on the Countdown (3-4) arithmetic task.

-   ICPO achieves a **73.3% Pass@5** rate
-   Outperforms a standard GRPO baseline (**56.7%**)
-   Outperforms a GRPO baseline trained with **3x the rollout data** (**66.7%**)

Qualitatively, models trained with ICPO began to show **emergent self-correction behaviors**, generating explicit re-evaluation phrases within their reasoning. This behavior isn't found in the baselines.

The results suggest that ICPO's gains stem from more effective learning and not just increased computation.

## 🚀 Getting Started

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/amins01/icpo-rl.git
    cd icpo-rl
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up Weights & Biases:**
    Create a `.env` file and add your API key:
    ```
    WANDB_API_KEY=key_here
    ```

## ⚙️ Training a Model

The `config.yaml` contains the hyperparameters for the entire training process. Below are the key arguments specific to ICPO:

-   `reward_function_names`: A list of the reward functions to use. This is where you enable `iterative_answer_correctness_reward` to activate the self-correction loop.
-   `correction_incentive`: The text string (`I`) appended to the prompt to encourage the model to self-correct (e.g., `"\nWait"`).
-   `correction_bonus`: The scalar reward bonus (`γ`) applied to the tokens of a successful correction.
- `correction_steps`: The maximum number of correction attempts (`k`) per sample.

### 2. Launch Training

Run the main script to start training:
```bash
python main.py
```
Checkpoints will be saved to the `output_dir` specified in `config.yaml`.

## ❤️ Acknowledgements

A big thank you to the following projects that made this work possible:
-   The Hugging Face team for their [transformers](https://huggingface.co/docs/transformers/en/index) and [trl](https://huggingface.co/docs/trl/en/index) libraries.
-   The Unsloth team for their [Unsloth library](https://github.com/unslothai/unsloth).
-   Philipp Schmid for his insightful [blog post](https://www.philschmid.de/mini-deepseek-r1)

> ### ⚠️ Early-Stage Research (Open for Exploration)
> This repository contains the code and findings from a project I developed several months ago during my bachelor's degree. The preliminary results are promising, but the work has not undergone rigorous experimentation due to significant time and computational constraints. I'm sharing it openly to encourage collaboration and further research. Please feel free to build upon these ideas!

## 📜 Citing Our Work

If you find ICPO useful in your research, please consider citing our paper:

```bibtex
@article{icpo2025,
  title   = {ICPO: Training LLMs to Self-Correct with Reinforcement Learning},
  author  = {Amin Sghaier},
  url = {https://github.com/amins01/icpo-rl},
  year    = {2025}
}
```