# Gen AI: Advanced Fine-Tuning for LLMs

This folder contains four hands-on notebooks that demonstrate modern techniques for adapting and aligning large language models. The notebooks are designed to be run individually, normally in Google Colab with a GPU, and progress from parameter-efficient supervised fine-tuning to preference optimization and reinforcement learning.

## Notebook Overview

| Notebook | Primary task | Base model | Dataset | Core technique | Main output |
|---|---|---|---|---|---|
| [LoRA_Instruction_Tuning.ipynb](LoRA_Instruction_Tuning.ipynb) | Teach the model to follow coding instructions | `facebook/opt-350m` | `sahil2801/CodeAlpaca-20k` | Supervised fine-tuning with LoRA | LoRA adapter and instruction-following evaluation |
| [Reward_Modeling_with_Hugging_Face.ipynb](Reward_Modeling_with_Hugging_Face.ipynb) | Learn to assign higher scores to preferred responses | `gpt2` with a scalar classification head | `Dahoas/synthetic-instruct-gptj-pairwise` | Pairwise reward-model training with LoRA | Reward-model adapter and pairwise win-rate evaluation |
| [DPO_Hugging_Face_Beginner_Practice.ipynb](DPO_Hugging_Face_Beginner_Practice.ipynb) | Directly align GPT-2 with human preference pairs | `gpt2` | `BarraHome/ultrafeedback_binarized` | Direct Preference Optimization with LoRA | DPO LoRA adapter and preference-accuracy metrics |
| [PPO_with_Hugging_Face.ipynb](PPO_with_Hugging_Face.ipynb) | Optimize generated text for a target sentiment | `gpt2` | `imdb` | Proximal Policy Optimization with a sentiment reward model | PPO-trained policy and before/after comparison |

## 1. LoRA Instruction Tuning

[LoRA_Instruction_Tuning.ipynb](LoRA_Instruction_Tuning.ipynb) fine-tunes OPT-350M on CodeAlpaca instructions.

### What the notebook teaches

- How an instruction dataset is formatted into a single text field.
- How to include instructions in prompts while masking their tokens from the training loss.
- How LoRA reduces the number of trainable parameters by inserting small low-rank adapter matrices.
- How Hugging Face `SFTTrainer` performs supervised fine-tuning.
- How base and fine-tuned models differ in generated code.
- How SacreBLEU can quantify generated-answer quality.

### Typical workflow

1. Install compatible Transformers, Datasets, Accelerate, PEFT, and TRL versions.
2. Load `facebook/opt-350m` and the CodeAlpaca dataset.
3. Filter and split the examples.
4. Format each instruction/answer pair and assign completion-loss masks.
5. Configure LoRA and supervised fine-tuning.
6. Train for multiple epochs, evaluate on held-out examples, and measure SacreBLEU.
7. Save the LoRA adapter, reload it, and compare it with the base model.

### LoRA and training configuration

The notebook defines a sequence length of 512, up to 5,000 training examples, 300 evaluation examples, and three epochs. Its LoRA settings use a rank of 16 and `lora_alpha=32`, keeping most OPT-350M weights frozen.

## 2. Reward Modeling

[Reward_Modeling_with_Hugging_Face.ipynb](Reward_Modeling_with_Hugging_Face.ipynb) trains GPT-2 to act as a scalar preference judge.

### What the notebook teaches

- Why preference pairs contain a `chosen` response and a `rejected` response.
- How GPT-2 is converted into a sequence classifier with one output score.
- How LoRA is applied to a sequence-classification model.
- How reward margins and pairwise loss reward the preferred response.
- How to evaluate win rate and compare base-model scores with the trained reward model.

### Typical workflow

1. Install compatible Hugging Face libraries.
2. Load `Dahoas/synthetic-instruct-gptj-pairwise`.
3. Clean invalid rows, format prompt-response pairs, and filter by sequence length.
4. Tokenize chosen and rejected examples.
5. Add a one-label GPT-2 reward head.
6. Apply LoRA and train with Hugging Face `RewardTrainer`.
7. Measure validation loss, accuracy, reward margins, and win rate.
8. Save and reload the LoRA adapter for scoring.

### Reward-model configuration

The notebook uses GPT-2, a 256-token maximum sequence length, 2,500 training examples, 300 evaluation examples, and three epochs. The pairwise objective changes the reward head and LoRA weights so `reward(chosen)` is higher than `reward(rejected)`.

## 3. Direct Preference Optimization

[DPO_Hugging_Face_Beginner_Practice.ipynb](DPO_Hugging_Face_Beginner_Practice.ipynb) aligns GPT-2 directly from prompt/chosen/rejected preference records.

### What the notebook teaches

- The conceptual difference between supervised fine-tuning, reward modeling, and DPO.
- How prompt-preference records are represented and split.
- How DPO compares policy log-probabilities for chosen and rejected answers.
- How LoRA keeps DPO memory-efficient.
- How training metrics such log-probability, reward accuracy, and reward margins reflect preference learning.
- How to generate an answer from a DPO-trained model.

### Typical workflow

1. Install the compatible Transformers, Datasets, PEFT, and TRL stack.
2. Load `BarraHome/ultrafeedback_binarized`.
3. Inspect and clean raw preference records.
4. Create prompt, chosen, rejected, and SFT-style text fields.
5. Load GPT-2 and add a LoRA adapter to causal-language-modeling modules.
6. Configure `DPOConfig` and `DPOTrainer`.
7. Train and evaluate preference accuracy, margins, and reward values.
8. Save and reload the adapter for generation.

### DPO and LoRA configuration

DPO uses prompt/completion preference pairs rather than an explicitly trained reward model. The notebook uses GPT-2, LoRA rank 4, `lora_alpha=8`, and 10 percent LoRA dropout for a small practice run. Only the adapter weights are updated.

## 4. PPO Reinforcement Learning

[PPO_with_Hugging_Face.ipynb](PPO_with_Hugging_Face.ipynb) optimizes GPT-2 to continue IMDB movie-review prompts with positive sentiment.

### What the notebook teaches

- How to build a learned reward function with an SST-2 sentiment model.
- How PPO separates policy, reference, and value components.
- Why a frozen reference model is needed to limit policy drift.
- How KL divergence and the clipped objective constrain updates.
- How rollout batching, mini-batching, and PPO epochs shape training.
- How to diagnose reward trends and negative or unstable KL behavior.

### Typical workflow

1. Install compatible libraries and restart the runtime after package changes.
2. Verify package versions and GPU availability.
3. Load `distilbert-base-uncased-finetuned-sst-2-english` as the sentiment reward model.
4. Load the IMDB training split and GPT-2 with a left-padded tokenizer.
5. Initialize the policy, frozen reference model, and PPO configuration.
6. Generate a smoke-test rollout before training.
7. Run PPO updates while recording mean reward, KL divergence, and clip fraction.
8. Compare reward and sentiment before and after training.
9. Save and reload the trained GPT-2 policy.

### PPO configuration

The practice run uses 1,024 filtered IMDB prompts and 40 PPO updates. Each update uses a batch size of 16, a mini-batch size of 4, two PPO epochs, a learning rate of `5e-6`, an initial KL coefficient of 0.2, and reward whitening.

## Recommended Learning Path

1. **LoRA instruction tuning:** Learn supervised fine-tuning and parameter-efficient adapters.
2. **Reward modeling:** Learn how pairwise preferences become a learned quality or preference signal.
3. **DPO:** Learn how to optimize chosen versus rejected answers without separately training a reward model.
4. **PPO:** Learn an RLHF-style rollout loop that uses rewards and KL regularization to update a language-model policy.

The sequence helps explain the relationship between the methods:

- SFT learns to imitate high-quality target responses.
- Reward modeling learns to rank two or more responses.
- DPO learns directly from preference pairs.
- PPO generates responses and improves them through a reward signal while staying close to a reference policy.

## Environment and Execution

The notebooks target Google Colab-style CUDA environments and Hugging Face libraries. Before running:

- Enable a GPU runtime, preferably a T4 or stronger GPU.
- Open each notebook from its folder so relative output directories are created correctly.
- Run package-install cells once and restart the runtime when the notebook requests it.
- Re-run imports and model-loading cells after a runtime restart.
- Downloading Hugging Face models and datasets requires internet access.
- Some Hugging Face datasets or library APIs may change; the code includes version checks and compatibility handling where relevant.

The notebooks write artifacts to paths relative to the notebook folder, for example:

- `./opt350m_instruction_lora_adapter`
- `./gpt2_reward_lora_adapter`
- `./dpo_lora_adapter`
- `./ppo_positive_gpt2`

## Important Concepts

| Term | Meaning |
|---|---|
| LoRA | Adds and trains small low-rank matrices instead of updating every model weight |
| SFT | Supervised fine-tuning on prompt-response examples |
| Reward model | A model that gives a scalar quality or preference score to a response |
| DPO | Directly optimizes a policy from chosen/rejected pairs without a separate reward-model training stage |
| PPO | Reinforcement-learning algorithm that updates a policy using rollout rewards and a trust region or clipping rule |
| KL divergence | A penalty that measures how far the learned policy moves from a reference policy |
| Reference model | A frozen copy of the starting policy used to prevent excessive drift |
| Value head | An additional model output that estimates state value for PPO |
