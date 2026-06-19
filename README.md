# LLM-Assisted RL for Autonomous Cyber Defence

This repository accompanies the manuscript:

**Large Language Model Integration with Reinforcement Learning to Augment Decision-Making in Autonomous Cyber Operations**

The artifact contains code, generated prompt/answer data, saved checkpoints, and analysis outputs for experiments that integrate cybersecurity-pretrained large language models (LLMs) with reinforcement learning (RL) agents in the CybORG autonomous cyber defence environment.

The paper studies whether LLM guidance can improve early-stage RL decision-making in autonomous cyber operations. 

## Paper Workflow

The repository follows the three main experimental phases described in the manuscript.

1. **LLM evaluation**
   - Generate CybORG-style incident-response prompts.
   - Evaluate cybersecurity-pretrained decoder-only LLMs.
   - Compare generated actions against manually selected answers using BERTScore and manual validation.

2. **Teacher-guided technique evaluation**
   - Evaluate combinations of teacher-guided techniques including
        - Action masking with auxiliary loss; and
        - Feature space modification with action masking; and    
        - Feature space modification with reward shaping.

3. **LLM integration**
   - Use the best-performing LLM-guided technique in the RL pipeline.
   - Incorporate the LLM's guidance through single-action recommendations.
   - Map LLM's output logits into a probability distribution across CybORG's action-space.

## Repository Layout

```text
|-- README.md
|-- condaConfig.yaml
|-- customWrapper.py
|-- EvaluatingBestLLM/
|-- LLMGuidedRL/
|-- LLMIntegration/
|-- TeacherGuidedTechniques/
|-- CybORGModified/
```

- `condaConfig.yaml` defines the Python environment used by the experiments.
- `customWrapper.py` contains the custom blue agent observation/action/LLM wrapper.
- `EvaluatingBestLLM/` contains prompt generation and LLM-evaluation scripts, plus generated question and answer CSV files.
- `LLMIntegration/` contains the LLM augmentation logic used by the LLM-guided agents.
- `LLMGuidedRL/` contains PPO experiments that directly use LLM action recommendations or LLM-derived distributions.
- `TeacherGuidedTechniques/` contains the evaluation of the three previously discussed teacher-guided technique combinations.
- `CybORGModified/` is expected as a Git submodule and provides the modified CybORG environment used by the scripts.

## Setup

Create and activate the conda environment:

```bash
conda env create -f condaConfig.yaml
conda activate LLMRLACOEnv
```

Initialize the CybORG submodule:

```bash
git submodule update --init --recursive
```

The environment file installs the local CybORG dependency with:

```text
-e ./CybORGModified
```

## Hardware and External Models

`condaConfig.yaml` installs the CUDA 12.1 PyTorch build:

```text
torch==2.5.0+cu121
```

The LLM-guided experiments and LLM evaluation scripts load Hugging Face models with `transformers.from_pretrained`. These models may require substantial GPU memory and internet access on first use. Once the models are cached (default location is ~/.cache/huggingface/hub), the scripts can be run offline.

The manuscript evaluates these cybersecurity-pretrained LLMs:

| Paper name | Hugging Face model ID | Baseline architecture |
| --- | --- | --- |
| Cyberdost2B | `mlgawd/navarasa-2b-2.0-cyberdost` | Navarasa-2.0-2B |
| Lily7B | `segolilylabs/Lily-Cybersecurity-7B-v0.2` | Mistral-7B |
| Cyber-Risk-Llama8B | `Vanessasml/cyber-risk-llama-3-8b` | Meta-Llama-8B |
| Z7sec | `ZySec-AI/SecurityLLM` | Zephyr-7B |

The evaluation also uses RoBERTa for BERTScore:

```text
FacebookAI/roberta-large
```

## LLM Evaluation

The paper evaluates LLM incident-response capability using 100 generated CybORG-style questions:

- 20 easy questions with 1-2 hosts.
- 40 medium questions with 3-7 hosts.
- 40 hard questions with 8-13 hosts.

Generate LLM prompt questions:

```bash
cd EvaluatingBestLLM
python generateLLMQuestions.py
```

Evaluate LLM answers for the configured model list:

```bash
cd EvaluatingBestLLM
python questionParser.py
```

`questionParser.py` reads:

```text
EvaluatingBestLLM/llmQuestions.csv
```

and writes model-specific files named:

```text
llmAnswers_<model-name>.csv
```

The repository includes previously generated LLM question and answer CSV files used as paper-supporting artifacts.

## Teacher-Guided PPO Experiments

These scripts correspond to the teacher-guided technique evaluation phase in the paper.

Feature-space modification with action masking:

```bash
python TeacherGuidedTechniques/newPPO_FeatureSpaceAndActionMasking.py
```

Feature-space modification with reward shaping:

```bash
python TeacherGuidedTechniques/newPPO_FeatureSpaceAndRewardShaping.py
```

Action masking with auxiliary loss:

```bash
python TeacherGuidedTechniques/newPPO_ActionmaskingAndAuxLoss.py
```

These scripts use this teacher checkpoint where applicable:

```text
TeacherGuidedTechniques/TeacherPretrained100Eps.pth
```

Some scripts save intermediate policy checkpoints under:

```text
TeacherGuidedTechniques/savedModels/
```

## LLM-Guided PPO Experiments

These scripts correspond to the final LLM-integration phase in the paper.

LLM-guided PPO using an LLM-derived action distribution:

```bash
python LLMGuidedRL/newPPO_LLMGuidedUsingDist.py
```

LLM-guided PPO using the optimized auxiliary-loss and action-masking pipeline:

```bash
python LLMGuidedRL/newPPO_LLMOptimizedPipelineAuxLossAndActionMasking.py
```

These scripts instantiate `LLMAugmenter` from:

```text
LLMIntegration/LLMAugmenter.py
```

`LLMAugmenter` converts condensed CybORG observations into prompts, queries the configured Hugging Face model, and maps the LLM output into either a single action recommendation or a probability distribution over CybORG actions.

## Included Artifacts

The repository includes saved checkpoints and generated analysis outputs:

- `TeacherGuidedTechniques/TeacherPretrained100Eps.pth`
- `TeacherGuidedTechniques/savedModels/*.pth`
- `TeacherGuidedTechniques/featureSpaceFloatActionMaskingAnalysis/*.csv`
- `TeacherGuidedTechniques/featureSpaceFloatActionMaskingAnalysis/*.html`
- `TeacherGuidedTechniques/featureSpaceFloatRewardShapingAnalysis/*.csv`
- `TeacherGuidedTechniques/featureSpaceFloatRewardShapingAnalysis/*.html`
- `EvaluatingBestLLM/llmQuestions*.csv`
- `EvaluatingBestLLM/llmAnswers_*.csv`

Treat these files as paper-supporting artifacts unless regenerating them for a clean release (feel free to regenerate!)

## Reproducibility Notes

The scripts are research entry points rather than a packaged command-line interface. Main experiment settings such as episode counts, batch size, learning rate, training interval, and run count are defined near the bottom of each script under  `if __name__ == "__main__"`.


## Known Portability Notes

- The default environment targets CUDA 12.1. CPU-only or non-CUDA machines may require a modified PyTorch installation.
- LLM runs can require substantial GPU memory, especially for 7B, 8B, and 13B parameter models.
- First-time LLM execution may download model weights from Hugging Face.
