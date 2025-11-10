# EcoLoRA: Communication-Efficient Federated Fine-Tuning of Large Language Models

<p align="center">
  <img src="assets/federated_llm_over_arch.png" width="400"/>
</p>

EcoLoRA is a communication-efficient federated fine-tuning framework for large language models (LLMs). It addresses the high communication cost of traditional Federated Learning (FL) by introducing a round-robin LoRA segment sharing scheme, adaptive sparsification, and lossless encoding. This design significantly reduces network bandwidth usage and training time—cutting communication by up to 79%—while maintaining strong performance across question-answering and value-alignment tasks.

For more details, please check our [paper](https://arxiv.org/abs/2506.02001).

## Environment Setup

We use conda to manage the enviroment. To create the experient enviroment, run:

```bash
conda create -n fedllm python=3.10 -y
conda activate fedllm
pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

git clone https://github.com/EleutherAI/lm-evaluation-harness.git
cd lm-evaluation-harness
pip install -e .
```

## Train
We fine-tune a large language model (LLM) using both the standard approach and our proposed method, then compare their performance.

To start training, run:
```bash
bash ./run_train.sh
```

The trained models will be stored in the ```./outputs``` directory.

## Evaluation

We evaluate model performance on [ARC](https://huggingface.co/datasets/allenai/ai2_arc) using [lm_eval](https://github.com/EleutherAI/lm-evaluation-harness).

To start evaluation, run:
```bash
bash ./run_eval.sh
```

After executing, each evaluation results will be stored under the same directory as the trained models.

## Citation

If you find this work useful, please consider citing our paper:

```
@misc{liu2025ecolora,
      title={EcoLoRA: Communication-Efficient Federated Fine-Tuning of Large Language Models}, 
      author={Han Liu and Ruoyao Wen and Srijith Nair and Jia Liu and Wenjing Lou and Chongjie Zhang and William Yeoh and Yevgeniy Vorobeychik and Ning Zhang},
      year={2025},
      eprint={2506.02001},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2506.02001}, 
}
```