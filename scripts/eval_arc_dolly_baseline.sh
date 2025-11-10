#!/bin/bash

# Set NCCL environment variables
export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"

# Base directories
BASE_DIR="./outputs"
LORA_DIR="llama2-7b-flora-dolly-baseline/100"
checkpoint_version=30   # <-- Set your checkpoint version here
i=$checkpoint_version              

echo "Processing directory $i..."

# Define paths
ADAPTER_DIR="${BASE_DIR}/${LORA_DIR}/${i}"

# Create directory and copy adapter config
mkdir -p "$ADAPTER_DIR"
cp "${BASE_DIR}/${LORA_DIR}/adapter_config.json" "$ADAPTER_DIR/"

# Create test directory
TEST_DIR="./results/${LORA_DIR}/${i}/test_arc"
mkdir -p "$TEST_DIR"

# Run evaluation using peft parameter
echo "Running evaluation for directory $i..."
lm_eval --model_args pretrained=NousResearch/Llama-2-7b-hf,parallelize=True,load_in_4bit=False,max_length=512,peft=${ADAPTER_DIR} \
        --tasks arc_easy,arc_challenge \
        --num_fewshot 25 \
        --batch_size 16 \
        --output_path "${TEST_DIR}/"

