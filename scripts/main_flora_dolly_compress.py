import gc
import os

# Set NCCL environment variables
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
from typing import List
from tqdm import tqdm
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaTokenizer,
    LlamaForCausalLM,
    GPT2Tokenizer,
    GPT2LMHeadModel,
    AutoConfig,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
    AdaLoraConfig,
)
from fed_utils import client_selection, GeneralClient, SegmentedFedAvg, CommunicationTracker
from utils.prompter import Prompter
import numpy as np
import copy

import logging
import os
import wandb
import GPUtil

run = wandb.init(
    project="llama2-7b-flora",
    tags=["flora", "dolly", "compress"]
    )


def fl_finetune(
    # model/data params
    global_model: str = "NousResearch/Llama-2-7b-hf",  #'huggyllama/llama-7b',
    data_path: str = "./data/dolly",
    output_dir: str = "./outputs/llama2-7b-flora-dolly-compress/",  #'./fedgpt-llama7b-5-2/',
    # FL hyperparamas
    client_selection_strategy: str = "random",
    client_selection_frac: float = 0.1,  # 1,
    num_communication_rounds: int = 45,  # 5,
    num_clients: int = 100,#100,  # 10,
    # Local training hyperparams
    local_batch_size: int = 128,  # 128,
    local_micro_batch_size: int = 8,  # 8
    local_num_epochs: int = 1,  # 3,
    local_learning_rate: float = 3e-4,
    local_val_set_size: int = 0,
    local_save_steps: int = 3,
    cutoff_len: int = 512,
    # LoRA hyperparams
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: List[str] = [
        "q_proj",
        "v_proj",
    ],
    # llm hyperparams
    train_on_inputs: bool = True,
    group_by_length: bool = True,  # False,
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    prompt_template_name: str = "alpaca",  # The prompt template to use, will default to alpaca.
    # aggregation mode
    stacking: bool = False,
    # heterogeneous
    heter: bool = False,
    local_ranks: List[int] = [64, 32, 16, 16, 8, 8, 4, 4, 4, 4],
    zero_padding: bool = False,
    Adalora: bool = False,
    full: bool = False,
    num_segments: int = 5,      # number of segments
    use_head_based_mapping: bool = False,  # we can't segment by head
    enable_compress: bool = True,  # Enable compression
):
    
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "fl_finetune.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(__name__)
    
    if enable_compress:
        num_segments = num_segments
    else:
        num_segments = 1

    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        logger.info(
            f"Federated Finetuning LLM-LoRA with params:\n"
            f"global_model: {global_model}\n"
            f"data_path: {data_path}\n"
            f"output_dir: {output_dir}\n"
            f"client_selection_strategy: {client_selection_strategy}\n"
            f"client_selection_frac: {client_selection_frac}\n"
            f"num_communication_rounds: {num_communication_rounds}\n"
            f"num_clients: {num_clients}\n"
            f"local_batch_size: {local_batch_size}\n"
            f"local_micro_batch_size: {local_micro_batch_size}\n"
            f"local_num_epochs: {local_num_epochs}\n"
            f"local_learning_rate: {local_learning_rate}\n"
            f"local_val_set_size: {local_val_set_size}\n"
            f"local_save_steps: {local_save_steps}\n"
            f"cutoff_len: {cutoff_len}\n"
            f"lora_r: {lora_r}\n"
            f"lora_alpha: {lora_alpha}\n"
            f"lora_dropout: {lora_dropout}\n"
            f"lora_target_modules: {lora_target_modules}\n"
            f"train_on_inputs: {train_on_inputs}\n"
            f"group_by_length: {group_by_length}\n"
            f"resume_from_checkpoint: {resume_from_checkpoint or False}\n"
            f"prompt template: {prompt_template_name}\n"
        )
    assert (
        global_model
    ), "Please specify a --global_model, e.g. --global_modell='decapoda-research/llama-7b-hf'"

    data_path = os.path.join(data_path, str(num_clients))

    # set up the global model & toknizer
    gradient_accumulation_steps = local_batch_size // local_micro_batch_size
    prompter = Prompter(prompt_template_name)
    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    if global_model == "gpt2":
        model = GPT2LMHeadModel.from_pretrained(
            global_model,
            load_in_8bit=True,
            torch_dtype=torch.float32,
            device_map=device_map,
        )
    elif global_model == "google/gemma-2b" or global_model == "google/gemma-7b":
        model = AutoModelForCausalLM.from_pretrained(
            global_model,
            load_in_8bit=True,
            torch_dtype=torch.float32,
            device_map=device_map,
        )
    else:
        model = LlamaForCausalLM.from_pretrained(
            global_model,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            torch_dtype=torch.float16,
            device_map=device_map,
        )

    if global_model == "gpt2":
        tokenizer = GPT2Tokenizer.from_pretrained(global_model)
    elif global_model == "google/gemma-2b" or global_model == "google/gemma-7b":
        tokenizer = AutoTokenizer.from_pretrained(
            global_model,
            token="your_token",
        )
    else:
        tokenizer = LlamaTokenizer.from_pretrained(
            global_model
        )

    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"

    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding=False,
            return_tensors=None,
        )
        if (
            result["input_ids"][-1] != tokenizer.eos_token_id
            and len(result["input_ids"]) < cutoff_len
            and add_eos_token
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)

        result["labels"] = result["input_ids"].copy()

        return result

    def generate_and_tokenize_prompt(data_point):
        if data_path == "./data/10" or data_path == "./data/dolly/100" or data_path == "./data/alpaca/100":
            full_prompt = prompter.generate_prompt(
                data_point["instruction"],
                data_point["context"],
                data_point["response"],
            )
        elif data_path == "./data_wiz/10" or data_path == "./data_mix/20":
            full_prompt = prompter.generate_prompt(
                data_point["instruction"],
                None,
                data_point["output"],
            )
        else:
            full_prompt = prompter.generate_prompt(
                data_point["instruction"],
                data_point["input"],
                data_point["output"],
            )

        tokenized_full_prompt = tokenize(full_prompt)
        if not train_on_inputs:
            user_prompt = prompter.generate_prompt(
                data_point["instruction"], data_point["context"]
            )
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            tokenized_full_prompt["labels"] = [
                -100
            ] * user_prompt_len + tokenized_full_prompt["labels"][
                user_prompt_len:
            ]
        return tokenized_full_prompt

    model = prepare_model_for_kbit_training(model)
    if full == False:
        if stacking == False:
            if zero_padding:
                config_ori = LoraConfig(
                    base_model_name_or_path=global_model,
                    r=max(local_ranks),
                    lora_alpha=lora_alpha * max(local_ranks),
                    target_modules=lora_target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, config_ori)
            else:
                config = LoraConfig(
                    base_model_name_or_path=global_model,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=lora_target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, config)

        else:
            config_ori = LoraConfig(
                base_model_name_or_path=global_model,
                r=lora_r
                * max(int(client_selection_frac * num_clients), 1),
                lora_alpha=lora_alpha
                * max(int(client_selection_frac * num_clients), 1),
                target_modules=lora_target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    logger.info("The process of federated instruction-tuning has started..")

    previously_selected_clients_set = set()
    last_client_id = None
    local_dataset_len_dict = dict()
    output_dir = os.path.join(output_dir, str(num_clients))
    comm_tracker = CommunicationTracker(output_dir)
    acc_list = []

    for epoch in tqdm(range(num_communication_rounds)):

        logger.info("\nConducting the client selection")
        selected_clients_set = client_selection(
            num_clients,
            client_selection_frac,
            client_selection_strategy,
            other_info=epoch,
        )

        train_losses_weights = []
        train_losses = []
        for client_id in selected_clients_set:
            gpus = GPUtil.getGPUs()

            for gpu in gpus:
                print("-" * 20)
                print(f"GPU ID: {gpu.id}, Name: {gpu.name}")
                print(f"Load: {gpu.load * 100:.1f}%")
                print(f"Memory Utilization: {gpu.memoryUtil * 100:.1f}%")
                print(f"Total Memory: {gpu.memoryTotal}MB")
                print(f"Used Memory: {gpu.memoryUsed}MB")
                print(f"Free Memory: {gpu.memoryFree}MB")
                print("-" * 20)

            if full == False:
                if Adalora:
                    config = AdaLoraConfig(
                        r=local_ranks[client_id],
                        lora_alpha=2 * local_ranks[client_id],
                        target_modules=lora_target_modules,
                        lora_dropout=lora_dropout,
                        bias="none",
                        task_type="CAUSAL_LM",
                        base_model_name_or_path=global_model,
                    )
                    model_client_base = copy.deepcopy(model)
                    model_client = get_peft_model(model_client_base, config)
                else:
                    if stacking:
                        if heter:
                            config = LoraConfig(
                                r=local_ranks[client_id],
                                lora_alpha=2 * local_ranks[client_id],
                                target_modules=lora_target_modules,
                                lora_dropout=lora_dropout,
                                bias="none",
                                task_type="CAUSAL_LM",
                                base_model_name_or_path=global_model,
                            )
                            model_client_base = copy.deepcopy(model)
                            model_client = get_peft_model(model_client_base, config)
                        else:
                            config = LoraConfig(
                                r=lora_r,
                                lora_alpha=lora_alpha,
                                target_modules=lora_target_modules,
                                lora_dropout=lora_dropout,
                                bias="none",
                                task_type="CAUSAL_LM",
                                base_model_name_or_path=global_model,
                            )
                            model_client_base = copy.deepcopy(model)
                            model_client = get_peft_model(model_client_base, config)
                    else:
                        if heter:
                            config = LoraConfig(
                                r=local_ranks[client_id],
                                lora_alpha=2 * local_ranks[client_id],
                                target_modules=lora_target_modules,
                                lora_dropout=lora_dropout,
                                bias="none",
                                task_type="CAUSAL_LM",
                                base_model_name_or_path=global_model,
                            )
                            model_client_base = copy.deepcopy(model)
                            model_client = get_peft_model(model_client_base, config)
                        else:
                            model_client_base = None
                            model_client = copy.deepcopy(model)

            else:
                model_client = model
            
            
            
            client = GeneralClient(
                client_id, model_client, data_path, output_dir, epoch, num_segments=num_segments, use_head_based=use_head_based_mapping, comm_tracker=comm_tracker, enable_compress=enable_compress
            )

            logger.info(
                "\nPreparing the local dataset and trainer for Client_{}".format(
                    client_id
                )
            )
            
            client.receive_global_model(model_client.state_dict(), epoch)
            
            client.preprare_local_dataset(
                generate_and_tokenize_prompt, local_val_set_size
            )
            client.build_local_trainer(
                tokenizer,
                local_micro_batch_size,
                gradient_accumulation_steps,
                local_num_epochs,
                local_learning_rate,
                group_by_length,
                ddp,
                logger=logger,
            )

            logger.info("Initiating the local training of Client_{}".format(client_id))
            client.initiate_local_training()

            logger.info("Local training starts ... ")
            train_output = client.train()
            train_losses.append(train_output.training_loss)
            train_losses_weights.append(len(client.local_data["train"]))

            logger.info(
                "\nTerminating the local training of Client_{}".format(client_id)
            )
            (
                model_from_client,
                local_dataset_len_dict,
                previously_selected_clients_set,
                last_client_id,
            ) = client.terminate_local_training(
                epoch, local_dataset_len_dict, previously_selected_clients_set, selected_clients_set
            )

            model_from_client = model_from_client.cpu()
            client.model = client.model.cpu()
            model_client = model_client.cpu()
            if model_client_base is not None:
                model_client_base = model_client_base.cpu()

            del model_from_client
            del client.model
            del client
            del model_client
            if model_client_base is not None:
                del model_client_base

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        global_loss_weighted = np.average(train_losses, weights=train_losses_weights)
        #convert to torch
        global_loss = torch.tensor(global_loss_weighted)
        #save global loss
        global_loss_path = os.path.join(output_dir, str(epoch), "global_loss.pt")
        torch.save(global_loss, global_loss_path)
        logger.info(f"global_loss_weighted: {global_loss_weighted}")
        wandb.log({f"global_loss_weighted": global_loss_weighted, "epoch": epoch + 1})

        logger.info("Collecting the weights of clients and performing aggregation")
        
        model = SegmentedFedAvg(
            model,
            selected_clients_set,
            output_dir,
            local_dataset_len_dict,
            epoch,
            stacking,
            lora_r,
            heter,
            local_ranks,
            zero_padding,
            full,
            num_segments=num_segments,
            use_head_based=use_head_based_mapping,
        )

        if full == False:
            if stacking:
                config_ori.save_pretrained(
                    os.path.join(output_dir, str(epoch)),
                    load_in_8bit=True,
                    torch_dtype=torch.float16,
                    device_map=device_map,
                )
                model = PeftModel.from_pretrained(
                    model, os.path.join(output_dir, str(epoch))
                )
            else:
                config.save_pretrained(
                    os.path.join(output_dir, str(epoch)),
                    load_in_8bit=True,
                    torch_dtype=torch.float16,
                    device_map=device_map,
                )
        else:
            config = AutoConfig.from_pretrained(global_model)
            tokenizer.save_pretrained(
                os.path.join(output_dir, str(epoch)),
                load_in_8bit=True,
                torch_dtype=torch.float32,
                device_map=device_map,
            )
            config.save_pretrained(
                os.path.join(output_dir, str(epoch)),
                load_in_8bit=True,
                torch_dtype=torch.float32,
                device_map=device_map,
            )

            logger.info("save model")

        if stacking:
            model = model.merge_and_unload()
            delattr(model, 'peft_config')

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


if __name__ == "__main__":
    fl_finetune()
