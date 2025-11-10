import transformers
import os
from datasets import load_dataset
import copy
from collections import OrderedDict
import torch
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

from transformers import Trainer
import wandb

from .compress_utils import calculate_dynamic_sparsity, sparsify_state_dict_with_residual
from .segment_utils import get_head_based_lora_mapping, get_lora_layer_mapping, assign_segments_to_clients, should_update_layer
from typing import Optional, Dict
import math


def find_latest_local_model(output_dir: str, client_id: int, current_epoch: int) -> str:
    """
    Find the most recent local model path for a given client by searching backwards through epochs.
    
    Args:
        output_dir: Base output directory
        client_id: Client ID to search for
        current_epoch: Current epoch number
    
    Returns:
        Path to latest local model, or None if not found
    """
    for epoch in range(current_epoch - 1, -1, -1):
        path = os.path.join(output_dir, str(epoch), f"local_output_{client_id}/pytorch_model.bin")
        if os.path.exists(path):
            return path, epoch
    return None, None

class CustomTrainer(Trainer):
    def __init__(self, *args, logger=None, client_id, epoch, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom_logger = logger
        self.client_id = client_id
        self.epoch = epoch

    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        """
        Override the `log` method to use the custom logger.
        """
        if self.custom_logger:
            for key, value in logs.items():
                self.custom_logger.info(f"{key}: {value}")
                if key == "loss":
                    wandb.log(
                        {
                            f"client_{self.client_id}_loss": value,
                            "epoch": self.epoch + self.state.epoch,
                        }
                    )
                    self.custom_logger.info(f"epoch: {self.epoch+self.state.epoch}")
        else:
            super().log(logs, start_time)


class GeneralClient:
    def __init__(
        self, client_id, model, data_path, output_dir, epoch, local_client=True, num_segments=1, use_head_based=False, comm_tracker=None, enable_compress=False
    ):
        self.client_id = client_id
        self.model = model
        absolute_path = os.path.abspath(os.getcwd())

        clean_data_path = os.path.normpath(data_path)
        self.local_data_path = os.path.join(
            absolute_path, clean_data_path, "local_training_{}.json".format(self.client_id)
        )
        
        self.local_data = load_dataset("json", data_files=self.local_data_path)
        self.output_dir = output_dir
        self.local_output_dir = os.path.join(
            self.output_dir, "trainer_saved", "local_output_{}".format(self.client_id)
        )

        self.epoch = epoch
        
        self.num_segments = num_segments
        self.use_head_based = use_head_based
        self.enable_compress = enable_compress
        
        # Add compression parameters
        self.a_max_A = 95  # Maximum sparsity for A matrices
        self.a_min_A = 60
        self.beta_A = 5
        
        self.a_max_B = 95  # Maximum sparsity for B matrices
        self.a_min_B = 50
        self.beta_B = 5
        
        self.a_max_A_server = 95
        self.a_min_A_server = 80
        self.a_max_B_server = 95
        self.a_min_B_server = 70
        self.beta_server = 2
        
        self.initial_loss = None
        self.download_residuals = None
        self.comm_tracker = comm_tracker

    def preprare_local_dataset(self, generate_and_tokenize_prompt, local_val_set_size):
        if local_val_set_size > 0:
            local_train_val = self.local_data["train"].train_test_split(
                test_size=local_val_set_size, shuffle=True, seed=42
            )
            self.local_train_dataset = (
                local_train_val["train"].shuffle().map(generate_and_tokenize_prompt)
            )
            self.local_eval_dataset = (
                local_train_val["test"].shuffle().map(generate_and_tokenize_prompt)
            )
        else:
            self.local_train_dataset = (
                self.local_data["train"].shuffle().map(generate_and_tokenize_prompt)
            )
            self.local_eval_dataset = None
        self.local_val_set_size = local_val_set_size

    def build_local_trainer(
        self,
        tokenizer,
        local_micro_batch_size,
        gradient_accumulation_steps,
        local_num_epochs,
        local_learning_rate,
        group_by_length,
        ddp,
        logger=None,
    ):  
        effective_batch_size = min(local_micro_batch_size * gradient_accumulation_steps, len(self.local_train_dataset))
        actual_micro_batch_size = min(local_micro_batch_size, effective_batch_size)
        actual_gradient_accumulation = max(1, effective_batch_size // actual_micro_batch_size)
        self.train_args = transformers.TrainingArguments(
            per_device_train_batch_size=actual_micro_batch_size,
            gradient_accumulation_steps=actual_gradient_accumulation,
            warmup_steps=0,
            num_train_epochs=local_num_epochs,
            learning_rate=local_learning_rate,
            fp16=True,
            logging_steps=1,
            optim="adamw_torch",
            evaluation_strategy="steps" if self.local_val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=200 if self.local_val_set_size > 0 else None,
            save_steps=5000000,
            output_dir=self.local_output_dir,
            save_total_limit=1,
            load_best_model_at_end=True if self.local_val_set_size > 0 else False,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            dataloader_drop_last=False,
        )
        self.local_trainer = CustomTrainer(
            model=self.model,
            train_dataset=self.local_train_dataset,
            eval_dataset=self.local_eval_dataset,
            args=self.train_args,
            data_collator=transformers.DataCollatorForSeq2Seq(
                tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
            ),
            logger=logger,
            client_id=self.client_id,
            epoch=self.epoch,
        )

    def initiate_local_training(self):
        self.model.config.use_cache = False
        self.params_dict_old = copy.deepcopy(
            OrderedDict(
                (name, param.detach())
                for name, param in self.model.named_parameters()
                if "default" in name
            )
        )
        self.params_dict_new = OrderedDict(
            (name, param.detach())
            for name, param in self.model.named_parameters()
            if "default" in name
        )
        self.model.state_dict = (
            lambda instance, *_, **__: get_peft_model_state_dict(
                instance, self.params_dict_new, "default"
            )
        ).__get__(self.model, type(self.model))

    def train(self):
        return self.local_trainer.train()

    def receive_global_model(self, global_model_state, epoch):
        latest_local_path, latest_epoch = find_latest_local_model(self.output_dir, self.client_id, epoch)
                
        if self.enable_compress:
            # Load current global loss if available
            global_loss_path = os.path.join(self.output_dir, str(epoch-1), "global_loss.pt")
            current_loss = torch.load(global_loss_path) if os.path.exists(global_loss_path) else None
            
            initial_loss_path = os.path.join(self.output_dir, str(0), "global_loss.pt")
            self.initial_loss = torch.load(initial_loss_path) if os.path.exists(initial_loss_path) else None
            
            # Calculate dynamic sparsity for both A and B matrices
            sparsity_A = calculate_dynamic_sparsity(
                self.initial_loss, 
                current_loss,
                self.a_max_A_server,
                self.a_min_A_server,
                self.beta_server
            )
            
            sparsity_B = calculate_dynamic_sparsity(
                self.initial_loss, 
                current_loss,
                self.a_max_B_server,
                self.a_min_B_server,
                self.beta_server
            )
            
            compressed_global, self.download_residuals = sparsify_state_dict_with_residual(
                    global_model_state,
                    sparsity_A,
                    sparsity_B,
                    self.download_residuals
            )
            global_model_state = compressed_global
        
        if latest_local_path and latest_epoch is not None:
            staleness = epoch - latest_epoch
            staleness_scale = (math.e/2) ** (-staleness)
            normalized_scale = staleness_scale / (staleness_scale + 1)
            
            # Load local weights
            checkpoint = torch.load(latest_local_path)
            
            for key in global_model_state.keys():
                if 'lora' in key.lower():
                    global_weight = global_model_state[key]
                    local_key = key.replace('.default', '')
                    local_weight = checkpoint[local_key]
                    combined = global_weight * (1-normalized_scale) + local_weight * normalized_scale
                    global_model_state[key] = combined
                    
            del checkpoint
            torch.cuda.empty_cache()
            
            
            self.params_dict_old = OrderedDict(
                (name, param.detach()) for name, param in self.model.named_parameters() 
                if "default" in name
            )
        
        set_peft_model_state_dict(self.model, global_model_state, "default")

    def terminate_local_training(self, epoch, local_dataset_len_dict, previously_selected_clients_set, current_selected_clients_set):
        
        local_dataset_len_dict[self.client_id] = len(self.local_train_dataset)
        
        new_adapter_weight = self.model.state_dict()
        # Create a mapping between keys
        old_to_new_keys = {}
        for old_key in self.params_dict_old.keys():
            new_key = old_key.replace('.default', '')
            old_to_new_keys[old_key] = new_key
        
        updates = {}
        for old_key, new_key in old_to_new_keys.items():
            if 'lora' in old_key.lower():
                if new_key in new_adapter_weight:
                    updates[new_key] = new_adapter_weight[new_key] - self.params_dict_old[old_key]
        
        # Get the mapping function based on segmentation strategy
        if self.use_head_based:
            mapping_fn = get_head_based_lora_mapping(self.model, self.num_segments)
        else:
            mapping_fn = get_lora_layer_mapping(self.model, self.num_segments)
        
        # Get segment assignment for this client
        segment_assignments = assign_segments_to_clients(self.num_segments, list(current_selected_clients_set), epoch)
        client_segment = segment_assignments[self.client_id]
        
        # Filter updates to only include assigned segment
        segmented_updates = {}
        for key, update in updates.items():
            if should_update_layer(key, update.shape, client_segment, mapping_fn, 
                                is_head_based=self.use_head_based):
                segmented_updates[key] = update      
        
        if self.enable_compress:
            # Load current global loss
            global_loss_path = os.path.join(self.output_dir, str(epoch-1), "global_loss.pt")
            current_loss = torch.load(global_loss_path) if os.path.exists(global_loss_path) else None
            
            # Calculate dynamic sparsity for both A and B matrices
            sparsity_A = calculate_dynamic_sparsity(
                self.initial_loss, 
                current_loss,
                self.a_max_A,
                self.a_min_A,
                self.beta_A
            )
            
            sparsity_B = calculate_dynamic_sparsity(
                self.initial_loss, 
                current_loss,
                self.a_max_B,
                self.a_min_B,
                self.beta_B
            )
            
            # Sparsify the updates with different ratios for A and B
            sparse_updates, _ = sparsify_state_dict_with_residual(segmented_updates, sparsity_A, sparsity_B)
            saved_sparse_updates, _ = sparsify_state_dict_with_residual(updates, sparsity_A, sparsity_B)
            stat_updates = sparse_updates
            final_updates = saved_sparse_updates
        else:
            stat_updates = updates
            final_updates = updates
        
        # Apply sparse updates to original weights
        for new_key, update in final_updates.items():
            for old_key, mapped_new_key in old_to_new_keys.items():
                if mapped_new_key == new_key:
                    new_adapter_weight[new_key] = self.params_dict_old[old_key] + update
                    break
        
        single_output_dir = os.path.join(self.output_dir, str(epoch), 
                                        "local_output_{}".format(self.client_id))
        os.makedirs(single_output_dir, exist_ok=True)
        torch.save(new_adapter_weight, single_output_dir + "/pytorch_model.bin")
        

        older_adapter_weight = get_peft_model_state_dict(self.model, self.params_dict_old, "default")
        set_peft_model_state_dict(self.model, older_adapter_weight, "default")
        previously_selected_clients_set = previously_selected_clients_set | set({self.client_id})
        last_client_id = self.client_id

        # Save sparsity ratios for monitoring
        if self.enable_compress:
            sparsity_info = {
                'sparsity_A': sparsity_A,
                'sparsity_B': sparsity_B,
                'epoch': epoch
            }
            torch.save(sparsity_info, os.path.join(single_output_dir, "sparsity_info.pt"))

        return self.model, local_dataset_len_dict, previously_selected_clients_set, last_client_id
    