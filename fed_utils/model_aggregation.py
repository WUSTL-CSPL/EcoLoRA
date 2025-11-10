from peft import (
    set_peft_model_state_dict,
)
import torch
import os
from torch.nn.functional import normalize
from torch.nn import ZeroPad2d

from .segment_utils import (
    get_lora_layer_mapping,
    get_head_based_lora_mapping,
    assign_segments_to_clients,
    get_segment_client_groups,
    should_update_layer
)

def FedAvg(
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
):
    weights_array = normalize(
        torch.tensor(
            [local_dataset_len_dict[client_id] for client_id in selected_clients_set],
            dtype=torch.float32,
        ),
        p=1,
        dim=0,
    )

    for k, client_id in enumerate(selected_clients_set):
        single_output_dir = os.path.join(
            output_dir,
            str(epoch),
            "local_output_{}".format(client_id),
            "pytorch_model.bin",
        )
        single_weights = torch.load(single_output_dir, map_location="cpu")
        
        x = 0
        if full:
            if k == 0:
                weighted_single_weights = single_weights
                for key in weighted_single_weights.keys():
                    weighted_single_weights[key] = weighted_single_weights[key] * (
                        weights_array[k]
                    )
            else:
                for key in single_weights.keys():
                    weighted_single_weights[key] += single_weights[key] * (
                        weights_array[k]
                    )

        else:
            if stacking:
                if zero_padding:
                    max_lora = max(local_ranks)
                    if k == 0:
                        weighted_single_weights = single_weights
                        for key in weighted_single_weights.keys():
                            if single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(
                                    padding=(0, 0, 0, max_lora - local_ranks[client_id])
                                )
                                weighted_single_weights[key] = pad(
                                    weighted_single_weights[key]
                                ) * (weights_array[k])
                            elif single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(
                                    padding=(0, max_lora - local_ranks[client_id], 0, 0)
                                )
                                weighted_single_weights[key] = pad(
                                    weighted_single_weights[key]
                                ) * (weights_array[k])
                    else:
                        for key in single_weights.keys():
                            if single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(
                                    padding=(0, 0, 0, max_lora - local_ranks[client_id])
                                )
                                single_weights[key] = pad(single_weights[key]) * (
                                    weights_array[k]
                                )
                                weighted_single_weights[key] += single_weights[key]
                            elif single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(
                                    padding=(0, max_lora - local_ranks[client_id], 0, 0)
                                )
                                single_weights[key] = pad(single_weights[key]) * (
                                    weights_array[k]
                                )
                                weighted_single_weights[key] += single_weights[key]

                else:
                    if k == 0:
                        weighted_single_weights = single_weights
                        for key in weighted_single_weights.keys():
                            if heter:
                                x += 1
                                if (
                                    weighted_single_weights[key].shape[0]
                                    == local_ranks[client_id]
                                ):
                                    weighted_single_weights[key] = (
                                        weighted_single_weights[key]
                                        * (weights_array[k] * 1)
                                    )
                            else:
                                if weighted_single_weights[key].shape[0] == lora_r:
                                    weighted_single_weights[key] = (
                                        weighted_single_weights[key]
                                        * (weights_array[k] * 1)
                                    )

                    else:
                        for key in single_weights.keys():
                            if heter:
                                x += 1
                                if (
                                    single_weights[key].shape[0]
                                    == local_ranks[client_id]
                                ):
                                    new = [
                                        weighted_single_weights[key],
                                        single_weights[key] * (weights_array[k]) * 1,
                                    ]
                                    weighted_single_weights[key] = torch.cat(new, dim=0)
                            else:
                                if single_weights[key].shape[0] == lora_r:
                                    new = [
                                        weighted_single_weights[key],
                                        single_weights[key] * (weights_array[k]) * 1,
                                    ]
                                    weighted_single_weights[key] = torch.cat(new, dim=0)

                            if heter:
                                if (
                                    single_weights[key].shape[1]
                                    == local_ranks[client_id]
                                ):
                                    new = [
                                        weighted_single_weights[key],
                                        single_weights[key],
                                    ]
                                    weighted_single_weights[key] = torch.cat(new, dim=1)
                            else:
                                if single_weights[key].shape[1] == lora_r:
                                    new = [
                                        weighted_single_weights[key],
                                        single_weights[key],
                                    ]
                                    weighted_single_weights[key] = torch.cat(new, dim=1)

            else:
                if zero_padding:
                    max_lora = max(local_ranks)
                    if k == 0:
                        weighted_single_weights = single_weights
                        for key in weighted_single_weights.keys():
                            if single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(
                                    padding=(0, 0, 0, max_lora - local_ranks[client_id])
                                )
                                weighted_single_weights[key] = pad(
                                    weighted_single_weights[key]
                                ) * (weights_array[k])
                            elif single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(
                                    padding=(0, max_lora - local_ranks[client_id], 0, 0)
                                )
                                weighted_single_weights[key] = pad(
                                    weighted_single_weights[key]
                                ) * (weights_array[k])
                    else:
                        for key in single_weights.keys():
                            if single_weights[key].shape[0] == local_ranks[client_id]:
                                pad = ZeroPad2d(
                                    padding=(0, 0, 0, max_lora - local_ranks[client_id])
                                )
                                single_weights[key] = pad(single_weights[key]) * (
                                    weights_array[k]
                                )
                                weighted_single_weights[key] += single_weights[key]
                            elif single_weights[key].shape[1] == local_ranks[client_id]:
                                pad = ZeroPad2d(
                                    padding=(0, max_lora - local_ranks[client_id], 0, 0)
                                )
                                single_weights[key] = pad(single_weights[key]) * (
                                    weights_array[k]
                                )
                                weighted_single_weights[key] += single_weights[key]
                else:
                    if k == 0:
                        weighted_single_weights = {
                            key: single_weights[key] * (weights_array[k])
                            for key in single_weights.keys()
                        }
                    else:
                        weighted_single_weights = {
                            key: weighted_single_weights[key]
                            + single_weights[key] * (weights_array[k])
                            for key in single_weights.keys()
                        }

    if stacking:
        torch.save(
            weighted_single_weights,
            os.path.join(output_dir, str(epoch), "adapter_model.bin"),
        )
    elif full:
        torch.save(
            weighted_single_weights,
            os.path.join(output_dir, str(epoch), "pytorch_model.bin"),
        )
        model.load_state_dict(weighted_single_weights)
    else:
        torch.save(
            weighted_single_weights,
            os.path.join(output_dir, str(epoch), "adapter_model.bin"),
        )
        set_peft_model_state_dict(model, weighted_single_weights, "default")
    return model


def SegmentedFedAvg(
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
    num_segments=3,
    use_head_based=True,
    old_weights=None
):
    # Get mapping function based on strategy  
    if use_head_based:
        mapping_fn = get_head_based_lora_mapping(model, num_segments)
    else:
        mapping_fn = get_lora_layer_mapping(model, num_segments)

    # Assign segments to clients
    segment_assignments = assign_segments_to_clients(num_segments, list(selected_clients_set), epoch)
    segment_groups = get_segment_client_groups(segment_assignments, num_segments)
    
    first_client = next(iter(selected_clients_set))
    first_weights = torch.load(os.path.join(output_dir, str(epoch), 
                             f"local_output_{first_client}/pytorch_model.bin"))
    weighted_single_weights = {key: torch.zeros_like(value) for key, value in first_weights.items()}
    data_counts = {key: 0 for key in first_weights.keys()}
    
    for segment_id in range(num_segments):
        clients_in_segment = segment_groups[segment_id]
        if not clients_in_segment:
            continue
    
        # Calculate weights for this segment's clients
        segment_weights = torch.tensor([local_dataset_len_dict[cid] for cid in clients_in_segment],
                                     dtype=torch.float32)
        segment_weights = segment_weights / segment_weights.sum()
    
        for idx, client_id in enumerate(clients_in_segment):
            single_output_dir = os.path.join(
                output_dir,
                str(epoch),
                "local_output_{}".format(client_id),
                "pytorch_model.bin",
            )
            single_weights = torch.load(single_output_dir)
            
            for key in single_weights.keys():
                if should_update_layer(key, single_weights[key].shape, 
                                            segment_id, mapping_fn, use_head_based):
                    weighted_single_weights[key] += single_weights[key] * segment_weights[idx]
                    data_counts[key] += local_dataset_len_dict[client_id]            
    
    # Save aggregated weights
    if stacking:
        torch.save(weighted_single_weights, os.path.join(output_dir, str(epoch), "adapter_model.bin"))
    elif full:
        torch.save(weighted_single_weights, os.path.join(output_dir, str(epoch), "pytorch_model.bin"))
        model.load_state_dict(weighted_single_weights)
    else:
        torch.save(weighted_single_weights, os.path.join(output_dir, str(epoch), "adapter_model.bin"))
        set_peft_model_state_dict(model, weighted_single_weights, "default")

    return model