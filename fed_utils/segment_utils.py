from typing import List, Dict, Set

def get_lora_layer_mapping(model, num_segments: int):
    """Returns a mapping of LoRA layers to their logical segments based on layer position."""
    total_layers = model.config.num_hidden_layers
    def get_layer_info(layer_name: str) -> tuple:
        """Extract layer number and type (q_proj/v_proj) from layer name"""
        parts = layer_name.split('.')
        layer_num = -1
        layer_type = ''
        
        for i, part in enumerate(parts):
            if part == 'layers':
                layer_num = int(parts[i+1])
            elif part in ['q_proj', 'v_proj']:
                layer_type = part
                
        return layer_num, layer_type
    
    def assign_segment(layer_num: int, total_layers: int, num_segments: int) -> int:
        """Assign layer to segment based on position and type"""
        segment_size = total_layers // num_segments
        return min(layer_num // segment_size, num_segments - 1)
    
    def build_mapping(layer_name: str) -> int:
        if 'lora' not in layer_name.lower():
            return -1
            
        layer_num, layer_type = get_layer_info(layer_name)
        if layer_num == -1:
            return -1
        return assign_segment(layer_num, total_layers, num_segments)
    
    return build_mapping


def get_head_based_lora_mapping(model, num_segments: int):
    """
    Returns a mapping function that assigns LoRA parameters to segments based on attention heads.
    
    Args:
        model: The LLaMA model
        num_segments: Number of segments to divide the heads into
    """
    config = model.config
    num_heads = config.num_attention_heads     
    hidden_size = config.hidden_size        
    head_dim = hidden_size // num_heads
    
    def get_head_groups(num_heads: int, num_segments: int) -> dict:
        """Divide heads into groups, keeping adjacent heads together"""
        heads_per_segment = num_heads // num_segments
        remainder = num_heads % num_segments
        
        head_groups = {}
        start_idx = 0
        
        for segment in range(num_segments):
            # Add one extra head to some segments if division isn't even
            extra = 1 if segment < remainder else 0
            num_heads_in_segment = heads_per_segment + extra
            
            head_groups[segment] = list(range(start_idx, start_idx + num_heads_in_segment))
            start_idx += num_heads_in_segment
            
        return head_groups
    
    head_groups = get_head_groups(num_heads, num_segments)
    
    def get_segment_for_weight(param_name: str, weight_shape: tuple) -> int:
        """
        Determines which segment a LoRA weight belongs to based on its position 
        in the attention head matrix.
        """
        if 'lora' not in param_name.lower():
            return -1
        
        # Extract layer and projection type
        parts = param_name.split('.')
        layer_idx = next((int(parts[i+1]) for i, p in enumerate(parts) if p == 'layers'), -1)
        is_q_or_v = any(p in ['q_proj', 'v_proj'] for p in parts)
        
        if layer_idx == -1 or not is_q_or_v:
            return -1
            
        # For LoRA A matrix (r, hidden_size)
        if 'lora_A' in param_name:
            # Each row corresponds to a portion of a head
            row_idx = weight_shape[1] // head_dim
            for segment, heads in head_groups.items():
                if row_idx in heads:
                    return segment
                    
        # For LoRA B matrix (hidden_size, r)
        elif 'lora_B' in param_name:
            # Each column corresponds to a portion of a head
            col_idx = weight_shape[0] // head_dim
            for segment, heads in head_groups.items():
                if col_idx in heads:
                    return segment
                    
        return 0  # Default segment if no match
    
    return get_segment_for_weight


######previous logic on segment id assignment, based on the information only on this round
def assign_segments_to_clients(num_segments: int, client_ids: List[int], current_round: int) -> Dict[int, int]:
    """
    Assigns segments to clients in a cyclic manner.
    Returns a dict mapping client_id to segment_id.
    """
    assignments = {}
    num_clients = len(client_ids)
    
    for idx, client_id in enumerate(client_ids):
        # Calculate segment assignment with cyclic rotation based on round
        segment = (idx + current_round) % num_segments
        assignments[client_id] = segment
    
    return assignments


def get_segment_client_groups(segment_assignments: Dict[int, int], num_segments: int) -> Dict[int, Set[int]]:
    """
    Groups clients by their assigned segments.
    Returns a dict mapping segment_id to set of client_ids.
    """
    groups = {i: set() for i in range(num_segments)}
    for client_id, segment in segment_assignments.items():
        groups[segment].add(client_id)
    return groups


def should_update_layer(layer_name: str, layer_shape: tuple, client_segment: int, 
                       mapping_fn, is_head_based: bool = True) -> bool:
    """Determines if a given layer should be updated for a client's assigned segment."""
    if is_head_based:
        return mapping_fn(layer_name, layer_shape) == client_segment
    else:
        return mapping_fn(layer_name) == client_segment
