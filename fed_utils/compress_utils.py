import torch
from typing import Dict, Tuple

def is_lora_A(key: str) -> bool:
    """Check if the key corresponds to LoRA A matrix"""
    return 'lora_A' in key

def is_lora_B(key: str) -> bool:
    """Check if the key corresponds to LoRA B matrix"""
    return 'lora_B' in key

def calculate_dynamic_sparsity(initial_loss: float, current_loss: float, 
                             a_max: float, a_min: float, 
                             beta: float) -> float:
    """
    Calculate dynamic sparsity ratio based on loss values.
    
    Args:
        initial_loss: Initial global loss (l_0)
        current_loss: Current global loss (l_t)
        a_max: Maximum sparsity ratio (percentage to keep)
        a_min: Minimum sparsity ratio (percentage to keep)
        beta: Decay factor
    
    Returns:
        Current sparsity ratio (percentage to keep)
    """
    if initial_loss is None or current_loss is None:
        return a_max
    
    # Convert to tensor and ensure float32 type    
    initial_loss = torch.tensor(initial_loss, dtype=torch.float32)
    current_loss = torch.tensor(current_loss, dtype=torch.float32)
    beta = torch.tensor(beta, dtype=torch.float32)
        
    exp_term = 1 - torch.exp(-beta * (initial_loss - current_loss))
    sparsity = a_max - (a_max - a_min) * exp_term.item()  # Convert back to float
    return float(sparsity)

def top_k_sparsify_with_residual(tensor: torch.Tensor, 
                                k_percent: float, 
                                residual: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sparsify tensor by keeping only top k% values and track residual.
    
    Args:
        tensor: Input tensor
        k_percent: Percentage of values to keep (0-100)
        residual: Previous residual tensor (same shape as input)
        
    Returns:
        Tuple of (sparsified tensor, new residual)
    """
    if residual is not None:
        tensor = tensor + residual
    
    # Ensure k_percent is within valid range
    k_percent = max(0.1, min(100.0, k_percent))
        
    # Flatten tensor for easy top-k selection
    flat = tensor.abs().flatten()
    # Calculate k value
    #k = max(1, int(len(flat) * k_percent / 100))
    k = max(1, min(len(flat) - 1, int(len(flat) * k_percent / 100)))
    
    if k >= len(flat):
        # If k is too large, keep all values
        sparsified = tensor.clone()
        new_residual = torch.zeros_like(tensor)
    else:
        # Get threshold value
        threshold = flat.kthvalue(len(flat) - k)[0]
        # Create mask for values above threshold
        mask = tensor.abs() >= threshold
        
        # Calculate new residual (values not sent)
        new_residual = tensor * (~mask)
        # Apply mask to get sparsified tensor
        sparsified = tensor * mask
    
    return sparsified, new_residual

def sparsify_state_dict_with_residual(
    state_dict: Dict[str, torch.Tensor], 
    sparsity_A: float,
    sparsity_B: float,
    residuals: Dict[str, torch.Tensor] = None
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Sparsify all tensors in state dict while tracking residuals and sizes.
    """
    if residuals is None:
        residuals = {key: torch.zeros_like(val) for key, val in state_dict.items() 
                    if 'lora' in key.lower()}
    
    sparse_dict = {}
    new_residuals = {}
    
    for key, val in state_dict.items():
        if is_lora_A(key):
            sparse_val, new_residual = top_k_sparsify_with_residual(
                val, sparsity_A, residuals.get(key, torch.zeros_like(val))
            )
            sparse_dict[key] = sparse_val
            new_residuals[key] = new_residual
            
        elif is_lora_B(key):
            sparse_val, new_residual = top_k_sparsify_with_residual(
                val, sparsity_B, residuals.get(key, torch.zeros_like(val))
            )
            sparse_dict[key] = sparse_val
            new_residuals[key] = new_residual
            
        else:
            sparse_dict[key] = val
            
    return sparse_dict, new_residuals