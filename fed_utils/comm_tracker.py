import os
import torch
import json
from typing import Dict, Any
import numpy as np

def convert_to_serializable(obj):
    """Convert numpy/torch types to Python native types for JSON serialization"""
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    elif isinstance(obj, (torch.Tensor,)):
        return obj.cpu().detach().numpy().tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    return obj

class CommunicationTracker:
    def __init__(self, output_dir: str, ffa: bool = False):
        self.output_dir = output_dir
        self.total_upload_params = 0
        self.total_download_params = 0
        self.ffa = ffa
        
    def track_communication(self, state_dict: Dict[str, torch.Tensor], 
                          direction: str, epoch: int, client_id: int = None):
        """
        Track communication statistics for a state dictionary.
        
        Args:
            state_dict: The state dictionary being communicated
            direction: Either 'upload' or 'download'
            epoch: Current training epoch
            client_id: Client ID if applicable
        """
        # Count non-zero parameters    
        
        ##when epoch = 0 and direction is download, we only count for matrix A, since B is zero matrix and no need for transmission
        
        if self.ffa:
            #only COUNT THE matrix B parameters
            if epoch == 0 and direction == 'download':
                nonzero_params = 0
                total_params = 0
            else:
                nonzero_params = sum(torch.count_nonzero(tensor).item()
                                    for key, tensor in state_dict.items()
                                    if 'lora_b' in key.lower())
                total_params = sum(tensor.numel() for key, tensor in state_dict.items() if 'lora_b' in key.lower())
        else:
            if epoch == 0 and direction == 'download':
                nonzero_params = sum(torch.count_nonzero(tensor).item() 
                                    for key, tensor in state_dict.items() 
                                    if 'lora_a' in key.lower())
                total_params = sum(tensor.numel() for key, tensor in state_dict.items() if 'lora_a' in key.lower())
            else:
                nonzero_params = sum(torch.count_nonzero(tensor).item() 
                            for key, tensor in state_dict.items() 
                            if 'lora' in key.lower())
                total_params = sum(tensor.numel() for key, tensor in state_dict.items() if 'lora' in key.lower())
        

        if direction == 'upload':
            self.total_upload_params += nonzero_params
        else:  # download
            self.total_download_params += nonzero_params
            
        # Create statistics dictionary
        stats = {
            'direction': direction,
            'epoch': epoch,
            'client_id': client_id,
            'total_params': total_params,
            'nonzero_params': nonzero_params,
            'cumulative_stats': {
                'total_upload_params': self.total_upload_params,
                'total_download_params': self.total_download_params,
            }
        }
        
        # Convert all values to JSON serializable types
        stats = convert_to_serializable(stats)
        
        # Save epoch-specific statistics
        epoch_dir = os.path.join(self.output_dir, str(epoch))
        os.makedirs(epoch_dir, exist_ok=True)
        
        if client_id is not None:
            filename = f"comm_stats_{direction}_client_{client_id}.json"
        else:
            filename = f"comm_stats_{direction}.json"
            
        with open(os.path.join(epoch_dir, filename), 'w') as f:
            json.dump(stats, f, indent=2)
            
        return stats