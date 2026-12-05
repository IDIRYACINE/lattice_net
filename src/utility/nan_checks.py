import torch 

def print_stats( tensor, label,print_stats=True):
    min_val = tensor.min().item()
    max_val = tensor.max().item()
    inf_count = torch.isinf(tensor).sum().item()
    nan_count = torch.isnan(tensor).sum().item()
    mean_val = tensor.mean().item()
    if(print_stats):
        print(f"{label}: min={min_val}, max={max_val},mean={mean_val} infs={inf_count}, nans={nan_count}")
    if nan_count > 0 or inf_count > 0:
        raise ValueError(f"Found {nan_count} NaNs and {inf_count} infs in {label}")
    


def where_is_the_nans(model):
    # Check for non-finite parameters
        all_gradients_are_finite = True
        for parameter_name, parameter in model.named_parameters():
            if parameter.grad is not None:
                if not parameter.grad.isfinite().all():
                    raise ValueError(f"Parameter gradient is non-finite: {parameter_name}")
            elif parameter.data is not None:
                if not parameter.data.isfinite().all():
                    raise ValueError(f"Parameter data is non-finite: {parameter_name}")