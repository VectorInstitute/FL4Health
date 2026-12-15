import torch
from torch import Size, Tensor, float64, nn
from torch.linalg import vector_norm
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def get_model_dimension(model: nn.Module) -> int:
    """Return the dimension used by ``vectorize_model`` (parameters, excluding buffers)."""
    return sum(parameter.numel() for parameter in model.parameters())


def tensor_shape_to_parameter_count(tensor_shape: Size) -> int:
    """Converts tensor shape to number of tensor components."""
    return tensor_shape.numel()


def vectorize_model(model: nn.Module) -> Tensor:
    """Flatten all parameters in their registered order."""
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("DDGM requires a model with at least one parameter")
    return parameters_to_vector(parameters)


def unvectorize_model(model: nn.Module, parameter_vector: Tensor) -> nn.Module:
    """Assign a flat parameter vector back into the model's parameters."""
    if parameter_vector.dim() != 1:
        raise ValueError(f"parameter_vector must be one-dimensional, got shape {tuple(parameter_vector.shape)}")
    expected_dimension = get_model_dimension(model)
    if parameter_vector.numel() != expected_dimension:
        raise ValueError(f"parameter vector has {parameter_vector.numel()} entries, expected {expected_dimension}")
    vector_to_parameters(parameter_vector, model.parameters())
    return model


def get_model_norm(model: nn.Module, p=2) -> Tensor:
    """Finds the p-norm of the model."""
    vect = vectorize_model(model).to(float64)
    return vector_norm(vect, ord=p)


MAX_INT64_MODULUS_BITS = 62


def get_model_layer_types(model: nn.Module) -> list[torch.dtype]:
    """Return model state dtypes in serialization order."""
    return [layer.dtype for layer in model.state_dict().values()]


def change_model_dtypes(model: nn.Module, dtypes_list: list[torch.dtype]) -> nn.Module:
    """Restore model state dtypes in serialization order."""
    model_state_dict = model.state_dict()
    if len(model_state_dict) != len(dtypes_list):
        raise ValueError(f"received {len(dtypes_list)} dtypes for {len(model_state_dict)} state values")
    for index, key in enumerate(model_state_dict):
        model_state_dict[key] = model_state_dict[key].to(dtypes_list[index])

    model.load_state_dict(model_state_dict)
    return model


def get_arithmetic_modulus(bits: int) -> int:
    """Return the exact paper modulus ``m = 2**bits`` supported by signed int64 transport."""
    if not isinstance(bits, int) or isinstance(bits, bool) or not 1 <= bits <= MAX_INT64_MODULUS_BITS:
        raise ValueError(f"bits must be an integer in [1, {MAX_INT64_MODULUS_BITS}], got {bits!r}")
    return 1 << bits
