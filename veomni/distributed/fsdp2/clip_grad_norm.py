import itertools
import math
from typing import List

import torch
import torch.distributed as dist
from torch.distributed._tensor import DTensor

from ...utils.device import get_device_type
from ...utils.logging import get_logger
from ..parallel_state import get_parallel_state


logger = get_logger(__name__)


def clip_grad_norm(
    model, max_norm: float, norm_type: float = 2.0, error_if_nonfinite: bool = False, foreach: bool | None = None
) -> torch.Tensor:
    if hasattr(model, "_extra_parallel_param_groups"):
        return extra_parallel_fsdp2_clip_grad_norm(
            model,
            max_norm,
            norm_type=norm_type,
            error_if_nonfinite=error_if_nonfinite,
            foreach=foreach,
        )

    if getattr(model, "_fsdp_cpu_offload_enabled", False):
        return _cpu_offload_fsdp2_clip_grad_norm(
            model,
            max_norm,
            norm_type=norm_type,
            error_if_nonfinite=error_if_nonfinite,
            foreach=foreach,
        )

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm,
        norm_type=norm_type,
        error_if_nonfinite=error_if_nonfinite,
        foreach=foreach,
    )
    if isinstance(grad_norm, DTensor):
        grad_norm = grad_norm.full_tensor()
    return grad_norm


def _active_redundant_grad_row_masks() -> dict[int, tuple[bool, bool, torch.Tensor] | torch.Tensor]:
    from ..moe.hiermoe import (
        get_hiermoe_redundant_grad_norm_device_masks,
        get_hiermoe_redundant_grad_norm_masks,
    )

    device_masks = get_hiermoe_redundant_grad_norm_device_masks()
    if device_masks:
        return device_masks
    return get_hiermoe_redundant_grad_norm_masks()


def _resolve_grad_row_mask(
    mask_entry: tuple[bool, bool, torch.Tensor] | torch.Tensor,
    device: torch.device,
) -> tuple[bool, bool, torch.Tensor]:
    if isinstance(mask_entry, tuple):
        has_any, has_all, mask_f32 = mask_entry
        if mask_f32.device != device:
            mask_f32 = mask_f32.to(device=device, dtype=torch.float32, non_blocking=True)
        return has_any, has_all, mask_f32
    mask_detached = mask_entry.detach()
    has_any = bool(mask_detached.any().item())
    has_all = bool(mask_detached.all().item())
    mask_f32 = (
        mask_detached.to(device=device, dtype=torch.float32)
        if (has_any and not has_all)
        else mask_detached
    )
    return has_any, has_all, mask_f32


def _fsdp_grad_norm_reduce_groups(ps) -> List[tuple[str, dist.ProcessGroup | None]]:
    """Return process groups that own distinct FSDP gradient shards."""
    if ps.dp_mode != "fsdp2":
        return []
    if not ps.dp_replicate_enabled:
        return [("fsdp", ps.fsdp_group)]
    # In HSDP, replicas already hold equivalent gradients after backward; reduce
    # only across the shard side of the FSDP mesh.
    if ps.dp_shard_sp_enabled:
        # When SP participates in FSDP sharding, the shard group is dp_shard_sp.
        return [("fsdp_shard_sp", ps.dp_shard_sp_group)]
    if ps.dp_shard_size > 1:
        return [("fsdp_shard", ps.dp_shard_group)]
    return []


@torch.no_grad()
def _cpu_offload_fsdp2_clip_grad_norm(
    model, max_norm: float, norm_type: float = 2.0, error_if_nonfinite: bool = False, foreach: bool | None = None
) -> torch.Tensor:
    ps = get_parallel_state()
    params = [p for p in model.parameters() if p.grad is not None]
    grad_row_masks = _active_redundant_grad_row_masks()
    total_norm_or_pth_sum = _fsdp2_reduce_group(
        params=params,
        norm_type=norm_type,
        reduce_groups=_fsdp_grad_norm_reduce_groups(ps),
        grad_row_masks=grad_row_masks or None,
    )
    total_norm = _finalize_total_norm(total_norm_or_pth_sum, norm_type)
    _raise_if_nonfinite(total_norm, norm_type, error_if_nonfinite)

    torch.nn.utils.clip_grads_with_norm_(params, max_norm, total_norm, foreach=foreach)

    return total_norm


@torch.no_grad()
def extra_parallel_fsdp2_clip_grad_norm(
    model, max_norm: float, norm_type: float = 2.0, error_if_nonfinite: bool = False, foreach: bool | None = None
) -> torch.Tensor:
    """
    ExtraParallel-aware gradient clipping for composable FSDP2:

    - Compute local norms for non-ExtraParallel and ExtraParallel parameter groups separately.
    - For finite p: sum p-th powers across the appropriate groups, then take 1/p.
      • non-ExtraParallel: all-reduce over FSDP group.
      • ExtraParallel: all-reduce over Para-FSDP (e.g. ep_fsdp, emb_fsdp) group, then over Para (e.g. ep, emb) group.
    - For inf-norm: take elementwise MAX with the same reduction groups (MAX).
    - Use a single global clip coefficient for both groups.
    """
    ps = get_parallel_state()
    grad_row_masks = _active_redundant_grad_row_masks() or None
    extra_parallel_group = {
        para: ps.extra_parallel_group(para) if ps.extra_parallel_enabled(para) else None
        for para in ps.extra_parallel_names
    }
    # For Para (e.g. ep, emb) params sharded by FSDP2 along hidden dimension
    extra_parallel_fsdp_group = {
        para: ps.extra_parallel_fsdp_device_mesh[para][f"{para}_fsdp"].get_group()
        if ps.extra_parallel_enabled(para) and ps.extra_parallel_fsdp_device_mesh[para] is not None
        else None
        for para in ps.extra_parallel_names
    }

    # ``LoraSharedExperts`` Mode-2 LoRA params live on the same inner ``ep_fsdp``
    # FSDP mesh as the EP-sharded base experts (the optimizer cannot place them
    # in the ``non_extra_parallel`` bucket without crossing meshes — see the
    # comment near ``_ep_replicated_lora_param_ids`` in
    # ``veomni/optim/optimizer.py``), but they are *replicated* across the EP
    # group rather than EP-sliced. Including them in the EP-mesh all-reduce path
    # below would sum their squared norms once per EP rank, inflating the global
    # grad norm by ~``sqrt(ep_size)`` for the shared-LoRA bucket and breaking
    # EP=1/EP=N grad-norm parity. Split them off into a separate
    # ``extra_parallel_replicated_params`` bucket whose reduction skips the
    # ``ep`` group (only the ``ep_fsdp`` reduction stays — that one is a no-op
    # at ``ep_fsdp_size=1`` but is the right shape if it grows in the future).
    ep_replicated_ids: set[int] = getattr(model, "_ep_replicated_lora_param_ids", set())
    extra_parallel_params = {
        para: [
            p
            for p in model._extra_parallel_param_groups.get(para, [])
            if p.grad is not None and id(p) not in ep_replicated_ids
        ]
        for para in ps.extra_parallel_names
    }
    extra_parallel_replicated_params = {
        para: [
            p
            for p in model._extra_parallel_param_groups.get(para, [])
            if p.grad is not None and id(p) in ep_replicated_ids
        ]
        for para in ps.extra_parallel_names
    }
    non_extra_parallel_params: List[torch.nn.Parameter] = [
        p for p in model._extra_parallel_param_groups.get("non_extra_parallel", []) if p.grad is not None
    ]

    # Compute and reduce non-ExtraParallel
    non_extra_parallel_total = _fsdp2_reduce_group(
        params=non_extra_parallel_params,
        norm_type=norm_type,
        reduce_groups=_fsdp_grad_norm_reduce_groups(ps),
        grad_row_masks=grad_row_masks,
    )
    logger.debug_rank0(f"non_extra_parallel total grad norm: {non_extra_parallel_total}")

    for para in ps.extra_parallel_names:
        logger.debug_rank0(
            f"{para}_params reduces groups: {extra_parallel_fsdp_group[para]=}, {extra_parallel_group[para]=}"
        )

    # Compute and reduce ExtraParallel: first across para_fsdp (e.g. ep_fsdp, emb_fsdp), then across para (e.g. ep, emb)
    extra_parallel_total = {
        para: torch.tensor(0.0, device=torch.device(get_device_type()), dtype=torch.float32)
        for para in ps.extra_parallel_names
    }
    for para in ps.extra_parallel_names:
        if len(extra_parallel_params[para]) > 0:
            para_total = _fsdp2_reduce_group(
                params=extra_parallel_params[para],
                norm_type=norm_type,
                reduce_groups=[
                    (f"{para}_fsdp", extra_parallel_fsdp_group[para]),
                    (f"{para}", extra_parallel_group[para]),
                ],
                grad_row_masks=grad_row_masks,
            )
            extra_parallel_total[para] = para_total
            logger.debug_rank0(f"{para} total grad norm: {para_total}")

    # Replicated-across-Para subgroup (currently only Mode-2 shared LoRA on the
    # ``ep`` mesh): reduce ONLY across para_fsdp -- skipping the ``para`` (e.g.
    # ``ep``) reduction prevents double-counting since every Para rank holds the
    # same gradient.
    extra_parallel_replicated_total = {
        para: torch.tensor(0.0, device=torch.device(get_device_type()), dtype=torch.float32)
        for para in ps.extra_parallel_names
    }
    for para in ps.extra_parallel_names:
        if len(extra_parallel_replicated_params[para]) > 0:
            para_total = _fsdp2_reduce_group(
                params=extra_parallel_replicated_params[para],
                norm_type=norm_type,
                reduce_groups=[
                    (f"{para}_fsdp", extra_parallel_fsdp_group[para]),
                ],
                grad_row_masks=grad_row_masks,
            )
            extra_parallel_replicated_total[para] = para_total
            logger.debug_rank0(f"{para} replicated total grad norm: {para_total}")

    if math.isinf(norm_type):
        # ``torch.maximum`` is a 2-arg elementwise op, not variadic. Unpacking
        # ``*extra_parallel_total.values(), *extra_parallel_replicated_total.values()``
        # silently worked only when the combined dict size was 1 (single
        # ``extra_parallel_names`` entry + only one of the two buckets
        # populated). Reduce iteratively so the path holds for any number
        # of parallelism axes (``ep`` + ``emb`` + ...) and for the Mode-2
        # shared-LoRA case where both ``extra_parallel_total["ep"]`` and
        # ``extra_parallel_replicated_total["ep"]`` are populated.
        total_norm = non_extra_parallel_total
        for t in itertools.chain(extra_parallel_total.values(), extra_parallel_replicated_total.values()):
            total_norm = torch.maximum(total_norm, t)
    else:
        total_norm = _finalize_total_norm(
            non_extra_parallel_total
            + sum(extra_parallel_total.values())
            + sum(extra_parallel_replicated_total.values()),
            norm_type,
        )

    _raise_if_nonfinite(total_norm, norm_type, error_if_nonfinite)

    # Apply the same clip coefficient to all groups
    for para in ps.extra_parallel_names:
        torch.nn.utils.clip_grads_with_norm_(extra_parallel_params[para], max_norm, total_norm, foreach=foreach)
        torch.nn.utils.clip_grads_with_norm_(
            extra_parallel_replicated_params[para], max_norm, total_norm, foreach=foreach
        )
    torch.nn.utils.clip_grads_with_norm_(non_extra_parallel_params, max_norm, total_norm, foreach=foreach)

    return total_norm


def _finalize_total_norm(total_norm_or_pth_sum: torch.Tensor, norm_type: float) -> torch.Tensor:
    if math.isinf(norm_type):
        return total_norm_or_pth_sum
    return total_norm_or_pth_sum ** (1.0 / float(norm_type))


def _raise_if_nonfinite(total_norm: torch.Tensor, norm_type: float, error_if_nonfinite: bool) -> None:
    if not error_if_nonfinite:
        return
    if bool((~torch.isfinite(total_norm)).item()):
        raise RuntimeError(
            f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, "
            "so it cannot be clipped. To disable this error and scale the gradients by the non-finite norm anyway, "
            "set `error_if_nonfinite=False`"
        )


def _local_pth_sum(
    params: List[torch.nn.Parameter],
    p: float,
    grad_row_masks: dict[int, tuple[bool, bool, torch.Tensor] | torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute the local p-th norm sum, deduplicating non-canonical expert replicas when masked."""
    reduce_device = torch.device(get_device_type())
    res = torch.tensor(0.0, device=reduce_device, dtype=torch.float32)

    with torch.no_grad():
        for param in params:
            g = param.grad
            if g is None:
                continue
            if isinstance(g, DTensor):
                g = g.to_local()
            g = g.detach()

            mask_entry = None if grad_row_masks is None else grad_row_masks.get(id(param))
            if mask_entry is not None:
                has_any, has_all, mask_f32 = _resolve_grad_row_mask(mask_entry, g.device)
                if g.ndim == 0 or int(mask_f32.numel()) != int(g.shape[0]):
                    raise RuntimeError(
                        "HierMoE gradient-norm mask does not match the local expert-slot dimension: "
                        f"mask=({int(mask_f32.numel())},), grad={tuple(g.shape)}."
                    )
                if not has_any:
                    continue
                if not has_all:
                    # Static-shape per-slot FP32 row reduction avoids dynamic-shape slicing
                    # and multi-dim vector_norm stalls on Ascend NPU while releasing the
                    # single-parameter FP32 buffer immediately.
                    g_rows = g.reshape(int(g.shape[0]), -1).to(torch.float32)
                    if p == 2.0:
                        row_pth = torch.sum(torch.square(g_rows), dim=1)
                    else:
                        row_pth = torch.sum(torch.pow(torch.abs(g_rows), p), dim=1)
                    del g_rows
                    res = res + torch.sum(row_pth * mask_f32).to(device=reduce_device, dtype=torch.float32)
                    continue

            # ``dtype`` controls accumulation inside the reduction kernel. In
            # contrast, ``g.to(float32)`` creates a full-size temporary, which
            # can exceed the remaining VRAM for multi-billion-element experts.
            if g.dtype in (torch.float16, torch.bfloat16, torch.float32):
                norm = torch.linalg.vector_norm(g, ord=p, dtype=torch.float32)
            else:
                # Preserve the previous implementation's behavior for wider
                # or uncommon dtypes. The memory-sensitive training dtypes
                # above use in-kernel FP32 accumulation without this copy.
                norm = torch.linalg.vector_norm(g.to(torch.float32), ord=p)
            res = res + norm.pow(p).to(device=reduce_device, dtype=torch.float32)
    return res


def _local_max(
    params: List[torch.nn.Parameter],
    grad_row_masks: dict[int, tuple[bool, bool, torch.Tensor] | torch.Tensor] | None = None,
) -> torch.Tensor:
    reduce_device = torch.device(get_device_type())
    mx = None
    with torch.no_grad():
        for q in params:
            g = q.grad
            if g is None:
                continue
            g_local = g.to_local() if isinstance(g, DTensor) else g
            g_local = g_local.detach()
            mask_entry = None if grad_row_masks is None else grad_row_masks.get(id(q))
            if mask_entry is not None:
                has_any, has_all, mask_f32 = _resolve_grad_row_mask(mask_entry, g_local.device)
                if g_local.ndim == 0 or int(mask_f32.numel()) != int(g_local.shape[0]):
                    raise RuntimeError(
                        "HierMoE gradient-norm mask does not match the local expert-slot dimension: "
                        f"mask=({int(mask_f32.numel())},), grad={tuple(g_local.shape)}."
                    )
                if not has_any:
                    continue
                if not has_all:
                    row_max = torch.amax(torch.abs(g_local.reshape(int(g_local.shape[0]), -1)), dim=1).to(torch.float32)
                    gn = torch.max(row_max * mask_f32)
                else:
                    gn = torch.max(torch.abs(g_local)).to(torch.float32)
            else:
                gn = torch.max(torch.abs(g_local)).to(torch.float32)
            if mx is None:
                mx = torch.tensor(0.0, device=reduce_device, dtype=torch.float32)
            mx = torch.maximum(mx, gn.to(reduce_device))
    if mx is None:
        mx = torch.tensor(0.0, device=reduce_device, dtype=torch.float32)
    return mx


def _fsdp2_reduce_group(
    params: List[torch.nn.Parameter],
    norm_type: float,
    reduce_groups: List[tuple[str, dist.ProcessGroup | None]],
    grad_row_masks: dict[int, tuple[bool, bool, torch.Tensor] | torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute local group statistic and reduce over provided groups.

    For finite p, returns the globally-reduced sum of p-th powers (not the final norm).
    For inf, returns the globally-reduced max.
    """
    if math.isinf(norm_type):
        val = _local_max(params, grad_row_masks=grad_row_masks)
        for _, group in reduce_groups:
            if group is not None:
                dist.all_reduce(val, op=dist.ReduceOp.MAX, group=group)
        return val
    else:
        p = float(norm_type)
        val = _local_pth_sum(params, p, grad_row_masks=grad_row_masks)
        logger.debug_rank0(f"local total grad norm: {val}. ProcessGroups to sum {reduce_groups}")
        for name, group in reduce_groups:
            if group is not None:
                dist.all_reduce(val, op=dist.ReduceOp.SUM, group=group)
                logger.debug_rank0(f"After Sum of group {name} total grad norm is {val}")
        return val
