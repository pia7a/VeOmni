# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import torch
import torch.distributed as dist

from .timing import (
    current_moe_timing_context,
    enter_moe_profile_range,
    exit_moe_profile_range,
    moe_timing_event,
    record_moe_timing_span,
    with_current_full_profile_phase,
)


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input, output_split_sizes, input_split_sizes):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        timing_meta = current_moe_timing_context()
        ctx._moe_timing_meta = timing_meta

        world_size = dist.get_world_size(group=group)

        if world_size == 1:
            return input

        input = input.contiguous()

        if output_split_sizes is None:
            output = torch.empty_like(input)
        else:
            output = torch.empty(size=(sum(output_split_sizes), input.size(1)), dtype=input.dtype, device=input.device)
        section = str(timing_meta.get("section") if timing_meta else "all_to_all")
        annotation = enter_moe_profile_range(
            timing_meta,
            direction="forward",
            component="all_to_all",
            section=section,
        )
        timing_start = moe_timing_event() if timing_meta is not None else None
        try:
            dist.all_to_all_single(
                output,
                input,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=group,
            )
        finally:
            timing_end = moe_timing_event() if timing_meta is not None else None
            exit_moe_profile_range(annotation)
        record_moe_timing_span(
            timing_meta,
            direction="forward",
            component="all_to_all",
            section=section,
            start_event=timing_start,
            end_event=timing_end,
        )
        return output

    @staticmethod
    def backward(ctx, *grad_output):
        timing_meta = with_current_full_profile_phase(getattr(ctx, "_moe_timing_meta", None), force=True)
        section = str(timing_meta.get("section") if timing_meta else "all_to_all")
        section = f"{section}_backward"
        annotation = enter_moe_profile_range(
            timing_meta,
            direction="backward",
            component="all_to_all",
            section=section,
        )
        timing_start = moe_timing_event() if timing_meta is not None else None
        try:
            grad_input = _AllToAll.apply(ctx.group, *grad_output, ctx.input_split_sizes, ctx.output_split_sizes)
        finally:
            timing_end = moe_timing_event() if timing_meta is not None else None
            exit_moe_profile_range(annotation)
        record_moe_timing_span(
            timing_meta,
            direction="backward",
            component="all_to_all",
            section=section,
            start_event=timing_start,
            end_event=timing_end,
        )
        return (
            None,
            grad_input,
            None,
            None,
        )


class _AllToAll_Async(torch.autograd.Function):
    @staticmethod
    def forward(ctx, group, input, output_split_sizes, input_split_sizes):
        ctx.group = group
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes

        world_size = dist.get_world_size(group=group)

        if world_size == 1:
            return input

        input = input.contiguous()

        if output_split_sizes is None:
            output = torch.empty_like(input)
        else:
            output = torch.empty(size=(sum(output_split_sizes), input.size(1)), dtype=input.dtype, device=input.device)
        async_handle = dist.all_to_all_single(
            output,
            input,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
            async_op=True,
        )
        return output, async_handle

    @staticmethod
    def backward(ctx, *grad_output, grad_async_handle):
        return (
            None,
            _AllToAll_Async.apply(ctx.group, *grad_output, ctx.input_split_sizes, ctx.output_split_sizes),
            None,
            None,
        )


def all_to_all(group, input, output_split_size=None, input_split_size=None):
    return _AllToAll.apply(group, input, output_split_size, input_split_size)


def all_to_all_async(group, input, output_split_size, input_split_size):
    return _AllToAll_Async.apply(group, input, output_split_size, input_split_size)
