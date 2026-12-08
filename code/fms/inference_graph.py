"""Replay tensor computations with fixed shapes on a warmed CUDA stream."""

from collections import OrderedDict

import torch
from torch.nn.utils import parametrize
from torch.utils._pytree import tree_flatten, tree_unflatten


class _CapturedCall:
    def __init__(self, function, inputs, spec, chunked):
        self.inputs = tuple(value.detach().clone() if torch.is_tensor(value) else value for value in inputs)
        self.graphs = []
        self.device = next(value.device for value in inputs if torch.is_tensor(value) and value.is_cuda)
        current = torch.cuda.current_stream(self.device)
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(current)
        args = tree_unflatten(list(self.inputs), spec)
        with torch.cuda.stream(side):
            function(*args)
        current.wait_stream(side)
        if not chunked:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.output = function(*args)
            self.graphs.append(graph)
            return

        # The chunks share static optimizer buffers and always replay in order.
        # A canceled call starts again at the chunk that initializes these buffers.
        side.synchronize()
        pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()

        def boundary():
            nonlocal graph
            graph.capture_end()
            self.graphs.append(graph)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=pool)

        with torch.cuda.stream(side):
            graph.capture_begin(pool=pool)
            try:
                self.output = function(*args, capture_boundary=boundary)
            finally:
                graph.capture_end()
            self.graphs.append(graph)

    def __call__(self, inputs, check_interrupt):
        for destination, source in zip(self.inputs, inputs):
            if torch.is_tensor(destination):
                destination.copy_(source)
        for graph in self.graphs:
            graph.replay()
            if check_interrupt is not None:
                # Observe inputs received while this group ran before launching another.
                torch.cuda.current_stream(self.device).synchronize()
                check_interrupt()
        leaves, spec = tree_flatten(self.output)
        return tree_unflatten([value.clone() if torch.is_tensor(value) else value for value in leaves], spec)


class CudaReplay:
    """Cache one graph sequence for each input structure, dtype, and shape."""

    def __init__(self, function, *, chunked=False, max_variants=8):
        self.function = function
        self.chunked = chunked
        self.max_variants = max_variants
        self.graphs = OrderedDict()

    @torch.no_grad()
    def __call__(self, *args, check_interrupt=None):
        flat, spec = tree_flatten(args)
        key = str(spec), tuple(
            (value.shape, value.stride(), value.dtype, value.device) if torch.is_tensor(value)
            else (type(value), value) for value in flat
        )
        device = next(value.device for value in flat if torch.is_tensor(value) and value.is_cuda)
        with torch.cuda.device(device):
            if key not in self.graphs:
                if len(self.graphs) == self.max_variants:
                    self.graphs.popitem(last=False)
                self.graphs[key] = _CapturedCall(self.function, flat, spec, self.chunked)
            self.graphs.move_to_end(key)
            return self.graphs[key](flat, check_interrupt)


@torch.no_grad()
def materialize_frozen_weights(module):
    """Evaluate frozen low-rank parametrizations once when loading inference weights."""
    for layer in list(module.modules()):
        if not parametrize.is_parametrized(layer):
            continue
        for name in list(layer.parametrizations):
            parametrize.remove_parametrizations(layer, name, leave_parametrized=True)
