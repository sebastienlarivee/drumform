"""Small frozen networks and optional CUDA graph reuse for a serialized worker."""

from safetensors.torch import load_file
import torch


def load_network(folder, name, net, device="cpu"):
    state = load_file(str(folder / "weights" / (name + ".safetensors")))
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).to(device)


class Replay:
    """Capture one fixed-shape function, copying every changing tensor on replay.

    Own one instance per worker and process calls in order on the same stream.
    Autocast context, tensor layout and device must match the captured call.
    """

    def __init__(self, fn):
        self.fn = fn
        self.graph = None
        self.disabled = False

    def __call__(self, *args):
        device = args[0].device
        if (
            self.disabled
            or device.type != "cuda"
            or not torch.is_inference_mode_enabled()
            or any(a.device != device or a.requires_grad for a in args)
        ):
            return self.fn(*args)
        stream = torch.cuda.current_stream(device)
        key = (
            stream.cuda_stream,
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            tuple((x.shape, x.device, x.dtype) for x in args),
        )
        if self.graph is not None:
            if key != self.key:
                return self.fn(*args)
            for target, x in zip(self.static, args, strict=True):
                target.copy_(x)
            self.graph.replay()
            return self.out.clone()
        reference = self.fn(*args)
        static = tuple(a.contiguous().clone() for a in args)
        warm = torch.cuda.Stream(device=device)
        warm.wait_stream(stream)
        with torch.cuda.stream(warm):
            for _ in range(3):
                self.fn(*static)
        stream.wait_stream(warm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warm):
            out = self.fn(*static)
        graph.replay()
        if not torch.equal(out, reference):
            self.disabled = True
            return reference
        self.graph, self.key, self.static, self.out = graph, key, static, out
        return reference


class Detail:
    def __init__(self, net):
        self.net = net
        self.replay = Replay(net)

    def parameters(self):
        return self.net.parameters()

    def __call__(self, x, t, condition):
        return self.replay(x, t, condition)
