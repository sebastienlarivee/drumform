"""Local, controllable drum synthesis."""

RATE = 44100
FRAMES = 88200
PREROLL = 256
CLASSES = ("kick", "snare", "clap", "hat", "cymbal", "perc")


__version__ = "0.1.0.dev0"


def __getattr__(name):
    # Keep the model verifier lightweight and allow a fetch before loading torch.
    if name in ("Engine", "Hit"):
        from .engine import Engine, Hit

        return {"Engine": Engine, "Hit": Hit}[name]
    if name == "starter":
        from .prompts.settings import starter

        return starter
    raise AttributeError(name)
