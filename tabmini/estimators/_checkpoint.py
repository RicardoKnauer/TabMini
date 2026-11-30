"""Checkpoint download helpers for the model-preparation stage.

Checkpoint-based estimators (TabPFN, HyperFast) need a pretrained model file
before they can fit. The download is a *separate stage* from training: it runs
once per method, in the parent process, before any CV fold starts, so the
~100 MB download time is never charged against a fold's time budget.

The file is written atomically (temporary ``*.part`` file in the same
directory + ``os.replace``) and the transfer is verified — HTTP status,
received byte count against the advertised ``Content-Length`` (a response
that ends early is a truncated file, not a complete one), and, when a
trusted sha256 is given, the content hash — so a failed, truncated, or
error-page download can never end up at the checkpoint path and be mistaken
for a valid model. ``verify_checkpoint`` plus the ``expected_sha256``
parameter of ``download_checkpoint`` recover a corrupt cache entry with
exactly one controlled re-download, and a failed re-download never replaces
the previous file.

The module also holds the loading side of the stage:
``load_torch_checkpoint`` reads a ``torch.save`` zip checkpoint without the
transient raw-byte buffers torch's own zip reader creates, and
``shared_aware_load_state_dict`` loads a state dict that stores the same
(sub)module's parameters under several name paths — as the official HyperFast
checkpoint does, which the pinned torch (2.0.x) cannot load with a strict
``load_state_dict`` because it deduplicates shared-module parameters.
"""
import contextlib
import hashlib
import http.client
import io
import os
import pickle
import urllib.error
import urllib.request
import uuid
import warnings
import zipfile
from pathlib import Path

import numpy as np

# torch is imported lazily inside the two loading functions below so the
# module (and the wrappers that import it) work in environments where only
# the download stage is needed and torch is not installed.

__all__ = [
    "download_checkpoint",
    "load_torch_checkpoint",
    "shared_aware_load_state_dict",
    "verify_checkpoint",
]

# Checkpoint paths whose content has been verified against a trusted sha256
# earlier in this process. Re-hashing the 5 GB official HyperFast checkpoint
# once per dataset (or per fold worker on a fork, which inherits this set)
# would cost minutes; a file that matched here cannot be rewritten by
# anything in this process except a verified re-download, so the result
# stays valid for the rest of the run.
_VERIFIED_IN_PROCESS: set[str] = set()


def _sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    """The file's sha256, streamed in 1 MiB chunks (no full-file buffer)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_checkpoint(path, expected_sha256: str | None) -> bool:
    """True when ``path`` exists and its content is trusted.

    Without ``expected_sha256`` any existing file is trusted (checkpoints
    without a pinned hash keep the historical reuse behavior). With one,
    the file's sha256 must match — a mismatch is a corrupt cache entry, not
    a valid file. The hash check runs at most once per process per path
    (see ``_VERIFIED_IN_PROCESS``), so the multi-GB official checkpoints
    are hashed once per run, not once per dataset or fold.
    """
    path = Path(path)
    if not path.is_file():
        return False
    if expected_sha256 is None:
        return True
    key = str(path.resolve())
    if key in _VERIFIED_IN_PROCESS:
        return True
    try:
        ok = _sha256_of(path) == expected_sha256
    except OSError:
        return False
    if ok:
        _VERIFIED_IN_PROCESS.add(key)
    return ok


def download_checkpoint(url: str, dest, *, timeout: float = 600,
                        expected_sha256: str | None = None) -> Path:
    """Ensure the checkpoint *file* at ``dest`` is a trusted copy; download it from ``url`` if not.

    A file already at ``dest`` is reused only when it can be trusted:
    without ``expected_sha256`` any existing file is reused (a cached run
    performs no network I/O); with one the file must match it, so a corrupt
    cache entry triggers exactly one controlled re-download per call.

    The transfer itself is verified before it is committed: when the server
    advertises a ``Content-Length``, the received byte count must match it
    (a response that ends early is truncated, not complete — http clients do
    not raise on that); and when ``expected_sha256`` is given, the streamed
    sha256 of the downloaded bytes must match it. The file is written to a
    unique temporary name in the same directory (concurrent downloads to the
    same destination cannot clobber each other's temp files) and moved into
    place with ``os.replace`` after an fsync, so a failed, truncated, or
    error-page download never replaces the previous file at ``dest`` —
    valid or corrupt.

    Parameters
    ----------
    url : str
        The checkpoint's download URL.
    dest : str or Path
        The checkpoint's *file* path.
    timeout : float
        Per-socket timeout in seconds for the download.
    expected_sha256 : str or None
        The checkpoint's trusted sha256 (hex). When given, an existing file
        must match it (a mismatch is a corrupt cache: one re-download
        attempt) and the downloaded bytes are verified against it before
        they replace anything.

    Returns
    -------
    Path
        The path of the checkpoint file.

    Raises
    ------
    RuntimeError
        If the download fails (non-200 status, network error, empty or
        truncated response, sha256 mismatch) or the destination directory
        cannot be created or written to. The previous file at ``dest``, if
        any, is never replaced by a failed download.
    """
    dest = Path(dest)
    if verify_checkpoint(dest, expected_sha256):
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    # Unique per process and call: a fixed ``<dest>.part`` name would let two
    # concurrent downloads to the same destination interleave on one temp
    # file.
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    try:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                status = getattr(resp, "status", None)
                if status is None:  # pragma: no cover (older Pythons)
                    status = resp.getcode()
                if status != 200:
                    raise RuntimeError(
                        f"checkpoint download failed: HTTP status {status} for {url}"
                    )
                cl = resp.headers.get("Content-Length")
                try:
                    advertised = int(cl) if cl is not None else None
                except ValueError:
                    advertised = None
                digest = hashlib.sha256() if expected_sha256 else None
                received = 0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        received += len(chunk)
                        if digest is not None:
                            digest.update(chunk)
                    f.flush()
                    os.fsync(f.fileno())
            if received == 0:
                raise RuntimeError(
                    f"checkpoint download failed: empty response for {url}")
            if advertised is not None and received != advertised:
                # A response that ended before its advertised length: the
                # client did not raise, but the file would be a partial
                # model — reject it instead of committing it to the cache.
                raise RuntimeError(
                    f"checkpoint download failed: truncated response for "
                    f"{url} (received {received} of {advertised} advertised "
                    f"bytes)")
            if digest is not None and digest.hexdigest() != expected_sha256:
                raise RuntimeError(
                    f"checkpoint download failed: sha256 mismatch for {url} "
                    f"(expected {expected_sha256}, "
                    f"got {digest.hexdigest()})")
        except urllib.error.HTTPError as e:
            raise RuntimeError(
                f"checkpoint download failed: HTTP {e.code} for {url} "
                f"(the download source may be dead or moved)"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"checkpoint download failed (network error for {url}): {e.reason}"
            ) from e
        except http.client.HTTPException as e:
            raise RuntimeError(
                f"checkpoint download failed: truncated response for "
                f"{url} ({type(e).__name__}: {e})"
            ) from e
        except OSError as e:
            raise RuntimeError(f"checkpoint download failed for {url}: {e}") from e

        os.replace(tmp, dest)
        if expected_sha256 is not None:
            # The bytes were verified during the transfer; record the result
            # so the reuse gates later in this process do not re-hash the
            # (multi-GB) file.
            _VERIFIED_IN_PROCESS.add(str(dest.resolve()))
    except Exception:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    return dest


def load_torch_checkpoint(path) -> dict:
    """Load a zip-format ``torch.save`` checkpoint without raw multi-GB buffers.

    torch's own zip reader materializes each archive entry as one bytes
    object *before* converting it to a tensor — for the 4.8 GB HyperFast
    checkpoint that is up to 2.4 GB of transient memory on top of the state
    dict. This reads the same ``<prefix>data/<key>`` entries (the prefix is
    derived from the archive, e.g. ``archive/`` in the official HyperFast
    checkpoint) in 16 MB chunks directly into the final storages and returns
    the unpickled object (a model's state dict), so the peak memory is the
    state dict itself.

    Parameters
    ----------
    path : str or Path
        The checkpoint file written by ``torch.save`` (zip format, the
        default since torch 1.6).

    Returns
    -------
    OrderedDict
        The checkpoint's state dict (tensors on CPU).

    Raises
    ------
    RuntimeError
        If the file is not in the zip format written by ``torch.save`` or an
        archive entry is truncated.
    """
    import torch

    path = Path(path)
    with open(path, "rb") as f:
        if f.read(4) != b"PK\x03\x04":
            raise RuntimeError(
                f"{path} is not a zip-format torch.save checkpoint "
                f"(legacy unpickled files are not supported)")

    with zipfile.ZipFile(path) as z:
        # torch.save names the archive after the saved object's file name
        # (the official HyperFast checkpoint uses "archive/"); derive the
        # prefix from the entry list rather than assuming it.
        pkl_names = [n for n in z.namelist() if n.endswith("data.pkl")]
        if len(pkl_names) != 1:
            raise RuntimeError(
                f"{path} is not a torch.save checkpoint (expected exactly "
                f"one *data.pkl entry, found {len(pkl_names)})")
        prefix = pkl_names[0].rsplit("data.pkl", 1)[0]
        pkl = z.read(pkl_names[0])

        def persistent_load(saved_id):
            _, storage_type, key, _location, numel = saved_id
            dtype = (torch.uint8 if storage_type is torch.UntypedStorage
                     else storage_type.dtype)
            elem_size = torch.zeros(1, dtype=dtype).element_size()
            nbytes = numel * elem_size
            buf = torch.empty(nbytes, dtype=torch.uint8)
            with z.open(f"{prefix}data/{key}") as src:
                off = 0
                while off < nbytes:
                    chunk = src.read(min(16 << 20, nbytes - off))
                    if not chunk:
                        raise RuntimeError(
                            f"truncated archive entry {key} in {path}")
                    buf[off:off + len(chunk)] = torch.from_numpy(
                        np.frombuffer(chunk, dtype=np.uint8).copy())
                    off += len(chunk)
            return torch.storage.TypedStorage(
                wrap_storage=buf.untyped_storage(), dtype=dtype,
                _internal=True)

        unpickler = pickle.Unpickler(io.BytesIO(pkl))
        unpickler.persistent_load = persistent_load
        with warnings.catch_warnings():
            # TypedStorage is deprecated in torch 2.0.x but is exactly what
            # torch 2.0.x's own loader constructs, and the unpickling
            # machinery (_rebuild_tensor) requires its interface.
            warnings.simplefilter("ignore", category=UserWarning)
            return unpickler.load()


def shared_aware_load_state_dict(module, state_dict) -> None:
    """Load ``state_dict`` into ``module``, tolerating duplicated shared entries.

    A model that registers the same submodule instances under several name
    paths (as hyperfast's bundled model does with its middle layers) has a
    ``named_parameters()`` that deduplicates those parameters, so a strict
    ``load_state_dict`` rejects the checkpoint's duplicate entries: the
    official HyperFast checkpoint stores 25 keys while the installed model
    deduplicates to 19. This function

    * resolves every unresolved checkpoint key to the shared module's
      canonical (first-encountered) parameter name,
    * verifies each duplicated value is identical to the canonical one
      (silently degrading the model is not an option),
    * loads by aliasing (``param.data = value``) instead of copying, which
      avoids a second full copy of the state dict in memory.

    Checkpoint keys are expected in module-walk order, as ``torch.save``'s
    ``state_dict()`` produces them, so that each shared parameter's
    canonical (first) name precedes its duplicate paths; that is what makes
    the duplicate-vs-canonical verification well-defined.

    Raises
    ------
    KeyError
        If a checkpoint key cannot be resolved to a model parameter, or a
        model parameter is absent from the checkpoint.
    ValueError
        If a duplicated entry's values differ from its canonical one, or a
        value's dtype/device does not match the model parameter's.
    """
    import torch

    first_name = {}
    assigned = set()

    def walk(mod, prefix):
        for pname, param in mod._parameters.items():
            if param is None:
                continue
            first_name.setdefault(id(param), f"{prefix}{pname}")
        for name, child in mod.named_children():
            walk(child, f"{prefix}{name}.")

    def resolve(key):
        pname = key.rsplit(".", 1)[1]
        mod = module
        for part in key.rsplit(".", 1)[0].split("."):
            mod = mod._modules[part]
        return mod._parameters[pname]

    def alias(key, value):
        param = params.get(key, buffers.get(key))
        if value.dtype != param.dtype or value.device != param.device:
            raise ValueError(
                f"checkpoint entry {key} (dtype={value.dtype}, "
                f"device={value.device}) does not match the model parameter "
                f"(dtype={param.dtype}, device={param.device})")
        param.data = value
        assigned.add(first_name[id(param)])

    walk(module, "")
    params = dict(module.named_parameters())
    buffers = dict(module.named_buffers())
    for key, value in state_dict.items():
        if key in params or key in buffers:
            alias(key, value)
        else:
            try:
                param = resolve(key)
            except (KeyError, AttributeError) as e:
                raise KeyError(
                    f"cannot resolve checkpoint key to a model parameter: {key}"
                ) from e
            canon = first_name.get(id(param))
            if canon is None or (canon not in params and canon not in buffers):
                raise KeyError(
                    f"cannot resolve checkpoint key to a model parameter: {key}")
            canon_tensor = params[canon] if canon in params else buffers[canon]
            if not torch.equal(canon_tensor.data, value):
                raise ValueError(
                    f"checkpoint stores shared parameter {key} with different "
                    f"values than its canonical path {canon}")

    uncovered = [k for k in list(params) + list(buffers) if k not in assigned]
    if uncovered:
        raise KeyError(f"model parameters missing from checkpoint: {uncovered}")
