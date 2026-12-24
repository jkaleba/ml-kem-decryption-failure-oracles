"""Local honest-encapsulation smoke tests using standard OpenSSL ML-KEM.

The lab generates ephemeral keys and returns only aggregate diagnostics.
It is intentionally separate from the synthetic observation channel.
"""
from dataclasses import dataclass
from hmac import compare_digest
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import MappingProxyType


@dataclass(frozen=True)
class Parameters:
    k: int
    eta1: int
    eta2: int
    du: int
    dv: int
    public_key_bytes: int
    decapsulation_key_bytes: int
    ciphertext_bytes: int


KEM_PARAMETERS = MappingProxyType({
    "ML-KEM-512": Parameters(2, 3, 2, 10, 4, 800, 1632, 768),
    "ML-KEM-768": Parameters(3, 2, 2, 10, 4, 1184, 2400, 1088),
    "ML-KEM-1024": Parameters(4, 2, 2, 11, 5, 1568, 3168, 1568),
})


@dataclass(frozen=True)
class RoundtripResult:
    algorithm: str
    backend: str
    ciphertext_bytes: int
    shared_secret_bytes: int
    shared_secrets_match: bool


class KEMBackendError(RuntimeError):
    """Missing or nonfunctional OpenSSL ML-KEM backend."""


def _run(executable: str, *args: str, cwd: Path | None = None) -> str:
    try:
        proc = subprocess.run(
            [executable, *args], cwd=cwd, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise KEMBackendError(
            "Cannot run OpenSSL; install OpenSSL >=3.5 with ML-KEM support."
        ) from exc
    if proc.returncode:
        raise KEMBackendError(
            f"OpenSSL {args[0]} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def backend_version(executable: str = "openssl") -> str:
    return _run(executable, "version")


def run_roundtrip(algorithm: str = "ML-KEM-512", *,
                  executable: str = "openssl") -> RoundtripResult:
    """Generate an ephemeral keypair and verify an honestly generated ciphertext."""
    if algorithm not in KEM_PARAMETERS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    version = backend_version(executable)
    with TemporaryDirectory(prefix="mlkem-part1-") as directory:
        root = Path(directory)
        _run(executable, "genpkey", "-algorithm", algorithm, "-out", "private.pem", cwd=root)
        _run(executable, "pkey", "-in", "private.pem", "-pubout", "-out", "public.pem", cwd=root)
        _run(executable, "pkeyutl", "-encap", "-pubin", "-inkey", "public.pem",
             "-out", "ciphertext.bin", "-secret", "sender.bin", cwd=root)
        _run(executable, "pkeyutl", "-decap", "-inkey", "private.pem",
             "-in", "ciphertext.bin", "-secret", "receiver.bin", cwd=root)
        ciphertext_length = (root / "ciphertext.bin").stat().st_size
        sender = (root / "sender.bin").read_bytes()
        receiver = (root / "receiver.bin").read_bytes()
        if ciphertext_length != KEM_PARAMETERS[algorithm].ciphertext_bytes:
            raise KEMBackendError("Unexpected ciphertext length")
        if len(sender) != 32 or len(receiver) != 32:
            raise KEMBackendError("Expected two 32-byte shared secrets")
        return RoundtripResult(algorithm, version, ciphertext_length, len(sender),
                               compare_digest(sender, receiver))
