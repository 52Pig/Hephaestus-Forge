import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from protocol_manifest import fingerprint, manifest


def test_protocol_fingerprint_is_deterministic():
    assert fingerprint() == fingerprint(dict(manifest()["protocol"]))
    assert len(fingerprint()) == 16
