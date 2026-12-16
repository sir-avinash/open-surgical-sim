"""Location of the Warp kernel cache, overridable with SURGICAL_SIM_WARP_CACHE."""
import os
import tempfile


def warp_cache_dir():
    """Return the kernel cache directory (default: under the system temp directory)."""
    return os.environ.get('SURGICAL_SIM_WARP_CACHE') or os.path.join(tempfile.gettempdir(), 'surgical-sim-warp-cache')
