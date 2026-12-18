# Third-party licence texts

| File | Applies to |
| --- | --- |
| `surrol-MIT.txt` | SurRoL (Med-AIR@CUHK), MIT: ported tasks and `surgical_sim/learning/` (also kept beside the code as `surgical_sim/learning/LICENSE`) |
| `bullet-zlib.txt` | Bullet Physics 3.2.7, zlib: `surgical_sim/backends/contact_manifold.py` (altered port) and the cone/contact-basis formulas in `contact_geometry.py`, `motor_contact.py`, `warp_constraints.py` |
| `bullet-source.json` | Pin (URL and SHA-256) of the PyBullet 3.2.7 source archive that the Bullet-derived code follows. Bullet itself is not vendored. |
| `gpt2-Apache-2.0.txt` | Hugging Face / OpenAI GPT-2 implementation adapted in `surgical_sim/learning/sequence/gpt2.py` (also `surgical_sim/learning/sequence/LICENSE-GPT2`) |
| `threejs-MIT.txt` | three.js files vendored in `surgical_sim/studio/static/vendor/` (also `LICENSE-three.txt` there) |
| `i4h-Apache-2.0.txt` | NVIDIA i4h-physics-simulation (tag v0.10.0, commit fbbf6cf), Apache-2.0: `surgical_sim/softbody/stretch_break.py` (adapted and changed) |

The copies kept next to the code are the ones shipped as package data; the files here are the canonical, discoverable set.
