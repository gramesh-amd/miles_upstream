#!/bin/bash
# Make torch_dist checkpoint SAVES keep `mcore_data` in .metadata, so they can be resharded on load.
# Idempotent. Run in EVERY node's container, like the other megatron patches.
#
# WHY. MCoreSavePlanner.create_global_plan (strategies/torch.py ~533) stores the N-D reformulation
# shapes as an ad-hoc attribute, `metadata.mcore_data = ...`, on torch's DCP `Metadata`. The
# container's torch (filesystem.py:755, _FileSystemWriter.finish) now starts with
#   metadata = dataclasses.replace(metadata, version=CURRENT_DCP_VERSION)
# which rebuilds the object from its DECLARED dataclass fields only, so the attribute is dropped
# before pickle.dump. (FileSystemWriterAsync.finish just calls super().finish.) Hence every
# iter_*/.metadata has only planner_data/state_dict_metadata/storage_data/storage_meta/version.
# Reported as NVIDIA/Megatron-LM#2345 (torch >= 2.9).
#
# THE FIX is upstream Megatron-LM d8c6aa4c0b5d ("fix ckpt metadata", 3 days after our pinned
# 847781764): declare mcore_data as a real field of a Metadata subclass, which
# dataclasses.replace preserves. Backported verbatim here.
#
# NOTE. This only affects NEW saves. The load-side patches (patch_megatron_mcore_data.sh,
# patch_megatron_nd_same_layout.sh) stay: existing checkpoints still lack the field, and with the
# field present their fallbacks are never reached. The pickled class becomes
# megatron.core.dist_checkpointing.strategies.torch.MCoreMetadata, so unpickling .metadata needs
# megatron importable (tools/convert_torch_dist_to_hf.py maps megatron.* to a dummy class, which
# still carries the attributes it reads).
set -euo pipefail
[ -n "${MEGATRON_PATH:-}" ] || source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)/paths.sh"

F="${MEGATRON_PATH}/megatron/core/dist_checkpointing/strategies/torch.py"
[ -f "$F" ] || { echo "ERROR: $F not found" >&2; exit 1; }
if grep -q "^class MCoreMetadata(Metadata):" "$F"; then
   echo "already patched: $F"
   exit 0
fi

# Several nodes run this at once on shared storage: edit a private copy, then rename it in.
TMP="${F}.savemd.$$"
python3 - "$F" "$TMP" <<'PYEOF'
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()

old_cls = """@dataclass(frozen=True)
class MCoreSavePlan(SavePlan):"""
new_cls = """@dataclass
class MCoreMetadata(Metadata):
    \"\"\"Metadata with mcore specific data.\"\"\"

    # instella: backport of Megatron-LM d8c6aa4c0b5d. A declared field survives the
    # dataclasses.replace() in torch's FileSystemWriter.finish; an ad-hoc attribute does not.
    mcore_data: Optional[Dict[str, Dict[str, Any]]] = None  # Mcore related data about each tensor


""" + old_cls

old_set = """        metadata.mcore_data = dict(
            ChainMap(*(plan.mcore_data for plan in all_plans))  # type: ignore[arg-type]
        )
        return global_plan, metadata"""
new_set = """        mcore_data = dict(
            ChainMap(*(plan.mcore_data for plan in all_plans))  # type: ignore[arg-type]
        )
        metadata = MCoreMetadata(mcore_data=mcore_data, **vars(metadata))
        return global_plan, metadata"""

for old, new, label in ((old_cls, new_cls, "class"), (old_set, new_set, "create_global_plan")):
    if text.count(old) != 1:
        sys.exit(f"ERROR: {label} anchor not found exactly once; refusing to patch blindly")
    text = text.replace(old, new, 1)

compile(text, src, "exec")
open(dst, "w").write(text)
print("patched MCoreMetadata + create_global_plan")
PYEOF

[ -f "${F}.savemd_bak" ] || cp "$F" "${F}.savemd_bak"
mv -f "$TMP" "$F"
echo "OK: $F"
