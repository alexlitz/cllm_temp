"""Rebake defect 5: state_dict hash of the build under the current env
(REBAKE_ALU_MODE / C4_REBAKE_JMP_AX_PRESERVE) via validate.build()."""
import json
import validate

model, layout, info = validate.build()
print("EFF_HASH " + json.dumps(info))
