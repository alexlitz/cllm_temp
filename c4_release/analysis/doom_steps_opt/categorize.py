#!/usr/bin/env python3
"""Group an analyze.py --json profile into subsystems (steps/frame), plus pixel counts per drawer.
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md §9

    python analysis/doom_steps_opt/categorize.py --an AN.json [--pixels SPAN_PX,COL_PX]
"""
import argparse
import json
from pathlib import Path

CATS = {
    "span drawer": ["R_DrawSpan"],
    "column drawer": ["R_DrawColumn", "call_draw0"],
    "wall seg loop (+ R_GetColumn, __udiv32)": ["R_RenderSegLoop", "R_GetColumn", "__udiv32"],
    "visplanes (find/check/draw/map/make)": ["R_DrawPlanes", "R_MapPlane", "R_FindPlane", "R_CheckPlane",
                                             "R_MakeSpans", "R_ClearPlanes"],
    "frame output": ["I_FinishUpdate"],
    "fixed-point helpers": ["FixedMul", "FixedDiv2", "FixedDiv", "SlopeDiv", "c4_abs"],
    "BSP traversal + seg setup": ["R_RenderBSPNode", "R_Subsector", "R_AddLine", "R_CheckBBox",
                                  "R_ClipSolidWallSegment", "R_ClipPassWallSegment", "R_StoreWallRange",
                                  "R_PointToAngle", "R_PointToAngle2", "R_ScaleFromGlobalAngle", "R_AddSprites",
                                  "R_PointOnSide", "R_PointToDist", "R_ClearClipSegs", "R_ClearDrawSegs",
                                  "R_RenderPlayerView", "R_SetupFrame"],
    "sprites + masked": ["R_DrawSprite", "R_DrawMaskedColumn", "R_DrawVisSprite", "R_ProjectSprite",
                         "R_DrawMasked", "R_SortVisSprites", "R_RenderMaskedSegRange", "R_DrawPSprite",
                         "R_DrawPlayerSprites"],
    "status bar / patches / memcpy": ["V_DrawPatch", "V_CopyRect", "c4_memcpy", "ST_Drawer", "STlib_updateNum",
                                      "V_DrawPatchDirect", "STlib_drawNum", "ST_drawWidgets"],
    "zone / WAD access": ["Z_ChangeTag2", "W_CacheLumpNum", "__rd32", "__rd16s", "Z_Malloc", "Z_Free", "memset",
                          "__wr32", "__wr16"],
    "per-tic game logic (P_*, thinkers)": [],   # filled by prefix below
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--an", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    d = json.loads(Path(a.an).read_text())
    pf, tot = d["per_function"], d["steps_per_frame"]
    used = set()
    out = {}
    for c, fs in CATS.items():
        if not fs:
            fs = [k for k in pf if (k.startswith("P_") or k.startswith("T_") or k.startswith("A_")
                                    or k.startswith("G_") or k.startswith("EV_")) and k not in used]
        s = sum(pf.get(f, 0) for f in fs)
        used |= set(fs)
        out[c] = s
    out["other"] = sum(v for k, v in pf.items() if k not in used)
    for c, s in out.items():
        print(f"  {c:44s} {s / 1e6:7.3f}M  {100 * s / tot:5.1f}%")
    print(f"  {'total':44s} {tot / 1e6:7.3f}M")
    rest = sorted(((v, k) for k, v in pf.items() if k not in used), reverse=True)[:12]
    print("  other, largest:", ", ".join(f"{k} {v / 1e3:.0f}K" for v, k in rest))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(total=tot, cats=out), indent=1))


if __name__ == "__main__":
    main()
