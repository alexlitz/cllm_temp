#!/usr/bin/env python3
"""classify_sites.py AUDIT.json REACHED.json OUT.json [--open] -- give every unsigned-audit site a
status.  *[draft -- AI-written, pending review]*
  fixed:<patch>        changed by that fidelity patch (fidelity_patches.py)
  idiom                the port line already uses the unsigned idiom (mask / sign flip / helper)
  word-storage         u8 site whose value lives in a word slot in the port (struct field,
                       variable): no char load, no sign extension
  range:<reason>       signed and unsigned agree on every value the operands can take
  unreached            the function never ran in the validation runs (scripted 26 + 5 traces);
                       listed, not patched
  open                 none of the above (must be empty for reached sites)"""
import json, re, sys
sites = json.load(open(sys.argv[1])); reached = set(json.load(open(sys.argv[2])))

FIXED = {  # (function, classes) -> patch id
    ("P_HitSlideLine", ("shr", "cmp", "index")): "pmap_unsigned",
    ("P_AimLineAttack", ("shr", "index")): "pmap_unsigned",
    ("P_LineAttack", ("shr", "index")): "pmap_unsigned",
    ("P_DamageMobj", ("shr", "index")): "angle_shift_mask",
    ("P_SpawnMissile", ("shr", "index")): "angle_shift_mask",
    ("P_Thrust", ("shr", "index")): "angle_shift_mask",
    ("S_AdjustSoundParams", ("shr", "index")): "angle_shift_mask",
    ("S_AdjustSoundParams", ("cmp",)): "ucmp_sound",
    ("P_LookForPlayers", ("cmp",)): "ucmp_lookforplayers",
    ("A_Tracer", ("cmp",)): "ucmp_tracer",
    ("A_Saw", ("cmp",)): "ucmp_saw",
    ("P_DeathThink", ("cmp", "cast")): "ucmp_deaththink",
    ("R_StoreWallRange", ("cmp",)): "ucmp_storewallrange",
    ("R_ProjectSprite", ("shr", "cast")): "sprite_rot",
    ("ST_updateFaceWidget", ("cmp",)): "ucmp_stface",
    ("SlopeDiv", ("shr", "div", "cmp")): "slopediv",
    ("R_DrawColumn", ("cmp", "cast")): "ucmp_rangechecks",
    ("R_DrawColumnLow", ("cmp", "cast")): "ucmp_rangechecks",
    ("R_DrawFuzzColumn", ("cmp", "cast")): "ucmp_rangechecks",
    ("R_DrawTranslatedColumn", ("cmp", "cast")): "ucmp_rangechecks",
    ("R_DrawSpan", ("cmp", "cast")): "ucmp_rangechecks",
    ("R_DrawSpanLow", ("cmp", "cast")): "ucmp_rangechecks",
    ("R_DrawPSprite", ("cmp", "cast")): "ucmp_rangechecks",
    ("P_Move", ("cmp", "cast")): "ucmp_rangechecks",
    ("R_RenderMaskedSegRange", ("div", "cast")): "rsegs_iscale",
    ("R_RenderSegLoop", ("div", "cast")): "rsegs_iscale",
    ("P_XYMovement", ("cmp", "cast", "ptrdiff")): "ptrdiff_struct",
    ("EV_DoFloor", ("ptrdiff",)): "ptrdiff_struct",
    ("P_KillMobj", ("ptrdiff",)): "ptrdiff_struct",
}
SPECIFIC = {  # (file, line) -> status, for single sites inside functions with mixed sites
    ("r_plane.c", 135): "fixed:ucmp_rangechecks", ("r_things.c", 507): "fixed:ucmp_rangechecks",
    ("r_things.c", 523): "fixed:sprite_rot",
    ("m_cheat.c", 59): "fixed:cheats", ("m_cheat.c", 62): "fixed:cheats", ("m_cheat.c", 66): "fixed:cheats",
    ("m_cheat.c", 68): "fixed:cheats", ("m_cheat.c", 86): "fixed:cheats", ("m_cheat.c", 90): "fixed:cheats",
    ("m_cheat.c", 91): "fixed:cheats", ("m_cheat.c", 94): "fixed:cheats", ("m_cheat.c", 96): "fixed:cheats",
    ("p_map.c", 511): "idiom", ("p_maputl.c", 692): "idiom", ("p_sight.c", 313): "fixed:sight_sector_index", ("p_sight.c", 314): "fixed:sight_sector_index",
    ("r_plane.c", 245): "idiom", ("r_plane.c", 376): "idiom", ("r_plane.c", 378): "idiom", ("r_plane.c", 380): "idiom",
    ("r_plane.c", 382): "idiom", ("r_things.c", 796): "idiom",
    ("p_setup.c", 288): "idiom",                      # __rd16: unsigned 16-bit read
    ("r_things.c", 359): "idiom", ("r_things.c", 384): "idiom", ("r_data.c", 216): "idiom",   # (x & 255) post reads
    ("r_data.c", 279): "word-storage", ("r_data.c", 392): "word-storage",   # texturecolumnofs: int array in the port
    ("w_wad.c", 384): "replaced:the port's wad_reader.c W_CheckNumForName returns the lump index itself",
    ("hu_stuff.c", 550): "unreached:netgame chat path (inside `if (netgame)`)", ("r_things.c", 524): "fixed:sprite_rot", ("r_things.c", 525): "fixed:sprite_rot",
}
RANGE = [  # (predicate on site, reason)
    (lambda s: "sizeof" in s["vanilla"], "sizeof/struct-size division or bound: both operands small and non-negative"),
    (lambda s: "strlen" in s["vanilla"], "strlen bound: i >= 0 and lengths < 2^31"),
    (lambda s: "W_LumpLength" in s["vanilla"], "lump length / record size: non-negative, < 2^31"),
    (lambda s: s["class"] == "index" and re.search(r"fine(co)?sine\[|finetangent\[", s["vanilla"])
        and (s.get("idiom") or s["func"] in ("R_MapPlane", "R_ClearPlanes", "R_RenderSegLoop",
                                             "G_CheckSpot", "EV_Teleport", "A_Fire", "A_SkullAttack",
                                             "A_PainShootSkull", "A_Tracer", "P_SpawnPlayerMissile")),
        "table index produced by a masked >> ANGLETOFINESHIFT (in 0..8191)"),
    (lambda s: s["class"] == "index" and re.search(r"(walllights|planezlight|spritelights)\[index\]", s["vanilla"]),
        "light index = non-negative scale >> shift, clamped below 48/128"),
    (lambda s: s["class"] in ("cmp", "index") and s["func"] in ("R_MapPlane", "R_RenderSegLoop", "R_RenderMaskedSegRange")
        and "index" in s["vanilla"], "light index = non-negative scale >> shift, clamped below 48/128"),
    (lambda s: s["class"] == "index" and "viewangletox[angle" in s["vanilla"],
        "angle1/angle2 = (angle + ANG90) >> 19 after the span clip: 0..4095 (port masks the shift)"),
    (lambda s: s["func"] == "R_InstallSpriteLump", "frame = name[4]-'A', rotation = name[5]-'0': 0..28 / 0..8"),
    (lambda s: s["func"] == "R_PointToDist", "tantoangle index after FixedDiv(dy,dx)>>DBITS with dy <= dx: 0..2048"),
    (lambda s: s["func"] in ("V_CopyRect", "V_DrawPatch", "V_DrawPatchFlipped", "V_DrawBlock", "V_GetBlock"),
        "screen number is a constant 0..4 at every call (RANGECHECK guard)"),
    (lambda s: s["func"] == "W_CacheLumpNum", "lump numbers from W_GetNumForName: 0..numlumps-1 (guard only)"),
    (lambda s: s["func"] == "Z_ChangeTag2", "block->user is a pointer or NULL; VM addresses < 2^31"),
    (lambda s: s["func"] in ("R_AddLine", "R_CheckBBox") and s["class"] in ("cmp", "shr", "index"),
        "r_bsp clip compares: the port already uses the ^ 0x80000000 idiom / masked shifts"),
    (lambda s: s["func"] == "SwapLONG" or s["func"] == "SwapSHORT", "byte swap: unused on little-endian (SHORT/LONG are identity)"),
    (lambda s: s["func"] == "W_Reload" or s["func"] == "W_AddFile", "lump counters: non-negative"),
    (lambda s: s["func"] == "P_CheckSight" and "rejectmatrix" in s["vanilla"],
        "signed byte & bitnum (a single bit 1..128) has the same truth value as the unsigned byte"),
    (lambda s: s["func"] == "R_GenerateLookup" and "patchcount" in s["vanilla"],
        "patchcount[x] counts the patches covering a column: 0..texture->patchcount < 128"),
]
UNREACHED_OK = True
out = []
for s in sites:
    st = None
    key = (s["file"], s["line"])
    if key in SPECIFIC:
        st = SPECIFIC[key]
    if st is None:
        for (fn, cls), pid in FIXED.items():
            if s["func"] == fn and s["class"] in cls:
                st = f"fixed:{pid}"
    if st is None and s.get("idiom"):
        st = "idiom"
    if st is None and s["class"] == "u8" and re.search(r"\[(word-field|word-field-array|variable)\]|compound", s["detail"]):
        st = "word-storage"
    if st is None:
        for pred, why in RANGE:
            if pred(s):
                st = f"range:{why}"; break
    if st is None and s["func"] not in reached:
        st = "unreached"
    if st is None:
        st = "open"
    s["status"] = st
    s["reached"] = s["func"] in reached
    out.append(s)
json.dump(out, open(sys.argv[3], "w"), indent=1)
from collections import Counter
print(Counter(x["status"].split(":")[0] for x in out))
if "--open" in sys.argv:
    for s in out:
        if s["status"] == "open":
            print(f"{s['file']}:{s['line']} {s['func']} [{s['class']}: {s['detail'][:45]}] V: {s['vanilla'][:60]} || P{s.get('port_line')}: {(s.get('port') or '')[:70]}")
