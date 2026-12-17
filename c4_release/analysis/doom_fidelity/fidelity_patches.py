#!/usr/bin/env python3
"""fidelity_patches.py -- make the E1M1 Doom port (interactive_full/doom_interactive.c, the source
of the committed image doom_interactive_level32.c4img) behave like original linuxdoom-1.10.
*[draft -- AI-written, pending review]*

  python3 fidelity_patches.py IN.c OUT.c [--only ID,ID] [--skip ID,ID] [--list]

Each patch is a list of (old, new) exact-text replacements; every `old` must occur exactly the
stated number of times (default once) or the script aborts, so a patch never applies silently to
the wrong place.  Each patch names the vanilla source it restores.  The committed source/image are
never modified; the output is a NEW program.
"""
import re
import sys
from pathlib import Path

PATCHES = {}      # id -> dict(desc=..., subs=[(old, new, count)], regex=[(pat, repl, count)])


def patch(pid, desc, subs=(), regex=()):
    PATCHES[pid] = {"desc": desc,
                    "subs": [s if len(s) == 3 else (s[0], s[1], 1) for s in subs],
                    "regex": [r if len(r) == 3 else (r[0], r[1], 1) for r in regex]}


# ---------------------------------------------------------------------------------------------
# A. Port-infrastructure defects (not signedness) found by the native frame comparison.
# ---------------------------------------------------------------------------------------------
patch("init_order",
      "c4_static_init ran r_main_static_init (finecosine = &finesine[2048]) BEFORE "
      "tables_static_init allocated finesine, so finecosine pointed at address 2048*8 and every "
      "cosine read was garbage (flats drawn as stripes, wrong movement/projection). vanilla: "
      "r_main.c `fixed_t* finecosine = &finesine[FINEANGLES/4];` is a link-time constant. "
      "Fix: run tables_static_init first.",
      subs=[("    r_main_static_init();\n    r_plane_static_init();",
             "    tables_static_init();   /* fidelity: finesine must exist before finecosine */\n"
             "    r_main_static_init();\n    r_plane_static_init();"),
            ("    st_stuff_static_init();\n    tables_static_init();\n",
             "    st_stuff_static_init();\n")])


#   The transpiler lowers a struct-valued global `T x;` to `int *x;` + `x = malloc(sizeof T)` in
#   the module's static init, but it left vanilla's `&x` as `&x` -- the address of the POINTER
#   variable, not of the struct.  Writes through it clobber the next globals; reads see garbage.
#   vanilla `&x` == the struct address == the port's `x`.  Every such global (found mechanically:
#   a global assigned from malloc in a *_static_init and used under unary &), with its use count:
ADDR_OF_STRUCT_GLOBALS = {
    "vsprsortedhead": 3,   # r_things.c vissprite_t: sorted sprite list head -> NO sprite was drawn
    "overflowsprite": 1,   # r_things.c R_NewVisSprite overflow slot
    "trace": 2,            # p_maputl.c divline_t (P_PathTraverse: shooting, use, autoaim)
    "strace": 3,           # p_sight.c divline_t (P_CheckSight: monster sight)
    "w_ready": 2, "w_health": 2, "w_armor": 2, "w_armsbg": 2, "w_faces": 2, "w_frags": 2,
    "w_message": 5, "w_title": 4, "w_chat": 6,   # st_stuff.c / hu_stuff.c widgets
    "wminfo": 2,           # g_game.c intermission struct
    "cheat_amap": 1, "cheat_ammo": 1, "cheat_ammonokey": 1, "cheat_choppers": 1, "cheat_clev": 2,
    "cheat_commercial_noclip": 1, "cheat_god": 1, "cheat_mus": 2, "cheat_mypos": 1,
    "cheat_noclip": 1,     # cheatseq_t (only reached when a cheat is typed)
}
patch("addr_of_struct_global",
      "`&g` of a malloc-lowered struct global took the address of the pointer variable; vanilla "
      "means the struct itself (r_things vsprsortedhead: all sprites lost; st_stuff widgets: "
      "status-bar %/arms/faces state overlapped; p_maputl/p_sight trace/strace divlines).",
      regex=[(r"&\s*" + n + r"\b(?!\s*\[)", n, c) for n, c in ADDR_OF_STRUCT_GLOBALS.items()])

patch("st_arms_row",
      "st_stuff.c ST_createWidgets: vanilla passes the ROW `arms[i]` of `patch_t* arms[6][2]` "
      "(a pointer to 2 patches); the port's flattened `arms[i]` read element i instead, so the "
      "ARMS panel digits never drew.",
      subs=[("\t\t\t   arms[i], (int *) &((plyr + 34))[i+1],",
             "\t\t\t   (arms + (i) * 2), (int *) &((plyr + 34))[i+1],")])

patch("spawnplayer_cards",
      "p_mobj.c P_SpawnPlayer: vanilla `if (deathmatch) for (i=0;i<NUMCARDS;i++) p->cards[i]=true;` "
      "-- the transpiler moved the for-init under the if and left the loop unconditional, reading "
      "an uninitialised i (0 on the committed stack) and giving every key card in single player.  "
      "(The `fix0` variant made i=0 explicit and kept the cards; vanilla gives none.)",
      subs=[("""    if (deathmatch)
	i=0;
    while (i<6) {
((p + 21))[i] = 1;
    i++;
    }""", """    if (deathmatch) {
	i=0;
    while (i<6) {
((p + 21))[i] = 1;
    i++;
    }
    }""")])

# ---------------------------------------------------------------------------------------------
# B. Unsigned semantics.  c4 has one 32-bit signed int type: >> is arithmetic, / % < > <= >= are
#    signed, char loads sign-extend.  vanilla's unsigned types (angle_t, unsigned, byte) are
#    restored with the port's idioms plus two helpers.
# ---------------------------------------------------------------------------------------------
HELPERS = r"""// ==== fidelity: unsigned 32-bit helpers (vanilla angle_t / unsigned arithmetic) ====
int __udiv32(int a, int b)
{
    int q; int r;
    if (b < 0) { if ((a ^ 0x80000000) >= (b ^ 0x80000000)) return 1; return 0; }
    if (a >= 0) return a / b;
    q = (((a >> 1) & 0x7fffffff) / b) << 1;
    r = a - q * b;
    if ((r ^ 0x80000000) >= (b ^ 0x80000000)) q = q + 1;
    return q;
}
int __umod32(int a, int b)
{
    return a - __udiv32(a, b) * b;
}
"""
patch("helpers", "unsigned division/modulo helpers (prelude; used by later patches)",
      subs=[("// ==== arity-matched sprintf wrappers ====\n",
             HELPERS + "// ==== arity-matched sprintf wrappers ====\n")])

patch("rsegs_iscale",
      "r_segs.c R_RenderMaskedSegRange / R_RenderSegLoop: vanilla `dc_iscale = 0xffffffffu / "
      "(unsigned)spryscale|rw_scale;` is an unsigned division; the port's 0xffffffff is -1, so "
      "-1/x == 0 and every wall/masked column was drawn with texture step 0.",
      subs=[("dc_iscale = 0xffffffff / (int)spryscale;", "dc_iscale = __udiv32(0xffffffff, spryscale);"),
            ("dc_iscale = 0xffffffff / (int)rw_scale;", "dc_iscale = __udiv32(0xffffffff, rw_scale);")])


def U(a, op, b):
    """unsigned 32-bit comparison in the port's idiom: flip the sign bit of both sides."""
    return f"((({a}) ^ 0x80000000) {op} (({b}) ^ 0x80000000))"


patch("angle_shift_mask",
      "unmasked `x = x >> 19` on an angle (vanilla angle_t >>= ANGLETOFINESHIFT is logical): "
      "P_DamageMobj thrust, P_SpawnMissile, P_Thrust (player movement), S_AdjustSoundParams. "
      "Same 4 sites as the realtime agent's doom_angle_patch.",
      subs=[("\tang = (ang) >> ((19));\n", "\tang = ((ang) >> ((19))) & 8191;\n"),
            ("    an = (an) >> ((19));\n", "    an = ((an) >> ((19))) & 8191;\n"),
            ("    angle = (angle) >> ((19));\n    \n    ((int *)(player[0]))[18]",
             "    angle = ((angle) >> ((19))) & 8191;\n    \n    ((int *)(player[0]))[18]"),
            ("    angle = (angle) >> ((19));\n\n    \n    *sep",
             "    angle = ((angle) >> ((19))) & 8191;\n\n    \n    *sep")])

patch("ucmp_hitslide", "p_map.c P_HitSlideLine `if (deltaangle > ANG180)` unsigned",
      subs=[("    if (deltaangle > 0x80000000) deltaangle = deltaangle + 0x80000000;",
             f"    if ({U('deltaangle', '>', '0x80000000')}) deltaangle = deltaangle + 0x80000000;")])

patch("ucmp_lookforplayers", "p_enemy.c P_LookForPlayers `an > ANG90 && an < ANG270` unsigned "
      "(signed: never true, so monsters always 'saw' players behind them)",
      subs=[("if (an > (0x40000000) && an < (0xc0000000))",
             f"if ({U('an', '>', '0x40000000')} && {U('an', '<', '0xc0000000')})")])

patch("ucmp_tracer", "p_enemy.c A_Tracer: 3 unsigned angle compares",
      subs=[("\tif (exact - actor[8] > 0x80000000)\n\t{",
             f"\tif ({U('exact - actor[8]', '>', '0x80000000')})\n\t{{"),
            ("\t    if (exact - actor[8] < 0x80000000)\n",
             f"\t    if ({U('exact - actor[8]', '<', '0x80000000')})\n"),
            ("\t    if (exact - actor[8] > 0x80000000)\n",
             f"\t    if ({U('exact - actor[8]', '>', '0x80000000')})\n")])

_SAWD = "angle - ((int *)(player[0]))[8]"
patch("ucmp_saw", "p_pspr.c A_Saw: unsigned compares; vanilla's `-ANG90/20` is the UNSIGNED "
      "quotient 0xc0000000u/20 = 0x09999999 (so vanilla's first inner branch is never taken)",
      subs=[(f"    if ({_SAWD} > (0x80000000))\n", f"    if ({U(_SAWD, '>', '0x80000000')})\n"),
            (f"\tif ({_SAWD} < -(0x40000000)/20)\n", f"\tif ({U(_SAWD, '<', '0x09999999')})\n"),
            (f"\tif ({_SAWD} > (0x40000000)/20)\n", f"\tif ({U(_SAWD, '>', '0x40000000/20')})\n")])

patch("ucmp_deaththink", "p_user.c P_DeathThink: `delta < ANG5 || delta > (unsigned)-ANG5`, "
      "`delta < ANG180` unsigned",
      subs=[("\tif (delta < (((0x40000000)/18)) || delta > (int)-(((0x40000000)/18)))",
             f"\tif ({U('delta', '<', '(0x40000000)/18')} || {U('delta', '>', '-((0x40000000)/18)')})"),
            ("\telse if (delta < (0x80000000))", f"\telse if ({U('delta', '<', '0x80000000')})")])

patch("ucmp_storewallrange", "r_segs.c R_StoreWallRange offsetangle: 4 unsigned compares "
      "(signed `offsetangle > ANG180` was true for every angle but INT_MIN: rw_offset sign/size wrong)",
      subs=[("    if (offsetangle > (0x40000000))\n\toffsetangle = (0x40000000);\n\n    distangle",
             f"    if ({U('offsetangle', '>', '0x40000000')})\n\toffsetangle = (0x40000000);\n\n    distangle"),
            ("\tif (offsetangle > (0x80000000))\n\t    offsetangle = -offsetangle;\n\n\tif (offsetangle > (0x40000000))",
             f"\tif ({U('offsetangle', '>', '0x80000000')})\n\t    offsetangle = -offsetangle;\n\n\tif ({U('offsetangle', '>', '0x40000000')})"),
            ("\tif (rw_normalangle-rw_angle1 < (0x80000000))",
             f"\tif ({U('rw_normalangle-rw_angle1', '<', '0x80000000')})")])

patch("sprite_rot", "r_things.c R_ProjectSprite: vanilla `(unsigned)… >> 29` gives rot 0..7; "
      "the arithmetic shift gave -4..-1 for half the view angles",
      subs=[("\trot = (ang-thing[8]+(int)((0x20000000)/2)*9)>>29;",
             "\trot = ((ang-thing[8]+(int)((0x20000000)/2)*9)>>29) & 7;")])

_MOA = "((int *)(plyr[0]))[8]"
patch("ucmp_stface", "st_stuff.c ST_updateFaceWidget: 4 unsigned angle compares (face direction)",
      subs=[(f"\t\tif (badguyangle > {_MOA})\n", f"\t\tif ({U('badguyangle', '>', _MOA)})\n"),
            ("\t\t    i = diffang > (0x80000000); ", f"\t\t    i = {U('diffang', '>', '0x80000000')}; "),
            ("\t\t    i = diffang <= (0x80000000); ", f"\t\t    i = {U('diffang', '<=', '0x80000000')}; "),
            ("\t\tif (diffang < (0x20000000))\n", f"\t\tif ({U('diffang', '<', '0x20000000')})\n")])

patch("ucmp_sound", "s_sound.c S_AdjustSoundParams `angle > listener->angle` unsigned (stereo sep)",
      subs=[("    if (angle > listener[8])\n", f"    if ({U('angle', '>', 'listener[8]')})\n")])

patch("slopediv", "tables.c SlopeDiv(unsigned num, unsigned den): unsigned compare, shift and "
      "division (num<<3 exceeds 2^31 for |coordinates| >= 2^28)",
      subs=[("    if (den < 512)\n\treturn (2048);\n\n    ans = (num<<3)/(den>>8);\n\n    return ans <= (2048) ? ans : (2048);",
             f"    if ({U('den', '<', '512')})\n\treturn (2048);\n\n    ans = __udiv32(num<<3, (den>>8) & 0x00ffffff);\n\n"
             f"    return {U('ans', '<=', '2048')} ? ans : (2048);")])

patch("ucmp_rangechecks", "RANGECHECK guards `(unsigned)x >= N` (negative values must fail the "
      "check as in vanilla): r_draw dc_x x4, ds_y x2, r_plane y, sprite numbers x2, P_Move movedir",
      subs=[("if ((int)dc_x >= (320)", f"if ({U('dc_x', '>=', '320')}", 4),
            ("|| (int)ds_y>(200))", f"|| {U('ds_y', '>', '200')})", 2),
            ("|| (int)y>viewheight)", f"|| {U('y', '>', 'viewheight')})"),
            ("if ((int)thing[9] >= numsprites)", f"if ({U('thing[9]', '>=', 'numsprites')})"),
            ("if ( (int)((int *)(psp[0]))[0] >= numsprites)", f"if ( {U('((int *)(psp[0]))[0]', '>=', 'numsprites')})"),
            ("    if ((int)actor[28] >= 8)\n", f"    if ({U('actor[28]', '>=', '8')})\n")])

# ---------------------------------------------------------------------------------------------
# C. Struct-pointer differences: C divides by the struct size; the port's int* difference counts
#    words (sizeof(int) is the stride), so it must divide by the struct's word count.
# ---------------------------------------------------------------------------------------------
patch("ptrdiff_struct",
      "p_mobj.c P_XYMovement `(unsigned)((mo->state - states) - S_PLAY_RUN1) < 4` (state_t = 7 "
      "words: the player's run animation was never stopped); p_floor.c EV_DoFloor "
      "`side->sector - sectors` (sector_t = 24 words); p_inter.c P_KillMobj frags[player - players] "
      "(player_t = 74 words).  (G_DeathMatchSpawnPlayer's deathmatch_p is a char* stepped by 10 bytes "
      "against an int* array: deathmatch-only, not reachable in this single-player build; listed only)",
      subs=[("\tif ( player&&(int)((((int *)(player[0]))[25] - states)- 150) < 4)",
             f"\tif ( player&&{U('((((int *)(player[0]))[25] - states) / 7)- 150', '<', '4')})"),
            ("if (((int *)((getSide(secnum,i,0))))[5]-sectors == secnum)",
             "if (((((int *)((getSide(secnum,i,0))))[5]-sectors) / 24) == secnum)"),
            ("((((int *)(source[33])) + 28))[target[33]-players]++;",
             "((((int *)(source[33])) + 28))[(target[33]-players) / 74]++;"),
            ("((((int *)(target[33])) + 28))[target[33]-players]++;",
             "((((int *)(target[33])) + 28))[(target[33]-players) / 74]++;")])

# ---------------------------------------------------------------------------------------------
# D. Gameplay deviations injected by the port's own assembly (assemble_interactive.py) that
#    vanilla does not have.  Removed so the authentic chains run.
# ---------------------------------------------------------------------------------------------
patch("no_inline_fire",
      "assemble_interactive 5g.3 fired an extra pistol hitscan on every fire-button edge inside "
      "P_PlayerThink (`if (cmd.buttons & BT_ATTACK) { attackdown latch; P_BulletSlope; "
      "P_GunShot }`), because the psprite state machine 'was not ticking' then.  It ticks now "
      "(A_WeaponReady -> P_FireWeapon -> S_PISTOL1 -> A_FirePistol), so the hack fired twice "
      "and 4 tics early, and clobbered player->attackdown.  vanilla p_user.c has no such code.",
      subs=[("""    if ((player + 2)[5] & 1) {
	if (player[51] == 0) {
	    player[51] = 1;
	    P_BulletSlope (player[0]);
	    P_GunShot (player[0], (player[54]) == 0);
	    S_StartSound (player[0], 1);
	}
    } else { player[51] = 0; }
""", "")])

patch("no_dbg_emit",
      "assemble_interactive 5g.4 printed a `PST ...` debug line (and malloc/free'd a buffer) "
      "every tic from P_Ticker; vanilla prints nothing.  Frames are unaffected; removed so the "
      "program's output is vanilla's.",
      subs=[("    P_RespawnSpecials ();\n    __dbg_player_state ();", "    P_RespawnSpecials ();")])


def apply(src, ids):
    log = []
    for pid in ids:
        p = PATCHES[pid]
        for old, new, cnt in p["subs"]:
            n = src.count(old)
            if n != cnt:
                raise SystemExit(f"patch {pid}: expected {cnt} occurrence(s), found {n}: {old[:80]!r}")
            src = src.replace(old, new)
        for pat, repl, cnt in p["regex"]:
            src, n = re.subn(pat, repl, src)
            if n != cnt:
                raise SystemExit(f"patch {pid}: regex expected {cnt} match(es), found {n}: {pat[:80]!r}")
        log.append(pid)
    return src, log


def main():
    a = sys.argv[1:]
    if "--list" in a:
        for k, v in PATCHES.items():
            print(f"{k}: {v['desc']}")
        return
    inp, out = Path(a[0]), Path(a[1])
    ids = list(PATCHES)
    if "--only" in a:
        ids = a[a.index("--only") + 1].split(",")
    if "--skip" in a:
        sk = set(a[a.index("--skip") + 1].split(","))
        ids = [i for i in ids if i not in sk]
    src, log = apply(inp.read_text(encoding="latin-1"), ids)
    out.write_text(src, encoding="latin-1")
    print(f"applied {len(log)} patch(es): {','.join(log)} -> {out}")


if __name__ == "__main__":
    main()
