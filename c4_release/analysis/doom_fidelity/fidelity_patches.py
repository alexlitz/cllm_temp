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


def patch(pid, desc, subs=(), regex=(), fn=None):
    PATCHES[pid] = {"desc": desc, "fn": fn,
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

patch("ucmp_hitslide", "p_map.c P_HitSlideLine `if (deltaangle > ANG180)` unsigned (the hand-written stand-in; superseded by pmap_vanilla + pmap_unsigned)",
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
      "(player_t = 74 words).  NB: c4 scales a difference only when BOTH operands are pointer-typed; "
      "`int - int*` is a BYTE difference, so the loaded field is cast to (int *) first.  (G_DeathMatchSpawnPlayer's deathmatch_p is a char* stepped by 10 bytes "
      "against an int* array: deathmatch-only, not reachable in this single-player build; listed only)",
      subs=[("\tif ( player&&(int)((((int *)(player[0]))[25] - states)- 150) < 4)",
             f"\tif ( player&&{U('((((int *)(((int *)(player[0]))[25])) - states) / 7)- 150', '<', '4')})"),
            ("if (((int *)((getSide(secnum,i,0))))[5]-sectors == secnum)",
             "if ((((int *)(((int *)((getSide(secnum,i,0))))[5])-sectors) / 24) == secnum)"),
            ("((((int *)(source[33])) + 28))[target[33]-players]++;",
             "((((int *)(source[33])) + 28))[(((int *)target[33])-players) / 74]++;"),
            ("((((int *)(target[33])) + 28))[target[33]-players]++;",
             "((((int *)(target[33])) + 28))[(((int *)target[33])-players) / 74]++;")])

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


# ---------------------------------------------------------------------------------------------
# E. Function-local `static` variables.  The transpiler dropped `static`: each became an
#    ordinary local, re-initialised on every call.  Restored as globals initialised once.
# ---------------------------------------------------------------------------------------------
_FS_INITS = []


def _func_span(src, header):
    """[start, end) of the function whose text starts with `header` (brace-matched; skips
    string and char literals and comments)."""
    assert src.count(header) == 1, header
    a = src.index(header)
    i = src.index("{", a)
    depth = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            q = c
            i += 1
            while src[i] != q:
                i += 2 if src[i] == "\\" else 1
        elif src.startswith("//", i):
            i = src.index("\n", i)
        elif src.startswith("/*", i):
            i = src.index("*/", i) + 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return a, i + 2
        i += 1
    raise ValueError(header)


def static_locals(func, header, vars_):
    """vars_: [(name, init_or_None, init_stmt_text_or_None)]"""
    def fn(src):
        a, b = _func_span(src, header)
        body = src[a:b]
        decls = []
        for name, init, stmt in vars_:
            d = f"\nint {name};\n"
            assert body.count(d) == 1, (func, name, body.count(d))
            body = body.replace(d, "\n", 1)
            if stmt is not None:
                assert body.count(stmt) == 1, (func, stmt)
                body = body.replace(stmt, "", 1)
            g = f"__fs_{func}_{name}"
            body = re.sub(rf"\b{name}\b", g, body)
            decls.append(f"int {g};\n")
            if init is not None:
                _FS_INITS.append(f"    {g} = {init};\n")
        src = src[:a] + "".join(decls) + body + src[b:]
        return src
    return fn


def _fs_init(src):
    body = "int __fid_static_init()\n{\n" + "".join(_FS_INITS) + "    return 0;\n}\n"
    hdr = "int c4_static_init()\n{\n"
    assert src.count(hdr) == 1
    return src.replace(hdr, body + hdr + "    __fid_static_init();\n", 1)


patch("static_display",
      "d_main.c D_Display statics (viewactivestate, menuactivestate, inhelpscreensstate, "
      "fullscreen, oldgamestate=-1, borderdrawcount): reset every call, so the back screen was "
      "refilled and the border redrawn every frame",
      fn=static_locals("D_Display", "int D_Display ()\n{", [
          ("viewactivestate", "0", "      viewactivestate = 0;\n"),
          ("menuactivestate", "0", "      menuactivestate = 0;\n"),
          ("inhelpscreensstate", "0", "      inhelpscreensstate = 0;\n"),
          ("fullscreen", "0", "      fullscreen = 0;\n"),
          ("oldgamestate", "-1", "      oldgamestate = -1;\n"),
          ("borderdrawcount", "0", None)]))

patch("static_stface",
      "st_stuff.c ST_calcPainOffset (lastcalc, oldhealth=-1) and ST_updateFaceWidget "
      "(lastattackdown=-1, priority=0) statics: face priority/rampage state was reset every tic",
      fn=lambda s: static_locals("ST_updateFaceWidget", "int ST_updateFaceWidget()\n{", [
          ("lastattackdown", "-1", "     lastattackdown = -1;\n"),
          ("priority", "0", "     priority = 0;\n")])(
          static_locals("ST_calcPainOffset", "int ST_calcPainOffset()\n{", [
              ("lastcalc", "0", None),
              ("oldhealth", "-1", "     oldhealth = -1;\n")])(s)))

patch("static_largeammo",
      "st_stuff.c ST_updateWidgets `static int largeammo = 1994;` (\"n/a\"): as a local, "
      "w_ready.num = &largeammo pointed into a dead stack frame, so the fist/chainsaw ammo field "
      "showed whatever the stack held (a \"0\" instead of blank).  (Found by the escaping-&local "
      "scan: the only such site.)",
      fn=static_locals("ST_updateWidgets", "int ST_updateWidgets()\n{", [
          ("largeammo", "1994", "     largeammo = 1994; \n")]))

patch("fs_init", "emit __fid_static_init() (initialisers of the restored statics); must run "
      "after the static_* patches", fn=_fs_init)

# ---------------------------------------------------------------------------------------------
# F. Other transpiler defects found by the native comparison.
# ---------------------------------------------------------------------------------------------
patch("st_facestride",
      "st_stuff.c: the multi-line macro `#define ST_FACESTRIDE \\\\\\n (ST_NUMSTRAIGHTFACES+"
      "ST_NUMTURNFACES+ST_NUMSPECIALFACES)` was expanded to `(\\)`, which the c4 compiler "
      "reads as 0: faces[] (ST_NUMFACES = 42) was malloc'd with 0 entries (ST_loadGraphics then wrote the 42 face "
      "patches over the following heap block), the pain offset was always 0 and the dead face "
      "index 1.  vanilla ST_FACESTRIDE = 3+2+3 = 8.",
      subs=[(" = (\\) * (((100 - health)", " = ((3)+(2)+(3)) * (((100 - health)"),
            ("st_faceindex = (((((5)*(\\)))+1));", "st_faceindex = (((((5)*((3)+(2)+(3))))+1));"),
            ("st_faceindex = (((5)*(\\)));", "st_faceindex = (((5)*((3)+(2)+(3))));"),
            # ST_NUMFACES = ST_FACESTRIDE*ST_NUMPAINFACES + ST_NUMEXTRAFACES = 8*5+2 = 42
            ("    while (i<(\\)) {", "    while (i<(((3)+(2)+(3))*(5)+(2))) {"),
            ("faces = malloc((((\\))) * sizeof(int));", "faces = malloc((((3)+(2)+(3))*(5)+(2)) * sizeof(int));")])

patch("drawsprite_clip",
      "r_things.c R_DrawSprite: vanilla `clipbot[x] = ds->sprbottomclip[x]` (a value); the port "
      "stored the ADDRESS `((int*)ds->sprbottomclip) + x`, so silhouette clipping never worked "
      "(sprites overdrew the status bar and nearer geometry).  Also: clipbot/cliptop (vanilla "
      "stack arrays) were malloc'd on every call and never freed -- now allocated once.",
      subs=[("clipbot[x] = (((int *)(ds[10])) + (x) * 1);", "clipbot[x] = ((int *)(ds[10]))[x];", 2),
            ("cliptop[x] = (((int *)(ds[9])) + (x) * 1);", "cliptop[x] = ((int *)(ds[9]))[x];", 2),
            ("    clipbot = malloc(((320)) * sizeof(int));\n    cliptop = malloc(((320)) * sizeof(int));\n",
             "    if (__fid_clipbot == 0) { __fid_clipbot = malloc(320 * sizeof(int)); "
             "__fid_cliptop = malloc(320 * sizeof(int)); }\n"
             "    clipbot = __fid_clipbot;\n    cliptop = __fid_cliptop;\n"),
            ("int R_DrawSprite (int * spr)\n{", "int *__fid_clipbot;\nint *__fid_cliptop;\nint R_DrawSprite (int * spr)\n{")])


patch("sprclip_copy",
      "r_segs.c R_StoreWallRange: vanilla `memcpy (lastopening, ceilingclip+start, "
      "2*(rw_stopx-start))` copies (rw_stopx-start) shorts; the port's openings/clip arrays are "
      "int (8-byte stride on the c4 VM), so only a quarter of the sprite clip values were copied",
      subs=[("memcpy (lastopening, ceilingclip+start, 2*(rw_stopx-start));",
             "memcpy (lastopening, ceilingclip+start, (rw_stopx-start) * sizeof(int));"),
            ("memcpy (lastopening, floorclip+start, 2*(rw_stopx-start));",
             "memcpy (lastopening, floorclip+start, (rw_stopx-start) * sizeof(int));")])


# ---------------------------------------------------------------------------------------------
# G. p_map.c.  The port linked a HAND-WRITTEN simplified p_map (assemble_interactive 5g.1:
#    PIT_CheckThing without pickups/missile impact/skull slam, P_TryMove without the dropoff
#    check and without crossing special lines, stubs P_UseLines / P_ChangeSector /
#    P_RadiusAttack / P_TeleportMove).  Replaced by the transpiler's own output for vanilla
#    p_map.c (the c4_doom byod-build link, where p_map.c links; same transpiler, same struct
#    layout), with its iterator ids remapped onto this program's call_iter1.
# ---------------------------------------------------------------------------------------------
BYOD_SRC = Path("/home/alexlitz/Documents/misc/c4_doom/.wt-byod/id_port/doom_run_transpiled.c")
BYOD_PMAP_LINES = (23885, 25098)        # `// ===== module: p_map.c =====` .. p_map_static_init
BYOD_PMAP_SHA = "2b1c94e5f162ee9ee56a651a0b4e412f39c863b4a9b4eb7b293e768b38c679ea"
_ITER_REMAP = {  # byod id -> this program's id (call_iter1)
    "P_BlockThingsIterator": {100: 113, 101: 108, 103: 114, 104: 115},
    "P_BlockLinesIterator": {102: 109},
    "P_PathTraverse": {108: 112, 109: 110, 110: 111, 111: 116},
}


def _byod_pmap():
    import hashlib
    lines = BYOD_SRC.read_text(encoding="latin-1").split("\n")
    text = "\n".join(lines[BYOD_PMAP_LINES[0] - 1:BYOD_PMAP_LINES[1]]) + "\n"
    assert hashlib.sha256(text.encode("latin-1")).hexdigest() == BYOD_PMAP_SHA, "byod p_map changed"
    # remap callback ids: the id is the last argument of the iterator call
    def remap(m):
        fn, body, idv = m.group(1), m.group(2), int(m.group(3))
        return f"{fn}{body}{_ITER_REMAP[fn][idv]}"
    text, n = re.subn(r"(P_BlockThingsIterator|P_BlockLinesIterator|P_PathTraverse)(\s*\((?:[^()]|\([^()]*\))*?,\s*)(10\d|11\d)(?=\s*\))", remap, text)
    assert n == 11, n
    return text


def _pmap_fn(src):
    a = src.index("int P_ChangeSector(){ return 0; }\n")
    b = src.index("int P_UseLines(){ return 0; }\n") + len("int P_UseLines(){ return 0; }\n")
    keep = ("int *linetarget2;\n"
            "int __dbg_xymove_calls; int __dbg_trymove_ok; int __dbg_trymove_no;\n"
            "int __dbg_fire_calls; int __dbg_puff; int __dbg_lasthit;\n"
            "int __dbg_ic; int __dbg_shoot_calls; int __dbg_line_ic;\n")
    src = src[:a] + keep + "// ===== fidelity: vanilla p_map.c (transpiled; byod-build link) =====\n" \
        + _byod_pmap() + src[b:]
    old = "    else if (id == 112) { return PTR_SlideTraverse(a); }\n"
    assert src.count(old) == 1
    src = src.replace(old, old + "    else if (id == 113) { return PIT_StompThing(a); }\n"
                      "    else if (id == 114) { return PIT_RadiusAttack(a); }\n"
                      "    else if (id == 115) { return PIT_ChangeSector(a); }\n"
                      "    else if (id == 116) { return PTR_UseTraverse(a); }\n", 1)
    hdr = "int c4_static_init()\n{\n"
    src = src.replace(hdr, hdr + "    p_map_static_init();\n", 1)
    return src


patch("pmap_vanilla", "replace the hand-written p_map stand-ins with transpiled vanilla p_map.c",
      fn=_pmap_fn)


patch("pmap_unsigned",
      "the audit's p_map.c sites in the restored vanilla p_map: P_HitSlideLine `deltaangle > "
      "ANG180` and the two `>>= ANGLETOFINESHIFT` on angle_t; P_AimLineAttack / P_LineAttack "
      "`angle >>= ANGLETOFINESHIFT` (must run after pmap_vanilla)",
      subs=[("    if (deltaangle > (0x80000000))\n\tdeltaangle = (deltaangle) + ((0x80000000));",
             f"    if ({U('deltaangle', '>', '0x80000000')})\n\tdeltaangle = (deltaangle) + ((0x80000000));"),
            ("    lineangle = (lineangle) >> ((19));\n    deltaangle = (deltaangle) >> ((19));",
             "    lineangle = ((lineangle) >> ((19))) & 8191;\n    deltaangle = ((deltaangle) >> ((19))) & 8191;"),
            ("    angle = (angle) >> ((19));\n    shootthing = t1;\n",
             "    angle = ((angle) >> ((19))) & 8191;\n    shootthing = t1;\n", 2)])


patch("rvalue_struct_assign",
      "struct assignments lowered to an assignment to an rvalue `(p + k) = (q + k)`, which the c4 "
      "compiler accepts but compiles with an unbalanced stack (the next push overwrote the "
      "caller's saved bp -> wild pc).  p_mobj.c P_RemoveMobj `itemrespawnque[iquehead] = "
      "mobj->spawnpoint` (reached by every item pickup once pickups work), P_NightmareRespawn "
      "`mo->spawnpoint = mobj->spawnpoint` (mapthing_t: the 10 packed on-disk bytes, as "
      "P_SpawnMapThing stores it), am_map.c AM_clipMline `fl->b = tmp` (fpoint_t: 2 ints)",
      subs=[("\t(itemrespawnque + (iquehead) * 5) = (mobj + 35);",
             "\tc4_memcpy((itemrespawnque + (iquehead) * 5), (mobj + 35), 10);"),
            ("    (mo + 35) = (mobj + 35);\t", "    c4_memcpy((mo + 35), (mobj + 35), 10);\t"),
            ("\t    (fl + 2) = tmp;\n", "\t    fl[2] = tmp[0]; fl[3] = tmp[1];\n")])


# ---------------------------------------------------------------------------------------------
# H. hu_lib.c.  Excluded from the port's link ("transpiler gap"): every HUlib_* was `return 0`,
#    so no message ("PICKED UP A CLIP.") was ever drawn or erased.  Hand-ported from vanilla
#    hu_lib.c in the port's dialect.  hu_textline_t keeps hu_stuff's 7-slot layout (x, y, f, sc,
#    l, len, needsupdate) except that slot 4 holds a POINTER to the 81-byte line buffer (the
#    transpiler gave the inline char[81] a single 8-byte slot).  hu_stext_t: l[4] (4 x 7 slots),
#    h@28, cl@29, on@30, laston@31; hu_itext_t: l (7 slots), lm@7, on@8, laston@9.
# ---------------------------------------------------------------------------------------------
HU_LIB = r"""
// ===== fidelity: hu_lib.c (vanilla linuxdoom-1.10, hand-ported) =====
int HUlib_clearTextLine(int *t)
{
    t[5] = 0;
    ((char *)t[4])[0] = 0;
    t[6] = 1;
    return 0;
}
int HUlib_initTextLine(int *t, int x, int y, int *f, int sc)
{
    t[0] = x;
    t[1] = y;
    t[2] = f;
    t[3] = sc;
    t[4] = malloc(81);
    HUlib_clearTextLine(t);
    return 0;
}
int HUlib_addCharToTextLine(int *t, int ch)
{
    char *l;
    if (t[5] == 80)
        return 0;
    l = (char *)t[4];
    l[t[5]] = ch;
    t[5] = t[5] + 1;
    l[t[5]] = 0;
    t[6] = 4;
    return 1;
}
int HUlib_delCharFromTextLine(int *t)
{
    if (t[5] == 0) return 0;
    t[5] = t[5] - 1;
    ((char *)t[4])[t[5]] = 0;
    t[6] = 4;
    return 1;
}
int HUlib_drawTextLine(int *l, int drawcursor)
{
    int i; int w; int x; int c; int *f; char *s; int go;
    x = l[0];
    f = (int *)l[2];
    s = (char *)l[4];
    i = 0;
    go = 1;
    while (go && i < l[5]) {
        c = toupper(s[i] & 255) & 255;
        if (c != ' ' && c >= l[3] && c <= '_') {
            w = __rd16s((char *)f[c - l[3]], 0);
            if (x + w > 320)
                go = 0;
            else {
                V_DrawPatchDirect(x, l[1], 0, f[c - l[3]]);
                x = x + w;
            }
        } else {
            x = x + 4;
            if (x >= 320)
                go = 0;
        }
        i = i + 1;
    }
    if (drawcursor && x + __rd16s((char *)f['_' - l[3]], 0) <= 320)
        V_DrawPatchDirect(x, l[1], 0, f['_' - l[3]]);
    return 0;
}
int HUlib_eraseTextLine(int *l)
{
    int lh; int y; int yoffset; int *f;
    if ((automapactive == 0) && viewwindowx && l[6]) {
        f = (int *)l[2];
        lh = __rd16s((char *)f[0], 2) + 1;
        y = l[1];
        yoffset = y * 320;
        while (y < l[1] + lh) {
            if (y < viewwindowy || y >= viewwindowy + viewheight)
                R_VideoErase(yoffset, 320);
            else {
                R_VideoErase(yoffset, viewwindowx);
                R_VideoErase(yoffset + viewwindowx + viewwidth, viewwindowx);
            }
            y = y + 1;
            yoffset = yoffset + 320;
        }
    }
    if (l[6]) l[6] = l[6] - 1;
    return 0;
}
int HUlib_initSText(int *s, int x, int y, int h, int *font, int startchar, int *on)
{
    int i;
    s[28] = h;
    s[30] = on;
    s[31] = 1;
    s[29] = 0;
    i = 0;
    while (i < h) {
        HUlib_initTextLine(s + i * 7, x, y - i * (__rd16s((char *)font[0], 2) + 1), font, startchar);
        i = i + 1;
    }
    return 0;
}
int HUlib_addLineToSText(int *s)
{
    int i;
    s[29] = s[29] + 1;
    if (s[29] == s[28])
        s[29] = 0;
    HUlib_clearTextLine(s + s[29] * 7);
    i = 0;
    while (i < s[28]) {
        (s + i * 7)[6] = 4;
        i = i + 1;
    }
    return 0;
}
int HUlib_addMessageToSText(int *s, char *prefix, char *msg)
{
    HUlib_addLineToSText(s);
    if (prefix)
        while (*prefix) {
            HUlib_addCharToTextLine(s + s[29] * 7, *prefix);
            prefix = prefix + 1;
        }
    while (*msg) {
        HUlib_addCharToTextLine(s + s[29] * 7, *msg);
        msg = msg + 1;
    }
    return 0;
}
int HUlib_drawSText(int *s)
{
    int i; int idx;
    if (*((int *)s[30]) == 0)
        return 0;
    i = 0;
    while (i < s[28]) {
        idx = s[29] - i;
        if (idx < 0)
            idx = idx + s[28];
        HUlib_drawTextLine(s + idx * 7, 0);
        i = i + 1;
    }
    return 0;
}
int HUlib_eraseSText(int *s)
{
    int i;
    i = 0;
    while (i < s[28]) {
        if (s[31] && *((int *)s[30]) == 0)
            (s + i * 7)[6] = 4;
        HUlib_eraseTextLine(s + i * 7);
        i = i + 1;
    }
    s[31] = *((int *)s[30]);
    return 0;
}
int HUlib_initIText(int *it, int x, int y, int *font, int startchar, int *on)
{
    it[7] = 0;
    it[8] = on;
    it[9] = 1;
    HUlib_initTextLine(it, x, y, font, startchar);
    return 0;
}
int HUlib_delCharFromIText(int *it)
{
    if (it[5] != it[7])
        HUlib_delCharFromTextLine(it);
    return 0;
}
int HUlib_eraseLineFromIText(int *it)
{
    while (it[7] != it[5])
        HUlib_delCharFromTextLine(it);
    return 0;
}
int HUlib_resetIText(int *it)
{
    it[7] = 0;
    HUlib_clearTextLine(it);
    return 0;
}
int HUlib_addPrefixToIText(int *it, char *str)
{
    while (*str) {
        HUlib_addCharToTextLine(it, *str);
        str = str + 1;
    }
    it[7] = it[5];
    return 0;
}
int HUlib_keyInIText(int *it, int ch)
{
    ch = ch & 255;
    if (ch >= ' ' && ch <= '_')
        HUlib_addCharToTextLine(it, ch);
    else if (ch == 127)
        HUlib_delCharFromIText(it);
    else if (ch != 13)
        return 0;
    return 1;
}
int HUlib_drawIText(int *it)
{
    if (*((int *)it[8]) == 0)
        return 0;
    HUlib_drawTextLine(it, 1);
    return 0;
}
int HUlib_eraseIText(int *it)
{
    if (it[9] && *((int *)it[8]) == 0)
        it[6] = 4;
    HUlib_eraseTextLine(it);
    it[9] = *((int *)it[8]);
    return 0;
}
"""


def _hulib_fn(src):
    stubs = ["HUlib_addCharToTextLine", "HUlib_addMessageToSText", "HUlib_drawIText",
             "HUlib_drawSText", "HUlib_drawTextLine", "HUlib_eraseIText", "HUlib_eraseSText",
             "HUlib_eraseTextLine", "HUlib_initIText", "HUlib_initSText", "HUlib_initTextLine",
             "HUlib_keyInIText", "HUlib_resetIText"]
    for s in stubs:
        st = f"int {s}(){{ return 0; }}\n"
        assert src.count(st) == 1, s
        src = src.replace(st, "")
    anchor = "// ===== module: hu_stuff.c ====="
    assert src.count(anchor) == 1
    return src.replace(anchor, HU_LIB + "\n" + anchor, 1)


patch("hulib", "hand-port of vanilla hu_lib.c in place of the 13 `return 0` stubs "
      "(+ the hu_stuff call sites that read the line buffer and the font height)",
      fn=_hulib_fn,
      subs=[("strcpy(lastmessage, (w_chat + 4));", "strcpy(lastmessage, (char *)(w_chat[4]));"),
            ("((w_inputbuffer + (i) * 10) + 4));", "(char *)((w_inputbuffer + (i) * 10)[4]));"),
            # vanilla HU_TITLEY / HU_INPUTY use SHORT(hu_font[0]->height); the port's SHORT() is
            # a `return 0` stub applied to the wrong word.  patch_t.height = int16 at byte 2.
            ("SHORT(hu_font[0][1])", "__rd16s(hu_font[0], 2)", 2),
            # vanilla `while (*s) HUlib_addCharToTextLine(&w_title, *(s++));` (post-increment)
            ("\tHUlib_addCharToTextLine(w_title, *(s = s + 1));",
             "\t{ HUlib_addCharToTextLine(w_title, *s); s = s + 1; }")])


# ---------------------------------------------------------------------------------------------
# I. Language.  dstrings.h: `#ifdef FRENCH #include "d_french.h" #else #include "d_englsh.h"`.
#    The port's transpiler took the French branch (every message, menu prompt and finale text
#    was French: "BONUS DE SANTE RECUPERE." for GOTHTHBONUS).  vanilla's build (no -DFRENCH) is
#    English.  Every port string literal equal to a French dstrings macro value is replaced by
#    that macro's English value (pairs from gcc -E of the vanilla headers: audit/french_english.json).
# ---------------------------------------------------------------------------------------------
_LIT = re.compile(r'"((?:[^"\\\n]|\\.)*)"')


def _cdecode(s):
    out, i = [], 0
    simple = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"', "'": "'"}
    while i < len(s):
        c = s[i]
        if c != "\\":
            out.append(c); i += 1; continue
        d = s[i + 1]
        if d == "x":
            j = i + 2
            while j < len(s) and s[j] in "0123456789abcdefABCDEF":
                j += 1
            out.append(chr(int(s[i + 2:j], 16) & 255)); i = j
        elif d in "01234567":
            j = i + 1
            while j < len(s) and j < i + 4 and s[j] in "01234567":
                j += 1
            out.append(chr(int(s[i + 1:j], 8) & 255)); i = j
        else:
            out.append(simple.get(d, d)); i += 2
    return "".join(out)


def _cencode(v):
    o = []
    for ch in v:
        if ch == "\\": o.append("\\\\")
        elif ch == '"': o.append('\\"')
        elif ch == "\n": o.append("\\n")
        elif ch == "\t": o.append("\\t")
        elif 32 <= ord(ch) < 127: o.append(ch)
        else: raise ValueError(repr(ch))
    return '"' + "".join(o) + '"'


def _english_fn(src):
    import json
    pairs = json.load(open(Path(__file__).resolve().parent / "audit" / "french_english.json"))
    # The French text uses one string for PD_xxxK (door) and PD_xxxO (object); vanilla uses
    # the ...O strings in EV_DoLockedDoor (p_doors.c) and the ...K strings in EV_VerticalDoor.
    amb = {pairs[k][0]: pairs[k][1] for k in ("PD_BLUEO", "PD_REDO", "PD_YELLOWO")}
    hdr = "EV_DoLockedDoor\n("
    a, b = _func_span(src, hdr)
    body = src[a:b]
    for fr, en in amb.items():
        assert body.count(_cencode(fr)) == 1, fr
        body = body.replace(_cencode(fr), _cencode(en))
    src = src[:a] + body + src[b:]
    fr2en = {}
    for name, (fr, en) in pairs.items():
        if name in ("PD_BLUEO", "PD_REDO", "PD_YELLOWO"):
            continue
        assert fr2en.get(fr, en) == en, ("ambiguous French value", name)
        fr2en[fr] = en
    english_vals = {en for _, en in pairs.values()}
    n = 0
    def rep(m):
        nonlocal n
        v = _cdecode(m.group(1))
        if v in fr2en and v not in english_vals:
            n += 1
            return _cencode(fr2en[v])
        return m.group(0)
    src = _LIT.sub(rep, src)
    print(f"  english: {n} French string literals replaced", file=sys.stderr)
    assert n > 100, n
    return src


patch("english", "French dstrings -> English (vanilla default build)", fn=_english_fn)


# ---------------------------------------------------------------------------------------------
# J. m_cheat.c.  cheatseq_t {unsigned char *sequence, *p}: the port stores each sequence as an
#    int array (one word per byte) but its cht_CheckCheat / cht_GetParam dereference `cht->p`
#    with an int-typed `*cht[1]` and step it with `cht[1]++` (+1 byte, not +1 word), and
#    cht_GetParam pre-increments `buffer`.  Rewritten over the word arrays with vanilla's logic.
#    (Reached on every key press: ST_Responder tries each cheat.)
# ---------------------------------------------------------------------------------------------
CHT_CHECK = """cht_CheckCheat
( int *	cht,
  char		key )
{
int i;
int rc;
int *p;
    rc = 0;
    if (firsttime)
    {
	firsttime = 0;
	i=0;
    while (i<256) {
cheat_xlate_table[i] = ((((((i))&1)<<7) + ((((i))&2)<<5) + (((i))&4) + ((((i))&8)<<1)   + ((((i))&16)>>1) + (((i))&32) + ((((i))&64)>>5) + ((((i))&128)>>7)));
    i++;
    }
    }
    if (((cht[1]) == 0))
	cht[1] = cht[0];
    p = (int *)cht[1];
    if (p[0] == 0) {
	p[0] = key & 255;
	cht[1] = p + 1;
    }
    else if (cheat_xlate_table[key & 255] == p[0])
	cht[1] = p + 1;
    else
	cht[1] = cht[0];
    p = (int *)cht[1];
    if (p[0] == 1)
	cht[1] = p + 1;
    else if (p[0] == 0xff)
    {
	cht[1] = cht[0];
	rc = 1;
    }
    return rc;
}
"""
CHT_PARAM = """cht_GetParam
( int *	cht,
  char*		buffer )
{
int *p;
int c;
    p = (int *)cht[0];
    while (p[0] != 1)
	p = p + 1;
    p = p + 1;
    c = 1;
    while (c) {
	c = p[0];
	*buffer = c;
	buffer = buffer + 1;
	p[0] = 0;
	p = p + 1;
	if (p[0] == 0xff)
	    c = 0;
    }
    if (p[0] == 0xff)
	*buffer = 0;
    return 0;
}
"""


def _replace_func(header, new):
    def fn(src):
        a, b = _func_span(src, header)
        return src[:a] + new + src[b:]
    return fn


patch("cheats", "m_cheat.c cht_CheckCheat / cht_GetParam over the port's word-per-byte sequences",
      fn=lambda s: _replace_func("cht_GetParam\n(", CHT_PARAM)(_replace_func("cht_CheckCheat\n(", CHT_CHECK)(s)))


# ---------------------------------------------------------------------------------------------
# K. String literals.  The transpiler ran its macro/enum substitution INSIDE string literals:
#    "HU_Init: Setting up heads up display." -> "Setting 0 heads 0 display", "shareware" -> "0",
#    "waiting" -> "2", "down" -> "1", "open" -> "3", "unknown" -> "3", "!  OH" -> "((OH) == 0)" ...
#    Each port literal that is not a vanilla literal is matched to the vanilla literal (from
#    gcc -E of the vanilla modules, adjacent literals concatenated) whose word sequence differs
#    only where the port has a number or a parenthesised expression; it is then restored.
#    Literals of the port's own platform layer (wad_reader, zone, sound debug) are untouched:
#    they have no vanilla counterpart that satisfies the rule.
# ---------------------------------------------------------------------------------------------
_TOKS = re.compile(r"\(\(?[^()]*(?:\([^()]*\)[^()]*)*\)\)?|[A-Za-z_][A-Za-z0-9_]*|\d+|\S")


def _vanilla_literals():
    import glob, subprocess, tempfile
    van = set()
    pp = Path(tempfile.mkdtemp(prefix="fid_lits_"))
    vdir = Path("/home/alexlitz/Documents/misc/c4_doom/.wt-byod/id_port/linuxdoom-1.10")
    fake = Path(__file__).resolve().parent / "audit" / "fake_libc"
    seq = re.compile(r'(?:"(?:[^"\\\n]|\\.)*"\s*)+')
    for m in sorted(vdir.glob("*.c")):
        out = subprocess.run(["gcc", "-E", "-m32", "-nostdinc", f"-I{fake}", "-DNORMALUNIX", "-DLINUX", str(m)],
                             capture_output=True, text=True, encoding="latin-1").stdout
        for s in seq.finditer(out):
            van.add("".join(_cdecode(x) for x in re.findall(r'"((?:[^"\\\n]|\\.)*)"', s.group(0))))
    return van


_IDVALS = None


def _identifier_values():
    """enumerator and numeric #define values of the vanilla sources (what the transpiler's
    in-string substitution could have produced)."""
    global _IDVALS
    if _IDVALS is not None:
        return _IDVALS
    import glob, subprocess
    import pycparser
    from pycparser import c_ast, c_generator
    vals = {}
    vdir = Path("/home/alexlitz/Documents/misc/c4_doom/.wt-byod/id_port/linuxdoom-1.10")
    for h in sorted(vdir.glob("*.[ch]")):
        for m in re.finditer(r"^#define\s+(\w+)\s+\(?\s*(-?\d+)\s*\)?\s*$", h.read_text(encoding="latin-1"), re.M):
            vals.setdefault(m.group(1), set()).add(int(m.group(2)))
    fake = Path(__file__).resolve().parent / "audit" / "fake_libc"

    class V(c_ast.NodeVisitor):
        def visit_Enum(self, node):
            if not node.values:
                return
            cur = -1
            for e in node.values.enumerators:
                if e.value is None:
                    cur = None if cur is None else cur + 1
                else:
                    try:
                        env = {k: min(v) for k, v in vals.items()}
                        cur = int(eval(c_generator.CGenerator().visit(e.value).replace("/", "//"), {}, env))
                    except Exception:
                        cur = None
                if cur is not None:
                    vals.setdefault(e.name, set()).add(cur)
    for m in sorted(vdir.glob("*.c")):
        out = subprocess.run(["gcc", "-E", "-m32", "-nostdinc", f"-I{fake}", "-DNORMALUNIX", "-DLINUX", str(m)],
                             capture_output=True, text=True, encoding="latin-1").stdout
        out = re.sub(r"\bstatic (nexttic|fuck) = 0;", r"static int \1 = 0;", out)
        out = re.sub(r"\bregister\s+(outcode1|outcode2|outside)\b", r"register int \1", out)
        V().visit(pycparser.CParser().parse(out, str(m)))
    _IDVALS = vals
    return vals


def _subst_only(port_v, van_v):
    """True if van_v -> port_v replaces only identifier words by numbers / ( ... ) expressions."""
    import difflib
    a, b = _TOKS.findall(van_v), _TOKS.findall(port_v)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    changed = False
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        if op != "replace":
            return False
        va, pb = a[i1:i2], b[j1:j2]
        if len(va) != len(pb):
            return False
        iv = _identifier_values()
        for x, y in zip(va, pb):
            if not re.fullmatch(r"\d+", y) or x not in iv or int(y) not in iv[x]:
                return False
        changed = True
    # the whitespace between tokens must also agree
    return changed and re.sub(r"\S+", "", van_v) .count("\n") == re.sub(r"\S+", "", port_v).count("\n")


def _strings_fn(src):
    import difflib
    van = _vanilla_literals()
    vl = sorted(van)
    start = src.index("// ===== module: am_map.c =====")
    n = 0
    def rep(m):
        nonlocal n
        v = _cdecode(m.group(1))
        if v in van or len(v) < 3:
            return m.group(0)
        cands = [c for c in difflib.get_close_matches(v, vl, n=6, cutoff=0.6) if _subst_only(v, c)]
        if len(cands) == 1:
            n += 1
            return _cencode(cands[0])
        assert not cands, (v, cands)
        return m.group(0)
    body = _LIT.sub(rep, src[start:])
    # substitutions the word rule does not cover (struct-field / operator expressions, and
    # French texts the substitution altered before the `english` pass could match them):
    # restored to the closest vanilla literal, which was checked by hand (DOOM_PORT_FIDELITY.md)
    explicit = {
        "devdata0.wad": "devdatadoom.wad", "devdata1.wad": "devdatadoom2.wad",   # DEVDATA"doom.wad" / DEVDATA"doom2.wad" (doom=0, doom2=1)
        "(0 - (devmapsE) - 1)%cM%c.wad": None,
        "(0 - (devmapscdata) - 1)/map0%i.wad": None, "(0 - (devmapscdata) - 1)/map%i.wad": None,
        "Weird actor[28]!": None, "drawNum: n[1] - (((200) - (32*(1)))) < 0": None,
        "updateMultIcon: y - (((200) - (32*(1)))) < 0": None,
        "updateBinIcon: y - (((200) - (32*(1)))) < 0": None,
        "VOUS AVEZ UN BFG9000((OH) == 0), OUI!": "You got the BFG9000!  Oh, yes.",
        "110 CD-ROM: DEFAULT.CFG DANS C:\\DOOMDATA\n": "CD-ROM Version: default.cfg from c:\\doomdata\n",
    }
    def rep2(m):
        nonlocal n
        v = _cdecode(m.group(1))
        if v in explicit:
            w = explicit[v] or difflib.get_close_matches(v, vl, n=1, cutoff=0.3)[0]
            n += 1
            return _cencode(w)
        if v.startswith("The Gatekeeper's evil face") and v not in van:
            ws = [x for x in vl if x.startswith("The Gatekeeper's evil face")]
            assert len(ws) == 1, len(ws)
            w = ws[0]
            n += 1
            return _cencode(w)
        return m.group(0)
    body = _LIT.sub(rep2, body)
    print(f"  strings: {n} substituted string literals restored", file=sys.stderr)
    return src[:start] + body


patch("for_under_if",
      "the transpiler's `if (c) for (init; ...)` lowering (as in P_SpawnPlayer's cards): the for-"
      "init went under the if and the loop ran unconditionally.  The scan of vanilla for a "
      "braceless `for` as the body of an if found 2 more: d_main.c IdentifyVersion's registered-"
      "lump check (`if (gamemode == registered) for (i...) if (W_CheckNumForName(name[i])<0) "
      "I_Error`) and am_map.c AM_initVariables' player search",
      subs=[("\tif (gamemode == 1)\n\t    i = 0;\n    while (i < 23) {\nif (W_CheckNumForName(name[i])<0)\n"
             "\t\t    I_Error(\"\\nThis is not the 1 version.\");\n    i++;\n    }",
             "\tif (gamemode == 1) {\n\t    i = 0;\n    while (i < 23) {\nif (W_CheckNumForName(name[i])<0)\n"
             "\t\t    I_Error(\"\\nThis is not the 1 version.\");\n    i++;\n    }\n    }"),
            ("    if (((playeringame[pnum = consoleplayer]) == 0))\n\tpnum=0;\n    __brk0 = 0;\n"
             "while ((pnum<(4)) && __brk0 == 0) {",
             "    if (((playeringame[pnum = consoleplayer]) == 0)) {\n\tpnum=0;\n    __brk0 = 0;\n"
             "while ((pnum<(4)) && __brk0 == 0) {"),
            ("if (__brk0 == 0) { pnum++; }\n\n    \n}\n", "if (__brk0 == 0) { pnum++; }\n\n    \n}\n    }\n")])


patch("strings", "restore vanilla string literals the transpiler's macro pass rewrote (must run "
      "after `english`)", fn=_strings_fn)


patch("backspace_escape",
      "r_data.c R_InitTextures' progress bar prints \"\\x8\" (backspace); the c4 compiler has no \\x "
      "escape and printed the two characters 'x8'.  Emitted with putchar(8) (stdout only)",
      subs=[('printf("\\x8");', "putchar(8);"),
            ('printf("\\x8\\x8\\x8\\x8\\x8\\x8\\x8\\x8\\x8\\x8");',
             "putchar(8); putchar(8); putchar(8); putchar(8); putchar(8); "
             "putchar(8); putchar(8); putchar(8); putchar(8); putchar(8);")])


# ---------------------------------------------------------------------------------------------
# L. Heap.  The image links the compiler stdlib's bump malloc; free() is a no-op.  Doom's own
#    memory goes through the zone (Z_Malloc/Z_Free on one I_ZoneBase block, as in vanilla), but
#    the transpiler lowered every local ARRAY/STRUCT (and every function-local static) to a
#    malloc at each call, so the heap grew every frame (measured on combat seed 11 after the
#    patches above: 993 B/frame, P_CrossSubsector's divline 60%).  Each such allocation is now
#    made once and reused; the code that fills it is unchanged.  None of these functions recurses
#    while its buffer is live.  (vanilla: stack locals / statics; no heap traffic.)
# ---------------------------------------------------------------------------------------------
_ONCE = [  # (function header, exact malloc statement)
    ("P_CrossSubsector (int num)", "    divl = malloc((4) * sizeof(int));"),
    ("int R_DrawPSprite (int * psp)", "    avis = malloc((15) * sizeof(int));"),
    ("int R_SortVisSprites ()", "    unsorted = malloc((15) * sizeof(int));"),
    ("int G_Ticker ()", "    turbomessage = malloc((80) * sizeof(char));"),
    ("PIT_AddLineIntercepts (int * ld)", "    dl = malloc((4) * sizeof(int));"),
    ("int PIT_AddThingIntercepts", "    dl = malloc((4) * sizeof(int));"),
    ("int HU_Responder", "    lastmessage = malloc(((80)+1) * sizeof(char));"),
    ("int HU_Responder", "    destination_keys = malloc(((4)) * sizeof(char));"),
    ("ST_Responder (int * ev)", "    buf = malloc((3) * sizeof(char));"),
    ("ST_Responder (int * ev)", "    buf = malloc(((52)) * sizeof(char));"),
    ("int I_PostKey", "    ev = malloc(4 * sizeof(int));"),
    ("AM_Responder\n(", "    buffer = malloc((20) * sizeof(char));"),
    ("S_StartSound\n(", "    last_saw_origins = malloc((10) * sizeof(int));"),
    ("int P_NewChaseDir", "    d = malloc((3) * sizeof(int));"),
    ("P_FindNextHighestFloor\n(", "    heightlist = malloc(((20)) * sizeof(int));"),
    ("int sprintf1(char *out, char *fmt, int a0)", "    args = malloc(8 * sizeof(int));"),
    ("int sprintf2(char *out, char *fmt, int a0, int a1)", "    args = malloc(8 * sizeof(int));"),
    ("int sprintf4(char *out, char *fmt, int a0, int a1, int a2, int a3)", "    args = malloc(8 * sizeof(int));"),
]


def _once_fn(src):
    k = 0
    for header, stmt in _ONCE:
        a, b = _func_span(src, header)
        body = src[a:b]
        assert body.count(stmt) == 1, (header, stmt, body.count(stmt))
        var, rhs = stmt.strip().split(" = ", 1)
        g = f"__once_{k}"
        k += 1
        body = body.replace(stmt, f"    if ({g} == 0) {g} = {rhs}\n    {var} = {g};", 1)
        pre = a - 4 if (src[:a].endswith("int\n") or src[:a].endswith("int ")) else a
        src = src[:pre] + f"int {g};\n" + src[pre:a] + body + src[b:]
    return src


patch("heap_once",
      "per-call malloc of local arrays/structs/statics (bump allocator, free is a no-op): "
      "allocate once, reuse", fn=_once_fn)

# ---------------------------------------------------------------------------------------------
# M. I_Error varargs.  vanilla `void I_Error (char *error, ...)`; the port's I_Error has ONE
#    parameter, and c4 addresses a callee's parameters by its own fixed count, so a call with
#    extra arguments read its LAST argument as the format string (garbage message).  Calls with
#    k extra arguments go to arity-matched I_Error<k> wrappers that format with the port's
#    c4_vsprintf (as its sprintf<k> wrappers do) and then report through I_Error.
# ---------------------------------------------------------------------------------------------
def _split_call_args(src, i):
    """src[i] is just after '('; return (args, index after the matching ')')."""
    depth, cur, args, instr = 1, "", [], None
    while True:
        c = src[i]
        if instr:
            cur += c
            if c == "\\":
                cur += src[i + 1]; i += 1
            elif c == instr:
                instr = None
        elif c in "\"'":
            instr = c; cur += c
        elif c == "(":
            depth += 1; cur += c
        elif c == ")":
            depth -= 1
            if depth == 0:
                args.append(cur)
                return args, i + 1
            cur += c
        elif c == "," and depth == 1:
            args.append(cur); cur = ""
        else:
            cur += c
        i += 1


def _ierror_fn(src):
    out, pos, used = [], 0, set()
    for m in re.finditer(r"\bI_Error\s*\(", src):
        if m.start() < pos:
            continue
        pre = src[max(0, m.start() - 4):m.start()]
        if pre.endswith("int "):
            continue          # the definition
        args, end = _split_call_args(src, m.end())
        if len(args) == 1:
            continue
        k = len(args) - 1
        used.add(k)
        out.append(src[pos:m.start()] + f"I_Error{k}(" + ",".join(args) + ")")
        pos = end
    out.append(src[pos:])
    src = "".join(out)
    wrappers = "// ==== fidelity: arity-matched I_Error wrappers (vanilla I_Error is variadic) ====\n"
    for k in sorted(used):
        ps = ", ".join(f"int a{j}" for j in range(k))
        fill = "".join(f"    args[{j}] = a{j};\n" for j in range(k))
        wrappers += (f"int __ierr_args{k};\nint __ierr_buf{k};\n"
                     f"int I_Error{k}(char *fmt, {ps})\n{{\n    int *args;\n"
                     f"    if (__ierr_args{k} == 0) {{ __ierr_args{k} = malloc(8 * sizeof(int)); "
                     f"__ierr_buf{k} = malloc(1024); }}\n    args = __ierr_args{k};\n"
                     f"    memset(args, 0, 8 * sizeof(int));\n{fill}"
                     f"    c4_vsprintf(__ierr_buf{k}, fmt, args);\n    return I_Error(__ierr_buf{k});\n}}\n")
    anchor = "// ==== arity-matched sprintf wrappers ====\n"
    assert src.count(anchor) == 1
    print(f"  ierror: {len(out) - 1} varargs I_Error calls rerouted (arities {sorted(used)})", file=sys.stderr)
    return src.replace(anchor, wrappers + anchor, 1)


patch("ierror_varargs", "variadic I_Error calls -> arity-matched wrappers", fn=_ierror_fn)


patch("sight_sector_index",
      "p_sight.c P_CheckSight `s1 = (t1->subsector->sector - sectors)`: assemble_interactive 5h.26 "
      "wrote `(((int*)t1[13])[0] - sectors) / 24`, but `int - int*` is a BYTE difference in c4, so "
      "s1/s2 were 8x too large and every reject-matrix lookup read the wrong bit (monster sight, "
      "radius-attack damage through walls).  Found by the bot_g1 trace (barrel blast, frame 634)",
      subs=[("    s1 = ((((int *)(t1[13]))[0] - sectors)) / 24;\n    s2 = ((((int *)(t2[13]))[0] - sectors)) / 24;",
             "    s1 = (((int *)(((int *)(t1[13]))[0])) - sectors) / 24;\n    s2 = (((int *)(((int *)(t2[13]))[0])) - sectors) / 24;")])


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
        if p.get("fn"):
            src = p["fn"](src)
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
