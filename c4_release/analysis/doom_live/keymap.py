"""Key names of the live-Doom front-end <-> Doom keycodes, and the keys-mode input batch.

*[draft -- AI-written, pending review]*

The names are those of the driver interface (DIR/keys.json, "keys": [names]).  The codes are what the
deployed page sends for the same key: `analysis/doom_realtime/web/canonical.html` KEYMAP (identical in
`analysis/web_canonical/web/canonical.html`), i.e. Doom's KEY_* constants for the arrows and the
right-hand modifiers and ASCII otherwise.

    name     JS e.key       code   Doom's default binding (g_game.c defaults)
    up       ArrowUp        0xad   forward
    down     ArrowDown      0xaf   backward
    left     ArrowLeft      0xac   turn left
    right    ArrowRight     0xae   turn right
    ctrl     Control        0x9d   fire          (KEY_RCTRL)
    alt      Alt            0xb8   strafe modifier (KEY_RALT)
    shift    Shift          0xb6   speed / run   (KEY_RSHIFT)
    space    " "            32     use
    enter    Enter          13
    esc      Escape         27     menu
    tab      Tab            9
    backspace Backspace     127
    comma    ","            44     strafe left
    period   "."            46     strafe right
    y n      "y" "n"        121 110  (yes / no in menus)
    1..9     "1".."9"       49..57

Beyond the page: `0` (ASCII 48) and the other letters a-z (ASCII) are accepted as names; the page maps
only y and n.  Doom ignores unbound keys, so sending them is harmless.

The front-end's keyboards: in an X11 window the keys are the page's own (arrows, or W A S D as aliases of
the arrows); at a terminal, where a terminal reports no modifier press and no key release, `f` = ctrl
(fire), `r` = shift (run), `u` = alt, and every key stays held for --term-hold ms after its last press.

The input batch (keys mode of web/pipeline.js): the events committed for batch k as `type, code` pairs
(type 0 = down, 1 = up) ended by `ff 00`.
"""

NAME_TO_CODE = {
    "up": 0xAD, "down": 0xAF, "left": 0xAC, "right": 0xAE,
    "esc": 27, "enter": 13, "tab": 9, "backspace": 127,
    "ctrl": 0x9D, "alt": 0xB8, "shift": 0xB6, "space": 32,
    "comma": 44, "period": 46,
    "y": 121, "n": 110,
}
for _d in range(1, 10):
    NAME_TO_CODE[str(_d)] = 48 + _d
NAME_TO_CODE["0"] = 48
for _c in range(ord("a"), ord("z") + 1):
    NAME_TO_CODE.setdefault(chr(_c), _c)

# The names the GPU driver's key source accepts (c4_min/minparam_frames/live_play.py KEYMAP on
# wave15-live-input): the page's e.key for the two punctuation keys, and no "0".  A name it does not
# know raises in its key-source thread, so the front-end writes these names in keys.json: comma and
# period go out as "," and "."; "0" is not sent unless --all-keys.  Both spellings map to one code here.
WIRE_NAME = {"comma": ",", "period": "."}
NOT_IN_DRIVER_KEYMAP = {"0"}
NAME_TO_CODE[","] = 44
NAME_TO_CODE["."] = 46

# the page's JS key names -> our names
JS_KEY_TO_NAME = {
    "ArrowUp": "up", "ArrowDown": "down", "ArrowLeft": "left", "ArrowRight": "right",
    "Escape": "esc", "Enter": "enter", "Tab": "tab", "Backspace": "backspace",
    "Control": "ctrl", " ": "space", "Alt": "alt", "Shift": "shift",
    ",": "comma", ".": "period",
}
for _c in "0123456789abcdefghijklmnopqrstuvwxyz":
    JS_KEY_TO_NAME.setdefault(_c, _c)


def batch_bytes(prev_held, held):
    """The keys-mode batch that turns the committed set `prev_held` into `held`: every released key
    up (type 1), every newly held key down (type 0), ended by ff 00 -- the order of
    web/pipeline.js is arrival order, which a set diff does not have; the guest only reads the
    resulting button state, so the order is releases first, then presses."""
    out = bytearray()
    for n in sorted(prev_held - held):
        out += bytes((1, NAME_TO_CODE[n]))
    for n in sorted(held - prev_held):
        out += bytes((0, NAME_TO_CODE[n]))
    out += b"\xff\x00"
    return bytes(out)
