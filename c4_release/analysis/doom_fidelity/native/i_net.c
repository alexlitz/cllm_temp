// no-op single-player network (gcc reference). Matches the c4 port shim:
// I_InitNetwork sets up the single-player doomcom exactly as the real driver's
// no-"-net" path does.
#include <stdlib.h>
#include <string.h>
#include "doomdef.h"
#include "doomstat.h"
#include "d_net.h"
#include "i_net.h"

void I_InitNetwork (void)
{
    doomcom = malloc (sizeof(*doomcom));
    memset (doomcom, 0, sizeof(*doomcom));
    netgame = false;
    doomcom->id = DOOMCOM_ID;
    doomcom->ticdup = 1;
    doomcom->extratics = 0;
    doomcom->numplayers = doomcom->numnodes = 1;
    doomcom->deathmatch = false;
    doomcom->consoleplayer = 0;
}
void I_NetCmd (void) {}
