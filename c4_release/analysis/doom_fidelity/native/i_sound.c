// no-op sound driver (gcc reference). Matches the c4 port shim: no audio device.
#include "doomdef.h"
#include "sounds.h"
#include "i_sound.h"
void I_InitSound() {}
void I_UpdateSound(void) {}
void I_SubmitSound(void) {}
void I_ShutdownSound(void) {}
void I_SetChannels() {}
int  I_GetSfxLumpNum(sfxinfo_t* sfxinfo) { return 0; }
int  I_StartSound(int id,int vol,int sep,int pitch,int priority){ return 0; }
void I_StopSound(int handle) {}
int  I_SoundIsPlaying(int handle){ return 0; }
void I_UpdateSoundParams(int handle,int vol,int sep,int pitch){}
void I_SetSfxVolume(int volume){}
void I_SetMusicVolume(int volume){}
void I_InitMusic(void){}
void I_ShutdownMusic(void){}
void I_PlaySong(int handle,int looping){}
void I_PauseSong(int handle){}
void I_ResumeSong(int handle){}
void I_StopSong(int handle){}
void I_UnRegisterSong(int handle){}
int  I_RegisterSong(void* data){ return 0; }
int  I_QrySongPlaying(int handle){ return 0; }
void I_SetMusic(int m){}
char*  sndserver_filename = "./sndserver ";
