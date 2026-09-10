/*
 * c4 reloc.h — STATIC-ONLY target (no dynamic linker / ldso).
 *
 * musl builds with --disable-shared for c4, so the dynamic-linker relocation
 * machinery (REL_*, CRTJMP, GETFUNCSYM) is never exercised. We keep the ILP32
 * ELF relocation type names (same as i386) for any startup-relative fixup, but
 * CRTJMP/GETFUNCSYM are unused on a static c4 image (defined empty so the tree
 * still compiles if referenced).
 */
#define LDSO_ARCH "c4"

#define REL_SYMBOLIC    R_386_32
#define REL_OFFSET      R_386_PC32
#define REL_GOT         R_386_GLOB_DAT
#define REL_PLT         R_386_JMP_SLOT
#define REL_RELATIVE    R_386_RELATIVE
#define REL_COPY        R_386_COPY
#define REL_DTPMOD      R_386_TLS_DTPMOD32
#define REL_DTPOFF      R_386_TLS_DTPOFF32
#define REL_TPOFF       R_386_TLS_TPOFF
#define REL_TPOFF_NEG   R_386_TLS_TPOFF32

/* static image: no runtime code-pointer jump / GOT fixup. */
#define CRTJMP(pc,sp)               ((void)0)
#define GETFUNCSYM(fp, sym, got)    (*(fp) = (void *)(sym))
