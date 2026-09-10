/* c4-subset override of sbase arg.h EARGF/ARGF/ARGNUMF (task #958).
 *
 * The stock arg.h macros use the C comma-OPERATOR inside an expression
 * (`(brk_ = 1, ... (argc--, argv++, argv[0]))`) which the classic-c4 front-end
 * (compiler32) does not support in expression position.  These overrides keep
 * the EXACT semantics for the valid-option case (the byte-exact stream path)
 * but express the sequencing through a helper CALL instead of a comma operator.
 * The error branch (missing required arg) calls abort()/usage() as before.
 *
 * This is a FRONT-END option-parsing normalization (force-included via -include
 * ahead of the sbase arg.h include-guard); it does NOT change transpile.py, so
 * Doom is untouched.  ARGBEGIN/ARGEND/ARGC/LNGARG are unchanged (transpile.py
 * already lowers their for-loop).
 */
#ifndef ARG_H__
#define ARG_H__

extern char *argv0;

#define ARGBEGIN	for (argv0 = *argv, argv++, argc--;\
					argv[0] && argv[0][0] == '-'\
					&& argv[0][1];\
					argc--, argv++) {\
				char argc_;\
				char **argv_;\
				int brk_;\
				if (argv[0][1] == '-' && argv[0][2] == '\0') {\
					argv++;\
					argc--;\
					break;\
				}\
				for (brk_ = 0, argv[0]++, argv_ = argv;\
						argv[0][0] && !brk_;\
						argv[0]++) {\
					if (argv_ != argv)\
						break;\
					argc_ = argv[0][0];\
					switch (argc_)

#define ARGNUM				case '0':\
					case '1':\
					case '2':\
					case '3':\
					case '4':\
					case '5':\
					case '6':\
					case '7':\
					case '8':\
					case '9'

#define ARGEND			}\
			}

#define ARGC()		argc_

/* comma-free helpers (defined in the harness): consume + return the option
 * argument.  __c4_eargf advances *pargc/*pargv when the value is a separate argv
 * element and sets *pbrk=1; it returns the arg pointer (aborts on missing, like
 * sbase's EARGF error branch).  __c4_argf returns 0 (NULL) on missing instead.
 * __c4_argnumf handles the obsolete -NUM syntax. */
char *__c4_eargf(char ***pargv, int *pargc, int *pbrk);
char *__c4_argf(char ***pargv, int *pargc, int *pbrk);
int   __c4_argnumf(char ***pargv, int *pbrk);

#define ARGNUMF()	__c4_argnumf(&argv, &brk_)

#define EARGF(x)	__c4_eargf(&argv, &argc, &brk_)

#define ARGF()		__c4_argf(&argv, &argc, &brk_)

#define LNGARG()	&argv[0][0]

#endif
