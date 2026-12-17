/* fake libc for the pycparser audit of linuxdoom-1.10 (types only; -m32 sizes) */
#ifndef _FAKE_LIBC_H
#define _FAKE_LIBC_H
typedef unsigned int size_t; typedef int ssize_t; typedef int off_t; typedef int FILE;
typedef char *va_list; typedef int mode_t; typedef int time_t;
struct stat { int st_size; };
#define NULL ((void*)0)
#define EOF (-1)
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#define O_RDONLY 0
#define O_WRONLY 1
#define O_RDWR 2
#define O_CREAT 64
#define O_TRUNC 512
#define O_BINARY 0
#define R_OK 4
#define MAXINT 2147483647
#define MININT (-2147483647-1)
#define MAXSHORT 32767
#define MINSHORT (-32768)
#define MAXCHAR 127
#define va_start(a,b) ((void)0)
#define va_end(a) ((void)0)
#define va_arg(a,t) (*(t*)0)
#define alloca(x) malloc(x)
extern FILE *stderr, *stdout, *stdin;
int abs(int); size_t strlen(const char*); void *malloc(size_t); void *realloc(void*, size_t);
void free(void*); int atoi(const char*); int toupper(int); int tolower(int); int isspace(int);
int strcmp(const char*, const char*); int strncmp(const char*, const char*, size_t);
int strcasecmp(const char*, const char*); int strncasecmp(const char*, const char*, size_t);
char *strcpy(char*, const char*); char *strncpy(char*, const char*, size_t); char *strcat(char*, const char*);
void *memcpy(void*, const void*, size_t); void *memset(void*, int, size_t); void *memmove(void*, const void*, size_t);
int printf(const char*, ...); int fprintf(FILE*, const char*, ...); int sprintf(char*, const char*, ...);
int sscanf(const char*, const char*, ...); int fscanf(FILE*, const char*, ...); int fclose(FILE*);
FILE *fopen(const char*, const char*); int fread(void*, size_t, size_t, FILE*); int fwrite(const void*, size_t, size_t, FILE*);
int open(const char*, int, ...); int close(int); int read(int, void*, size_t); int write(int, const void*, size_t);
int lseek(int, int, int); int fstat(int, struct stat*); int access(const char*, int); void exit(int);
char *getenv(const char*); int fflush(FILE*); int putchar(int); int getchar(void); int vfprintf(FILE*, const char*, va_list);
int vsprintf(char*, const char*, va_list); int mkdir(const char*, int); int usleep(int); int fgetc(FILE*); int fputc(int, FILE*);
double atof(const char*); double sin(double); double cos(double); double tan(double); double pow(double,double); double fabs(double);
int ftell(FILE*); int fseek(FILE*, int, int); int rand(void); int toupper(int);
#endif
