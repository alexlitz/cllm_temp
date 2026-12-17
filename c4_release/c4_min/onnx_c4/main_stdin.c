/* main for the stand-alone runtime: the payload comes on stdin; argv[1] optionally caps the
 * number of emitted tokens.  *[draft -- AI-written, pending review]* */
int main(int argc, char **argv) {
  int mx;
  init_consts();
  load_stdin();
  mx = 0;
  if (argc > 1) { mx = 0; while (*argv[1]) { mx = mx * 10 + (*argv[1] - '0'); argv[1] = argv[1] + 1; } }
  return run_payload(mx);
}
