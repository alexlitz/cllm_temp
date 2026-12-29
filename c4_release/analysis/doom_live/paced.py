"""Run the local live verifier with a 35 Hz presentation clock.
*[draft, AI-written, pending review]*

Intercept only the already-verified display callback, in this command's process.
Waiting here also limits the next input commit. Preserve the actual arrival time
separately for checking lateness. No clock resync or dropping slow frames.
"""
import threading
import time
from c4_min.minparam_frames import live_play


class PacedSession(live_play.LiveSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.role != "solo":
            raise ValueError("the presentation clock is for a single verifier")
        self.epoch = None
        self.present = threading.Lock()

    def verified(self, k, fb=None):
        with self.present:
            ready = time.monotonic()
            if k in self.verified_t:
                return
            if self.epoch is None:
                self.epoch = ready
                self.first = k
            target = self.epoch + (k - self.first) / 35
            if ready < target:
                time.sleep(target - ready)
            released = time.monotonic()
            super().verified(k, fb)
            self._log(dict(event="presentation", k=k, ready_s=ready - self.epoch,
                           deadline_s=target - self.epoch, release_s=released - self.epoch))


if __name__ == "__main__":
    from c4_min.minparam_frames import e1m1_faithful
    live_play.LiveSession = PacedSession
    e1m1_faithful.main()
