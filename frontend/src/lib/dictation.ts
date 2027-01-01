import { WebSpeechDictationAdapter } from "@assistant-ui/react";
import { clearAppError, reportAppError } from "./app-error";

/** Tells the student when the browser blocks the microphone; the base adapter only logs it. */
export class TutorDictationAdapter extends WebSpeechDictationAdapter {
  listen() {
    clearAppError("microphone");
    const session = super.listen();
    const timer = setInterval(() => {
      if (session.status.type === "starting") return;
      clearInterval(timer);
      if (session.status.type === "ended" && session.status.reason === "error") reportAppError("microphone");
    }, 100);
    return session;
  }
}
