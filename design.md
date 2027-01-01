# TMI Tutor design and styling

The home and conversation screens are designed for tutoring across subjects. The Figma references show the landing layout, a sample conversation, and the shared color and typography tokens. [Landing screen](https://www.figma.com/design/x7LLfyTdIFuzYc9kp1lUWz/Tutor-Chatbot-UI?node-id=2-29) · [Conversation screen](https://www.figma.com/design/x7LLfyTdIFuzYc9kp1lUWz/Tutor-Chatbot-UI?node-id=31-212) · [Styling sheet](https://www.figma.com/design/x7LLfyTdIFuzYc9kp1lUWz/Tutor-Chatbot-UI?node-id=56-53)

The app uses assistant-ui for the conversational flow. Its visual hierarchy makes it easy for students to share what they tried, read a response, and continue with a follow-up.

## Design position

- Keep the conversation readable, low-friction, and familiar: a simple top bar, student messages on the right, tutor responses in the thread, and a persistent composer.
- Make the tutor’s teaching intent visible. Ask for a question, an attempted step, or a place the student is stuck; respond to that work and leave a clear next move.
- Keep the visual tone adult and calm. Avoid childlike characters, celebratory streaks, grades, fake expertise, or decorative “AI” motifs.
- Use visual structure when it clarifies reasoning. A diagram or generated work surface should explain the nearby step and remain optional, legible, and available as text.

## Answers to the design questions

### 1. Designing for university students

Students arrive with different levels of prior knowledge, time pressure, devices, and kinds of work. Let them start from a full question or a partial attempt, keep the interface usable for self-paced sessions, and preserve enough conversational context to return to a specific step. Support prose, equations, code, diagrams, and images without forcing every subject into a lesson template.

Use plain, respectful language and adult visual tone. Make keyboard use, visible focus, readable math alternatives, and clear message roles part of the baseline. Do not infer a permanent ability level from one error. Offer supports that the student can request, reduce, or dismiss.

### 2. Credibility and approachability

Credibility comes from transparent tutoring behavior and calibrated claims, not a lab coat, avatar, authority badge, or polished gradients. A compact “How I tutor” explanation can set expectations: the tutor will look at the student’s reasoning and begin with a small hint. Show course sources when the tutor uses them, state uncertainty where it matters, and make it easy to ask for a check or a more direct explanation.

Keep the basic chatbot hierarchy because students already know how to read it: student contribution on the right, tutor response on the left, composer at the bottom. Differentiate through the tutor’s response structure and visual language. Controls, conversation text and the home heading use the self-hosted Geist family.

### 3. Value beyond a general chatbot

The home screen shows the heading and the composer; follow-up suggestions appear under tutor replies.

Useful product-specific controls to explore:

- **Help intent:** “Check my reasoning,” “Give me a hint,” “Explain the concept,” and “Show a worked example.” Keep these concrete, optional, and reversible.
- **Hint ladder:** let the student request a smaller nudge, another hint, or a direct explanation. Label the current help level; do not imply that one level is objectively right for everyone.
- **Study artifacts:** keep a pasted derivation, code sample, image, or course excerpt attached to the turn it concerns, so the tutor can refer to the exact line or step.
- **Generative UI:** render a graph, annotated equation, proof outline, code trace, or process diagram only when it helps explain the current step. Offer a compact/text alternative and allow the artifact to be collapsed.

### 4. Supporting the reasoning → nudge loop

Give the student’s attempt visual ownership, then have the tutor address one specific step and end with one answerable next question. A subtle **Your turn** cue can mark that handoff. Useful follow-ups include “Check this step,” “Smaller nudge,” and “Related example.” These make the learning loop easier to continue while preserving productive effort.

Avoid answer leakage by making answer reveal a deliberate choice, not the default state. Avoid correctness badges, mastery meters, or progress animations unless they reflect a real, validated assessment. In the interface, distinguish an observed issue in a step from a verified overall result.

### 5. Visuals across subjects and levels

Use a visual when it explains the same content as the nearby text: for example, a graph beside a calculus question, an argument map beside a writing question, or a process diagram beside a biology explanation. Label the relevant region and provide a text equivalent. Decorative motion, unrelated graphs, and duplicate representations add load without helping the student reason.

Novices may benefit from labeled, segmented, or annotated views. More experienced students may prefer a compact representation or may already know the scaffold; let them collapse it. Generate visuals based on the current subject and student work rather than showing a fixed dashboard of diagrams.

These are design hypotheses, not claims that a palette or font improves learning. They draw on evidence about university AI tutoring ([Kestin et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12179260/)), tutor transparency ([Bo et al., 2024](https://ojs.aaai.org/index.php/HCOMP/article/view/31597)), active learning ([Chi & Wylie, 2014](https://education.asu.edu/sites/default/files/lcl/chiwylie2014icap_2.pdf)), hint-based tutoring ([Bastani et al., 2025](https://www.pnas.org/doi/10.1073/pnas.2422633122)), useful feedback ([Hattie & Timperley, 2007](https://assess.ucr.edu/media/746/download#page=1)), multimedia learning ([Mayer, 2017](https://onlinelibrary.wiley.com/doi/10.1111/jcal.12197)), and expertise reversal ([Kalyuga, 2007](https://doi.org/10.1016/j.chb.2007.02.018)). Accessibility follows [WCAG 2.2](https://www.w3.org/TR/wcag/).

## Styling set

[Design tokens](frontend/src/design-tokens.css) define the shared typography, colors, spacing, radii and layout. Keep values there so chat, tools and generated content use the same scale.

Use Geist for text and Geist Mono for code. Preserve the fonts needed to typeset math and draw on the canvas. The app self-hosts both via the `@fontsource-variable` packages.

Use neutral grayscale surfaces for chrome in both light and dark mode, following the system `prefers-color-scheme` with no manual toggle. Reserve colour for errors, user content, code highlighting and the logo. Pair feedback colours with text or symbols. Keep the message column comfortable to read and the composer anchored below the active thread.

## Distinctive visual constants

1. **Familiar conversation.** The chat remains a recognizable assistant-ui conversation.
2. **Neutral chrome.** Most of the interface stays grayscale so the student’s work and the tutor’s reasoning remain the visual focus.
3. **Visible learning handoff.** Small labels such as `Hint 1` and `Your turn` can make the tutor’s move legible without turning the thread into a game or progress dashboard.
4. **Work-linked generative UI.** A graph or annotation belongs beside the exact reasoning step it explains, with a text equivalent and a way to collapse it.

The handoff and generated work artifacts are interaction patterns to prototype next; the current app does not yet implement them.

## Screen behavior

The home screen centers the heading and composer within the available space. The sidebar starts closed and opens from the toggle at the top left of the chat area; the header shows a New chat button only while the sidebar is closed. On phones, the toggle opens the conversation list in a drawer. Once a student sends a message, the composer moves to the bottom of the conversation.

Whiteboard opens from a “Whiteboard mode” toggle in the top header bar, beside the incognito button, across the workspace with a floating question field. The same header toggle turns it off. Replies expand above the bottom composer. Attachments have their own preview row, and the canvas stays full width. The browser stores drawings by conversation. The composer’s plus button accepts a PDF or image. Image thumbnails open a larger preview. The send button gives way to a stop button while the tutor is replying. A mic button next to Send uses browser speech recognition; the whiteboard AskBar has its own mic. Incognito chats are temporary, are not saved to history, and show the line “Incognito: not saved to your chat history.”

